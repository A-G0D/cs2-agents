//! Loopback-only HTTP: four embedded page files, the map, one event stream, one control route. Never opens a file.
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{mpsc::SyncSender, Arc, Condvar, Mutex};
use std::time::Duration;

const MAX_CONN: usize = 32;
const MAX_HEAD: u64 = 16 * 1024;
const MAX_BODY: usize = 1024;

#[derive(Default)]
struct Latest { fv: u64, frame: Arc<String>, iv: u64, info: Arc<String> }
/// Latest frame and match info; slow viewers skip frames instead of queueing them.
pub struct Hub { latest: Mutex<Latest>, cv: Condvar, pub viewers: AtomicUsize, conns: AtomicUsize, map: String, port: u16, tx: SyncSender<String> }
impl Hub {
    pub fn new(map: String, port: u16, tx: SyncSender<String>) -> Hub { Hub { latest: Default::default(), cv: Condvar::new(), viewers: AtomicUsize::new(0), conns: AtomicUsize::new(0), map, port, tx } }
    pub fn publish(&self, frame: String, info: Option<String>) {
        let mut l = self.latest.lock().unwrap();
        l.fv += 1; l.frame = frame.into();
        if let Some(i) = info { l.iv += 1; l.info = i.into(); }
        self.cv.notify_all();
    }
}
/// Counts a connection or viewer for as long as it lives.
struct Count<'a>(&'a AtomicUsize);
impl<'a> Count<'a> { fn new(c: &'a AtomicUsize) -> Count<'a> { c.fetch_add(1, SeqCst); Count(c) } }
impl Drop for Count<'_> { fn drop(&mut self) { self.0.fetch_sub(1, SeqCst); } }

pub fn serve(l: TcpListener, hub: Arc<Hub>) {
    for c in l.incoming() {
        let Ok(c) = c else { std::thread::sleep(Duration::from_millis(50)); continue };
        if hub.conns.load(SeqCst) >= MAX_CONN { continue; }
        let hub = hub.clone();
        std::thread::spawn(move || { let _n = Count::new(&hub.conns); let _ = handle(c, &hub); });
    }
}

fn reply(w: &mut TcpStream, code: &str, kind: &str, body: &str) -> std::io::Result<()> {
    write!(w, "HTTP/1.1 {code}\r\nContent-Type: {kind}; charset=utf-8\r\nContent-Length: {}\r\n{}\r\n{body}", body.len(), HEAD)
}
const HEAD: &str = "Connection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nCross-Origin-Resource-Policy: same-origin\r\nContent-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n";

fn handle(c: TcpStream, hub: &Hub) -> std::io::Result<()> {
    c.set_read_timeout(Some(Duration::from_secs(5)))?; c.set_write_timeout(Some(Duration::from_secs(10)))?; c.set_nodelay(true)?;
    let mut w = c.try_clone()?; let mut r = BufReader::new(c.take(MAX_HEAD + MAX_BODY as u64));
    let mut line = String::new(); r.read_line(&mut line)?;
    let mut it = line.split_whitespace(); let (method, path) = (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string());
    let (mut host, mut len, mut ours) = (String::new(), 0usize, false);
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 { return Ok(()); }
        let h = line.trim_end(); if h.is_empty() { break; }
        let Some((k, v)) = h.split_once(':') else { continue }; let v = v.trim();
        match k.to_ascii_lowercase().as_str() { "host" => host = v.to_ascii_lowercase(), "content-length" => len = v.parse().unwrap_or(usize::MAX), "x-spectate" => ours = v == "1", _ => {} }
    }
    // a page on another site can reach loopback: refuse foreign host names (DNS rebinding), and POSTs without the custom header (cross-site)
    if host != format!("127.0.0.1:{}", hub.port) && host != format!("localhost:{}", hub.port) { return reply(&mut w, "403 Forbidden", "text/plain", "unexpected host"); }
    match (method.as_str(), path.as_str()) {
        ("GET", "/") => reply(&mut w, "200 OK", "text/html", include_str!("web/index.html")),
        ("GET", "/style.css") => reply(&mut w, "200 OK", "text/css", include_str!("web/style.css")),
        ("GET", "/app.js") => reply(&mut w, "200 OK", "text/javascript", include_str!("web/app.js")),
        ("GET", "/map.js") => reply(&mut w, "200 OK", "text/javascript", include_str!("web/map.js")),
        ("GET", "/map") => reply(&mut w, "200 OK", "application/json", &hub.map),
        ("GET", "/stream") => stream(w, hub),
        ("POST", "/control") => {
            if !ours { return reply(&mut w, "403 Forbidden", "text/plain", "missing X-Spectate header"); }
            if len > MAX_BODY { return reply(&mut w, "413 Payload Too Large", "text/plain", "body too large"); }
            let mut b = vec![0; len]; r.read_exact(&mut b)?;
            match crate::check(&String::from_utf8_lossy(&b)) {
                Err(e) => reply(&mut w, "400 Bad Request", "text/plain", e),
                Ok(()) => if hub.tx.try_send(String::from_utf8_lossy(&b).into_owned()).is_ok() { write!(w, "HTTP/1.1 204 No Content\r\n{HEAD}\r\n") } else { reply(&mut w, "503 Service Unavailable", "text/plain", "busy") },
            }
        }
        _ => reply(&mut w, "404 Not Found", "text/plain", "not found"),
    }
}

fn stream(mut w: TcpStream, hub: &Hub) -> std::io::Result<()> {
    let _v = Count::new(&hub.viewers);
    write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{HEAD}\r\nretry: 1000\n\n")?;
    let (mut fv, mut iv) = (0, 0);
    loop {
        let (frame, info) = {
            let g = hub.latest.lock().unwrap();
            let (g, _) = hub.cv.wait_timeout_while(g, Duration::from_secs(3), |l| l.fv == fv && l.iv == iv).unwrap();
            let out = ((g.fv != fv).then(|| g.frame.clone()), (g.iv != iv).then(|| g.info.clone())); (fv, iv) = (g.fv, g.iv); out
        };
        let mut m = String::new();
        if let Some(i) = info { m += &format!("event: match\ndata: {i}\n\n"); }
        if let Some(f) = frame { m += &format!("event: frame\ndata: {f}\n\n"); }
        if m.is_empty() { m += ":\n\n"; } // keep-alive; also how a closed tab is noticed while paused
        w.write_all(m.as_bytes())?;
    }
}
