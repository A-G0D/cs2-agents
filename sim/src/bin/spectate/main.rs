//! Live spectator: plays matches on the simulator in real time and shows them in a local browser page.
//! usage: spectate [--open] [--port 8765] [--seed 1] [--t nash] [--ct nash] [--econ match|full] [--speed 1]
//! Plan sources: nash, pro, model, or a script (rush_a rush_b default / ct_hold ct_stack_a ct_stack_b ct_deep).
mod server;
mod show;
use show::{Show, SPEEDS};
use sim::json::{parse, J};
use std::net::{Ipv4Addr, TcpListener};
use std::sync::{atomic::Ordering::SeqCst, mpsc, Arc};
use std::time::{Duration, Instant};

const FRAME: Duration = Duration::from_millis(50);

enum Cmd { Toggle, Step, Skip, Speed(f32), New(Option<u64>), Plan(usize, String) }
fn command(txt: &str) -> Result<Cmd, &'static str> {
    if !txt.trim_start().starts_with('{') { return Err("expected a JSON object"); }
    let j = parse(txt).map_err(|_| "bad JSON")?;
    Ok(match j.get("cmd").s() {
        "toggle" => Cmd::Toggle, "step" => Cmd::Step, "skip" => Cmd::Skip,
        "speed" => { let v = j.get("v").f() as f32; if !SPEEDS.contains(&v) { return Err("unknown speed"); } Cmd::Speed(v) }
        "new" => Cmd::New(match j.get("seed") { J::Null => None, J::Num(n) if *n >= 0.0 && *n <= u32::MAX as f64 && n.fract() == 0.0 => Some(*n as u64), _ => return Err("seed must be a whole number from 0 to 4294967295") }),
        "plan" => { let side = match j.get("side").s() { "t" => 0, "ct" => 1, _ => return Err("side must be t or ct") }; Cmd::Plan(side, j.get("v").s().to_string()) }
        _ => return Err("unknown command"),
    })
}
/// Validates a control body on the connection's thread, so the viewer gets the error.
fn check(txt: &str) -> Result<(), &'static str> { match command(txt)? { Cmd::Plan(side, k) if !show::has_opt(side, &k) => Err("unknown plan source"), _ => Ok(()) } }

fn fail(e: String) -> ! { eprintln!("spectate: {e}"); std::process::exit(1) }
fn bad(k: &str, v: &str) -> ! { fail(format!("bad option {k} {v}; see --help")) }
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.iter().any(|x| x == "--help" || x == "-h") {
        println!("usage: spectate [--open] [--port 8765] [--seed 1] [--t SRC] [--ct SRC] [--econ match|full] [--speed 0.5|1|2|4|8]\n  --t   nash pro model rush_a rush_b default\n  --ct  nash pro model ct_hold ct_stack_a ct_stack_b ct_deep");
        return;
    }
    let (mut port, mut seed, mut src, mut full, mut speed, mut open) = (8765u16, 1u32, ["nash".to_string(), "nash".to_string()], false, 1.0f32, false);
    let mut it = a.iter();
    while let Some(k) = it.next() {
        if k == "--open" { open = true; continue; }
        let v = it.next().cloned().unwrap_or_default();
        match k.as_str() {
            "--port" => port = v.parse::<u16>().ok().filter(|&p| p > 0).unwrap_or_else(|| bad(k, &v)),
            "--seed" => seed = v.parse::<u32>().unwrap_or_else(|_| bad(k, &v)),
            "--t" | "--ct" => { let s = (k == "--ct") as usize; if !show::has_opt(s, &v) { bad(k, &v); } src[s] = v; }
            "--econ" => full = match v.as_str() { "full" => true, "match" => false, _ => bad(k, &v) },
            "--speed" => speed = v.parse::<f32>().ok().filter(|x| SPEEDS.contains(x)).unwrap_or_else(|| bad(k, &v)),
            _ => bad(k, &v),
        }
    }
    let d = env!("CARGO_MANIFEST_DIR");
    let pick = |f: &str, stub: &str| { let p = format!("{d}/../data/derived/{f}"); if std::path::Path::new(&p).exists() { p } else { format!("{d}/stubs/{stub}") } };
    let (grid, combat) = (pick("dust2_grid.json", "dust2_grid_full.json"), pick("combat.json", "combat.json"));
    // like the other programs: a fresh oracle_policy.txt in the current folder wins over the shipped one
    let (policy, label) = if std::path::Path::new("oracle_policy.txt").exists() { ("oracle_policy.txt".to_string(), "oracle_policy.txt") } else { (format!("{d}/../weights/oracle_policy.txt"), "weights/oracle_policy.txt") };
    let mut show = Show::new(&grid, &combat, &policy, seed as u64, full).unwrap_or_else(|e| fail(e));
    show.set_src(0, &src[0]); show.set_src(1, &src[1]);

    let l = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).unwrap_or_else(|e| fail(format!("cannot listen on 127.0.0.1:{port}: {e} (try --port)")));
    let (tx, rx) = mpsc::sync_channel(64);
    let hub = Arc::new(server::Hub::new(show.map_json(&grid, label).unwrap_or_else(|e| fail(e)), port, tx));
    let mut paused = false; let mut ver = show.ver;
    hub.publish(show.frame(paused, speed), Some(show.info()));
    { let hub = hub.clone(); std::thread::spawn(move || server::serve(l, hub)); }
    let url = format!("http://127.0.0.1:{port}/");
    println!("spectate: {url}  (seed {seed}, policy {label}; Ctrl-C stops)");
    if open { let cmd = if cfg!(target_os = "macos") { "open" } else { "xdg-open" }; if std::process::Command::new(cmd).arg(&url).spawn().is_err() { eprintln!("could not start a browser; open the address above"); } }

    let mut last = Instant::now();
    loop {
        std::thread::sleep(FRAME.saturating_sub(last.elapsed()));
        let dt = last.elapsed().as_secs_f32().min(0.25); last = Instant::now(); // a sleeping laptop must not fast-forward the match
        let mut dirty = false;
        for c in rx.try_iter() {
            dirty = true;
            match command(&c) {
                Ok(Cmd::Toggle) => paused = !paused, Ok(Cmd::Step) => if paused { show.step() }, Ok(Cmd::Skip) => show.skip(),
                Ok(Cmd::Speed(v)) => speed = v, Ok(Cmd::New(s)) => { let s = s.unwrap_or(show.next_seed()); show.new_match(s) }
                Ok(Cmd::Plan(side, k)) => { show.set_src(side, &k); } Err(_) => {}
            }
        }
        // the match waits until someone is watching
        if !paused && hub.viewers.load(SeqCst) > 0 { show.advance(dt, speed); dirty = true; }
        if dirty { let info = (show.ver != ver).then(|| show.info()); ver = show.ver; hub.publish(show.frame(paused, speed), info); }
    }
}
