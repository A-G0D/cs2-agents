// Engine side of the CS2 bridge. LOCAL OFFLINE servers only (-insecure, sv_lan 1).
// Usage: cs2link <slot> <x,y,z target>   (recv 127.0.0.1:27999, send plugin at 127.0.0.1:27998)
use sim::json::{parse, J};
use std::net::UdpSocket;

pub struct Obs { pub f: [f32; 21], pub pos: [f64; 3] }

// Maps state line -> first 21 intent features (indices per data/derived/intent_features.txt); unknown ones stay 0 (stub).
fn observe(line: &str, slot: i64, t0: f64) -> Result<Obs, String> {
    let j = parse(line)?;
    let tick = j.get("tick").f();
    let ps: Vec<&J> = j.get("players").arr().iter().collect();
    let me = ps.iter().find(|p| p.get("slot").f() as i64 == slot).ok_or("slot not found")?;
    let team = me.get("team").f();
    let alive = |p: &&&J| matches!(p.get("alive"), J::Bool(true));
    let (own, en) = ps.iter().filter(|p| alive(p)).fold((0.0f64, 0.0f64), |(a, b), p| if p.get("team").f() == team { (a + 1.0, b) } else { (a, b + 1.0) });
    let mut f = [0f32; 21];
    let t = (tick - t0) / 64.0; // 64 tick; t0 = round start tick (stub: first tick seen)
    f[0] = (t / 100.0) as f32; f[1] = (t * t) as f32; f[2] = (team == 2.0) as u8 as f32;
    f[3] = (own - 1.0).max(0.0) as f32; f[4] = en as f32; f[5] = (me.get("hp").f() / 100.0) as f32;
    f[7] = j.get("events").arr().iter().any(|e| e.get("t").s() == "planted") as u8 as f32; // sticky planted flag: stub
    f[10] = matches!(me.get("has_bomb"), J::Bool(true)) as u8 as f32;
    let p = me.get("pos").arr();
    Ok(Obs { f, pos: [p[0].f(), p[1].f(), p[2].f()] })
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let slot: i64 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let tgt = a.get(2).map(|s| s.clone()).unwrap_or("0,0,0".into()); // stub: place centroid from grid_places.txt not parsed
    let rx = UdpSocket::bind("127.0.0.1:27999").expect("bind 27999");
    let mut buf = [0u8; 65536];
    let mut t0 = None;
    loop {
        let n = rx.recv(&mut buf).unwrap();
        let line = String::from_utf8_lossy(&buf[..n]);
        let t = parse(&line).map(|j| j.get("tick").f()).unwrap_or(0.0);
        let t0 = *t0.get_or_insert(t);
        if observe(&line, slot, t0).is_ok() {
            // intent model inference is stubbed: always head to target
            let cmd = format!("{{\"slot\":{},\"goto\":[{}]}}\n", slot, tgt);
            rx.send_to(cmd.as_bytes(), "127.0.0.1:27998").ok();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_sample() {
        let s = r#"{"tick":128,"players":[{"slot":0,"team":2,"pos":[1,2,3],"vel":[0,0,0],"yaw":90,"pitch":0,"hp":50,"alive":true,"weapon":"weapon_ak47","has_bomb":true},{"slot":1,"team":3,"pos":[0,0,0],"vel":[0,0,0],"yaw":0,"pitch":0,"hp":100,"alive":true,"weapon":"","has_bomb":false}],"events":[]}"#;
        let o = observe(s, 0, 64.0).unwrap();
        assert_eq!(o.f[2], 1.0); assert_eq!(o.f[4], 1.0); assert_eq!(o.f[10], 1.0); assert_eq!(o.pos[2], 3.0);
    }
}
