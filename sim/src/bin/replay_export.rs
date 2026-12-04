use sim::{combat::Combat, intent::*, map::Map, plans::*, realworld, safeexp::*, sim::*};
use std::rc::Rc;
use std::sync::{Arc, OnceLock};
const VERSION: &str = "scorecard-v1";
fn real() -> &'static Real { static R: OnceLock<Real> = OnceLock::new(); R.get_or_init(|| Real::load(&format!("{}/stubs/intent_model.txt", env!("CARGO_MANIFEST_DIR"))).expect("intent_model")) }
fn mixes() -> (Vec<(Strat, f64)>, Vec<(Strat, f64)>) {
    let txt = ["oracle_policy.txt".to_string(), format!("{}/../weights/oracle_policy.txt", env!("CARGO_MANIFEST_DIR"))].iter().find_map(|p| std::fs::read_to_string(p).ok()).expect("oracle_policy.txt");
    let f = |head: &str| -> Vec<(Strat, f64)> {
        let line = txt.lines().find(|l| l.starts_with(head)).expect("mix line");
        let v: Vec<(Strat, f64)> = line[head.len()..].split(" + ").filter_map(|t| { let w: f64 = t.split('*').next()?.trim().parse().ok()?; parse_mix(&format!("X: {t}"), "X: ").into_iter().next().map(|s| (s, w)) }).collect();
        let z: f64 = v.iter().map(|x| x.1).sum(); v.into_iter().map(|(s, w)| (s, w / z)).collect() };
    (f("T mix:"), f("CT mix:"))
}
fn pick(m: &[(Strat, f64)], u: f64) -> Strat { m[draw(&m.iter().map(|x| x.1).collect::<Vec<_>>(), u)].0.clone() }

// Minimal replay exporter: one real-map Nash-vs-Nash round -> viewer replay JSON (4 Hz, 16 sim ticks/s).
// usage: replay_export [seed] [out.json]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let seed: u64 = a.get(1).and_then(|x| x.parse().ok()).unwrap_or(1); let out = a.get(2).cloned().unwrap_or("../viewer/replays/sim_real_round.json".into());
    let d = format!("{}/stubs", env!("CARGO_MANIFEST_DIR")); let (nt, nc) = mixes();
    let map = Rc::new(Map::load(&format!("{d}/dust2_grid_full.json")).unwrap()); let cb = Rc::new(Combat::load(&format!("{d}/combat.json")).unwrap());
    if !std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/valve/de_dust2.nav")).exists() { eprintln!("replay_export needs data/valve/de_dust2.nav and the collision file from a game install; see the README, Limits"); std::process::exit(1); }
    let rw = realworld::global(); let mut s = Sim::new_real(map, cb, 0, rw.clone());
    let mut st = seed + 77; let (tm, cm) = (pick(&nt, rnd(&mut st)), pick(&nc, rnd(&mut st)));
    s.rng = Rng::new(seed); s.match_over = true; s.next_round();
    let mut act = [Action::None; 10]; let mut ticks: Vec<String> = vec![]; let mut was = [true; 10]; let mut planted = false;
    while !s.done && s.tick <= ROUND_TICKS + FUSE_TICKS + 2000 {
        if s.tick % 4 == 0 {
            let t = s.tick as f32 / 16.0; let mut ev: Vec<String> = vec![];
            for i in 0..10 { if was[i] && !s.p[i].alive { ev.push(format!("{{\"t\":{t},\"kind\":\"kill\",\"a\":null,\"b\":{i}}}")); } was[i] = s.p[i].alive; }
            if !planted { if let Bomb::Planted { .. } = s.bomb { planted = true; ev.push(format!("{{\"t\":{t},\"kind\":\"plant\",\"a\":null,\"b\":null}}")); } }
            let pl: Vec<String> = (0..10).map(|i| { let p = &s.p[i]; format!("{{\"id\":{i},\"team\":\"{}\",\"x\":{:.0},\"y\":{:.0},\"z\":0,\"yaw\":{:.0},\"hp\":{},\"alive\":{},\"intent\":\"nash\",\"target_place\":\"\"}}", if i < 5 { "T" } else { "CT" }, p.x, p.y, p.face.to_degrees(), p.hp.max(0), p.alive) }).collect();
            ticks.push(format!("{{\"t\":{t},\"players\":[{}],\"events\":[{}]}}", pl.join(","), ev.join(",")));
        }
        for i in 0..10 { act[i] = if s.tick % 8 != 0 { Action::None } else { (if i < 5 { &tm } else { &cm }).act(&s, i) }; }
        s.step(&act, 1);
    }
    let o = format!("{{\"meta\":{{\"world\":\"sim real-map\",\"t_agent\":\"nash\",\"ct_agent\":\"nash\",\"variation\":\"seed {seed}\",\"outcome\":\"{}\"}},\"ticks\":[{}]}}", s.end_kind(), ticks.join(","));
    std::fs::write(&out, o).unwrap(); eprintln!("wrote {out} ticks {} end {}", ticks.len(), s.end_kind());
}
