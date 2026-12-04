use sim::{combat::Combat, learn::*, map::Map};
use std::rc::Rc;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: f64| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d);
    let stub = env!("CARGO_MANIFEST_DIR");
    let pick = |f: &str| { let d = format!("{stub}/../data/derived/{f}"); if std::path::Path::new(&d).exists() { d } else { format!("{stub}/stubs/{f}") } };
    let map = Rc::new(Map::load(&pick("dust2_grid.json")).expect("grid"));
    let cb = Rc::new(Combat::load(&pick("combat.json")).expect("combat"));
    let cfg = Cfg { seed: get("--seed", 1.0) as u64, minutes: get("--minutes", 8.0), max_gens: get("--generations", get("--gens", 1e9)) as u32, rounds: get("--rounds", 200.0) as u32, eval_n: get("--eval", 40.0) as u32, print_every: get("--every", 5.0) as u32, final_n: get("--final", 400.0) as u32, ckpt: a.iter().position(|x| x == "--ckpt").and_then(|i| a.get(i + 1)).cloned().unwrap_or_default() };
    let p = get("--warm-p", 0.8);
    let lg = run_biased(map.clone(), cb.clone(), &cfg, false, (14.0 * p / (1.0 - p)).ln());
    let mut env = Env::new(map, cb, 7);
    final_report(&lg, &mut env, cfg.final_n);
}
