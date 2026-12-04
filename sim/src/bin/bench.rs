use sim::{combat::Combat, map::Map, policy::*, sim::*};
use std::rc::Rc;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: u32 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(2000);
    let stub = env!("CARGO_MANIFEST_DIR");
    let pick = |arg: Option<&String>, f: &str| -> String {
        if let Some(p) = arg { return p.clone(); }
        let d = format!("{stub}/../data/derived/{f}");
        if std::path::Path::new(&d).exists() { d } else { format!("{stub}/stubs/{f}") }
    };
    let (gp, cp) = (pick(a.get(2), "dust2_grid.json"), pick(a.get(3), "combat.json"));
    println!("grid {gp}\ncombat {cp}");
    let map = Rc::new(Map::load(&gp).expect("grid"));
    let cb = Rc::new(Combat::load(&cp).expect("combat"));
    let mut tot = 0u64; let t0 = Instant::now();
    let mut wins = [[0u32; 3]; 3];
    let mut acts = [Action::None; 10]; let mut fs = [0u64; 2];
    for (ti, &tp) in T_PLANS.iter().enumerate() { for (ci, &cpl) in CT_PLANS.iter().enumerate() {
        let mut s = Sim::new(map.clone(), cb.clone(), 1000 + (ti * 3 + ci) as u64);
        for _ in 0..n {
            while !s.done { script(&s, tp, cpl, &mut acts); s.step(&acts, 1); }
            if s.winner == Some(T) { wins[ti][ci] += 1; }
            tot += 1;
            s.next_round();
        }
        fs[0] += s.fs[0] as u64; fs[1] += s.fs[1] as u64;
    }}
    let dt = t0.elapsed().as_secs_f64();
    println!("{tot} rounds in {dt:.2}s = {:.0} rounds/sec", tot as f64 / dt);
    println!("first-seen win rate {:.3} ({} duels)", fs[0] as f64 / fs[1].max(1) as f64, fs[1]);
    println!("T win-rate (rows T plan, cols CT plan)\n{:>10}{:>11}{:>11}{:>11}", "", "ct_hold", "ct_stack_a", "ct_stack_b");
    for (ti, nm) in ["rush_a", "rush_b", "default"].iter().enumerate() {
        println!("{nm:>10}{:>11.2}{:>11.2}{:>11.2}", wins[ti][0] as f32 / n as f32, wins[ti][1] as f32 / n as f32, wins[ti][2] as f32 / n as f32);
    }
}
