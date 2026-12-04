//! Pro-imitation team benchmark: pro-T / pro-CT samplers (sim::pro) vs Nash and safe-exploit sides over 24-round halves.
use sim::{plans::*, policy::*, pro::*, safeexp::*};
use sim::sim::{CT, T};
use std::time::Instant;

fn main() {
    let out = String::from("probench_result.txt");
    let a: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: f64| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d);
    let stub = env!("CARGO_MANIFEST_DIR");
    let pick = |f: &str| { let d = format!("{stub}/../data/derived/{f}"); if std::path::Path::new(&d).exists() { d } else { format!("{stub}/stubs/{f}") } };
    let paths = Paths { grid: pick("dust2_grid.json"), combat: pick("combat.json") };
    let (threads, m, nh) = (get("--threads", 4.0) as usize, get("--m", 100.0) as usize, get("--halves", 200.0) as usize);
    let t0 = Instant::now();
    let txt = ["oracle_policy.txt".to_string(), format!("{stub}/../weights/oracle_policy.txt")].iter().find_map(|p| std::fs::read_to_string(p).ok()).expect("oracle_policy.txt");
    let mut ts: Vec<Strat> = T_PLANS.iter().map(|&p| Strat::Scr(p)).collect(); ts.extend(parse_mix(&txt, "T mix:"));
    let mut cs: Vec<Strat> = CT_PLANS.iter().map(|&p| Strat::Scr(p)).collect(); cs.extend(parse_mix(&txt, "CT mix:"));
    let (nt, nc) = (ts.len(), cs.len());
    // payoff matrix and sighting confusion, one cell per (T plan, CT plan)
    let cells = par_map(&paths, threads, nt * nc, &|s, k| {
        let (i, j) = (k / nc, k % nc);
        let (mut w, mut st, mut sc) = (0.0, [0.5; NS], [0.5; NS]);
        for r in 0..m { if rollout(s, &ts[i], &cs[j], MS + r as u64) { w += 1.0; } st[sig(s, T)] += 1.0; sc[sig(s, CT)] += 1.0; }
        (w / m as f64, st, sc)
    });
    let mat: Vec<Vec<f64>> = (0..nt).map(|i| (0..nc).map(|j| cells[i * nc + j].0).collect()).collect();
    let (x, y, v) = nash(&mat);
    let tside = Side { m: mat.clone(), conf: (0..nt).map(|i| (0..nc).map(|j| cells[i * nc + j].1).collect()).collect(), x: x.clone(), y: y.clone(), v };
    let mc: Vec<Vec<f64>> = (0..nc).map(|j| (0..nt).map(|i| 1.0 - mat[i][j]).collect()).collect();
    let (cx, cy, cv) = nash(&mc);
    let cside = Side { m: mc, conf: (0..nc).map(|j| (0..nt).map(|i| cells[i * nc + j].2).collect()).collect(), x: cx, y: cy, v: cv };
    let mut lines = vec![format!("pop T={nt} CT={nc} nash value T {v:.4}  halves={nh} x {ROUNDS} rounds, 95% CI")];
    lines.push("matchup                              side win%".into());
    let row = |name: &str, r: Vec<f64>| -> String { let c = ci(&r.iter().map(|w| 100.0 * w / ROUNDS as f64).collect::<Vec<_>>()); format!("{name:36} {:5.1} +-{:.1}  (n={})", c.0, c.1, r.len()) };
    let (tr, fw) = fit_travel(&mut new_sim(&paths), 200);
    lines.push(format!("fitted pro-T travel {tr}s (200-round sanity T win {fw:.3}); pro-T start ticks (2000 samples, 160-tick bins; scripted RushA/RushB=0, Default=1144):"));
    let mut hb = [0usize; 11]; let mut st = 77u64;
    for _ in 0..2000 { if let Strat::T(t) = pro_t(rnd(&mut st), rnd(&mut st)) { hb[(t.start as usize / 160).min(10)] += 1; } }
    lines.push(hb.iter().enumerate().map(|(i, n)| format!("{}:{n}", i * 160)).collect::<Vec<_>>().join(" "));
    let ek: Vec<usize> = par_map(&paths, threads, 2000, &|s, i| { let (mut a, mut b) = (0x51ed ^ i as u64 * 7919, 0); let (u, v, w, x) = (rnd(&mut a), rnd(&mut a), rnd(&mut a), rnd(&mut a)); b ^= 0; let _ = b;
        rollout(s, &pro_t(u, v), &pro_ct(w, x), HB + 5_000_000 + i as u64);
        let (nt, nc) = (s.alive_count(T), s.alive_count(CT));
        match (s.winner == Some(T), s.bomb) { (true, sim::sim::Bomb::Planted { at, .. }) if s.tick >= at => 3, (true, _) => 2, (false, sim::sim::Bomb::Planted { .. }) => 4, (false, _) if nt == 0 => 1, _ => { let _ = nc; 0 } } });
    let mut kc = [0usize; 5]; for k in ek { kc[k] += 1; }
    lines.push(format!("pro-T vs pro-CT end kinds /2000: timeout {} t_elim {} ct_elim {} explode {} defuse {}", kc[0], kc[1], kc[2], kc[3], kc[4]));
    let pp: Vec<f64> = par_map(&paths, threads, nh, &|s, h| (0..ROUNDS).map(|r| { let mut st = 0xfeed ^ (h as u64 * 7919 + r as u64 * 104729); let (a, b, c, d) = (rnd(&mut st), rnd(&mut st), rnd(&mut st), rnd(&mut st)); rollout(s, &pro_t(a, b), &pro_ct(c, d), HB + h as u64 * 100 + r as u64) as u8 as f64 }).sum());
    lines.push(row("T win: pro-T vs pro-CT (sanity)", pp));
    let cfgs: [(&str, bool, bool, Opp); 4] = [("T win: Nash T vs pro-CT", true, false, Opp::Pro(pro_ct)), ("T win: safe-exploit T vs pro-CT", true, true, Opp::Pro(pro_ct)),
        ("CT win: Nash CT vs pro-T", false, false, Opp::Pro(pro_t)), ("CT win: safe-exploit CT vs pro-T", false, true, Opp::Pro(pro_t))];
    for (name, is_t, ex, ok) in cfgs {
        let (sd, mine, opp) = if is_t { (&tside, &ts, &cs) } else { (&cside, &cs, &ts) };
        lines.push(row(name, par_map(&paths, threads, nh, &|s, h| half(s, sd, mine, opp, is_t, ex, ok, h))));
    }
    lines.push(format!("total t={:.0}s", t0.elapsed().as_secs_f64()));
    let txt = lines.join("\n"); println!("{txt}"); std::fs::write(&out, txt + "\n").ok();
}
