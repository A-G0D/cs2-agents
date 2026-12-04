//! Feature shift check: 200 model-bot rounds on the grid; per-feature mean/sd/share non-zero vs stubs/feat_stats.txt (real).
//! usage: featshift [rounds]
use sim::{combat::Combat, intent::*, map::Map, plans::*, safeexp::*, sim::*};
use std::rc::Rc;
fn main() {
    let n: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(200);
    let d = format!("{}/stubs", env!("CARGO_MANIFEST_DIR"));
    let txt = ["oracle_policy.txt".to_string(), format!("{}/../weights/oracle_policy.txt", env!("CARGO_MANIFEST_DIR"))].iter().find_map(|p| std::fs::read_to_string(p).ok()).expect("oracle_policy.txt");
    let mix = |head: &str| -> Vec<(Strat, f64)> { let line = txt.lines().find(|l| l.starts_with(head)).unwrap();
        let v: Vec<(Strat, f64)> = line[head.len()..].split(" + ").filter_map(|t| { let w: f64 = t.split('*').next()?.trim().parse().ok()?; parse_mix(&format!("X: {t}"), "X: ").into_iter().next().map(|s| (s, w)) }).collect();
        let z: f64 = v.iter().map(|x| x.1).sum(); v.into_iter().map(|(s, w)| (s, w / z)).collect() };
    let (nt, nc) = (mix("T mix:"), mix("CT mix:"));
    let pick = |m: &[(Strat, f64)], u: f64| m[draw(&m.iter().map(|x| x.1).collect::<Vec<_>>(), u)].0.clone();
    let r = Real::load(&format!("{d}/intent_model.txt")).unwrap();
    let map = Rc::new(Map::load(&format!("{d}/dust2_grid_full.json")).unwrap()); let cb = Rc::new(Combat::load(&format!("{d}/combat.json")).unwrap());
    let pm = PlaceMap::load(&format!("{d}/grid_places.txt"), &map);
    let pid: Vec<Option<usize>> = r.places.iter().map(|n| pm.names.iter().position(|x| x == n).map(|k| k + 1)).collect();
    let real_mix: Vec<f64> = std::fs::read_to_string(format!("{d}/pro_intent_mix.txt")).unwrap().split_whitespace().filter_map(|v| v.parse().ok()).collect();
    let names: Vec<String> = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/derived/intent_features.txt")).unwrap().lines().filter(|l| !l.starts_with('#')).map(|l| l.split('\t').nth(1).unwrap_or("?").to_string()).collect();
    let rs: Vec<(f64, f64)> = std::fs::read_to_string(format!("{d}/feat_stats.txt")).unwrap().lines().filter(|l| !l.starts_with('#')).map(|l| { let mut t = l.split_whitespace().map(|v| v.parse::<f64>().unwrap()); (t.next().unwrap(), t.next().unwrap()) }).collect();
    let run = |clamp: &[usize]| -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, Vec<f64>) {
    let mut s = Sim::new(map.clone(), cb.clone(), 0);
    let mut mixc = vec![0f64; NI];
    let (mut sum, mut sq, mut nz, mut cnt) = (vec![0f64; NF], vec![0f64; NF], vec![0f64; NF], 0f64);
    for k in 0..n {
        let (mut st, seed) = (k as u64 + 77, MS + k as u64);
        let (ts, cs) = (pick(&nt, rnd(&mut st)), pick(&nc, rnd(&mut st))); let mt = k % 2 == 0;
        s.rng = Rng::new(seed); s.match_over = true; s.next_round();
        let mut st = seed ^ 0xA5A5; let mut f = Feat::new(&pm, &r.places);
        let (mut it, mut pl) = ([0usize; 10], [0usize; 10]); let mut a = [Action::None; 10];
        while !s.done {
            if s.tick % 8 == 0 { f.update(&s, &pm);
                for i in 0..10 { if (i < 5) != mt || !s.p[i].alive { continue; }
                    let trig = if s.tick % 32 == 0 { 0 } else if let Some(g) = f.pend[i] { g } else { continue };
                    f.pend[i] = None; let mut ob = f.obs(&s, &pm, i, trig); for &j in clamp { ob[j] = rs[j].0 as f32; }
                    if trig == 0 { cnt += 1.0; for j in 0..NF { let v = ob[j] as f64; sum[j] += v; sq[j] += v * v; if v != 0.0 { nz[j] += 1.0; } } }
                    let th = r.theta_eff(5 * (seed % 128) as usize + i % 5, i < 5);
                    let (pi, pt) = r.probs(&ob, &th); it[i] = sample(&pi, rnd(&mut st) as f32); if trig == 0 { mixc[it[i]] += 1.0; }
                    pl[i] = match pid[sample(&pt, rnd(&mut st) as f32)] { Some(x) => x, None => default_place(&s, &pm, i, it[i]) };
                    if trig == 0 { f.note(&s, i, it[i]); } } }
            for i in 0..10 { a[i] = if s.tick % 8 != 0 { Action::None } else if (i < 5) == mt { if s.p[i].alive { exec(&s, &pm, i, it[i], pl[i]) } else { Action::None } } else { (if i < 5 { &ts } else { &cs }).act(&s, i) }; }
            s.step(&a, 1); if s.tick > ROUND_TICKS + FUSE_TICKS + 2000 { break; }
        }
    }
    (sum, sq, nz, cnt, mixc) };
    let (sum, sq, nz, cnt, m0) = run(&[]);
    println!("decisions(trig0)={cnt} rounds={n}\nidx name sim_mean sim_sd sim_nz real_mean real_sd smd");
    let mut rows: Vec<(f64, usize)> = vec![];
    for j in 0..NF { let m = sum[j] / cnt; let sd = (sq[j] / cnt - m * m).max(0.0).sqrt(); let smd = (m - rs[j].0) / rs[j].1.max(0.02);
        println!("{j} {} {m:.4} {sd:.4} {:.4} {:.4} {:.4} {smd:.2}", names[j], nz[j] / cnt, rs[j].0, rs[j].1); rows.push((smd.abs(), j)); }
    rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("TOP15 by |smd|:"); for (v, j) in rows.iter().take(15) { println!("{j} {} {v:.2}", names[*j]); }
    let tv = |m: &[f64]| { let z: f64 = m.iter().sum(); 0.5 * m.iter().zip(&real_mix).map(|(a, b)| (a / z - b).abs()).sum::<f64>() };
    println!("CLAMP group tv intent5_share (prev_* skipped: real means are placeholders, feat_stats.py:13 prev=I.K)\nnone {:.3} {:.3}", tv(&m0), m0[5] / m0.iter().sum::<f64>());
    let grp = |n: &str| -> String { for g in ["wclass", "prev_", "own_", "mates_", "enemy_seen_", "trig"] { if n.starts_with(g) { return g.into(); } }
        (if n == "mate_death_recency" || n.starts_with("info_") { "info" } else if n.starts_with("mate_death_") { "mate_death_" } else if n.starts_with("t_s") { "time" } else if n.starts_with("n_") { "counts" } else if n.starts_with("bomb") || n.starts_with("plant") { "bomb" } else if n.starts_with("move") { "move" } else { n }).into() };
    let mut gs: Vec<String> = vec![]; for n in &names { let g = grp(n); if !gs.contains(&g) { gs.push(g); } }
    for g in gs { if g == "prev_" { continue; } let idx: Vec<usize> = (0..NF).filter(|&j| grp(&names[j]) == g).collect();
        let (_, _, _, _, m) = run(&idx); println!("{g} {:.3} {:.3}", tv(&m), m[5] / m.iter().sum::<f64>()); }
}
