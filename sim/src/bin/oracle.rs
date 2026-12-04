use sim::{plans::*, policy::*};
use std::time::{Duration, Instant};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: f64| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d);
    let stub = env!("CARGO_MANIFEST_DIR");
    let pick = |f: &str| { let d = format!("{stub}/../data/derived/{f}"); if std::path::Path::new(&d).exists() { d } else { format!("{stub}/stubs/{f}") } };
    let paths = Paths { grid: pick("dust2_grid.json"), combat: pick("combat.json") };
    let (threads, k, samples, iters, n_cem, m) = (get("--threads", 4.0) as usize, get("--k", 8.0) as usize, get("--samples", 64.0) as usize, get("--cem", 8.0) as usize, get("--n", 48.0) as usize, get("--m", 200.0) as usize);
    let full = get("--full", 0.0) > 0.0;
    let t0 = Instant::now();
    let deadline = t0 + Duration::from_secs_f64(get("--minutes", 11.0) * 60.0);
    let total = t0 + Duration::from_secs_f64(get("--total", 24.0) * 60.0);
    const MS: u64 = 1_000_000; // matrix seeds, disjoint from CEM seeds
    let mut ts: Vec<Strat> = T_PLANS.iter().map(|&p| Strat::Scr(p)).collect();
    let mut cs: Vec<Strat> = CT_PLANS.iter().map(|&p| Strat::Scr(p)).collect();
    let cell = |t: &Strat, c: &Strat| par_map(&paths, threads, 1, &|s, _| { let mut w = 0.0; for r in 0..m { if rollout(s, t, c, MS + r as u64) { w += 1.0; } } w / m as f64 })[0];
    let row = |t: &Strat, cs: &[Strat]| par_map(&paths, threads, cs.len(), &|s, j| { let mut w = 0.0; for r in 0..m { if rollout(s, t, &cs[j], MS + r as u64) { w += 1.0; } } w / m as f64 });
    let col = |c: &Strat, ts: &[Strat]| par_map(&paths, threads, ts.len(), &|s, i| { let mut w = 0.0; for r in 0..m { if rollout(s, &ts[i], c, MS + r as u64) { w += 1.0; } } w / m as f64 });
    let mut mat: Vec<Vec<f64>> = ts.iter().map(|t| row(t, &cs)).collect();
    let _ = cell;
    println!("iter exploit_T exploit_CT value  (T win rate; M={m} rollouts/cell, CEM {samples}x{iters}x{n_cem})");
    for it in 0..k {
        let (x, y, v) = nash(&mat);
        let ct_opp: Vec<(Strat, f64)> = cs.iter().cloned().zip(y.iter().cloned()).filter(|o| o.1 > 1e-3).collect();
        let t_opp: Vec<(Strat, f64)> = ts.iter().cloned().zip(x.iter().cloned()).filter(|o| o.1 > 1e-3).collect();
        let sd = 77 + it as u64;
        let (bt, _) = cem(D, samples, iters, sd, Some(deadline), &|xs| par_map(&paths, threads, xs.len(), &|s, i| mix_eval(s, true, &Strat::T(TP::decode(&xs[i])), &ct_opp, n_cem, 5000)));
        let (bc, _) = cem(D, samples, iters, sd + 1000, Some(deadline), &|xs| par_map(&paths, threads, xs.len(), &|s, i| mix_eval(s, false, &Strat::C(CP::decode(&xs[i])), &t_opp, n_cem, 5000)));
        let (nt, nc) = (Strat::T(TP::decode(&bt)), Strat::C(CP::decode(&bc)));
        let rt = row(&nt, &cs); let rc = col(&nc, &ts);
        let bt_v: f64 = rt.iter().zip(&y).map(|(a, b)| a * b).sum();
        let bc_v: f64 = rc.iter().zip(&x).map(|(a, b)| a * b).sum();
        let (et, ec) = (bt_v - v, v - bc_v);
        println!("{it} {et:.4} {ec:.4} {v:.4}  t={:.0}s  newT {} newC {}", t0.elapsed().as_secs_f64(), nt.name(), nc.name());
        if et <= 0.01 && ec <= 0.01 { break; }
        for (i, r) in mat.iter_mut().enumerate() { r.push(rc[i]); }
        ts.push(nt); cs.push(nc);
        let mut nr = rt; nr.push(cell(&ts[ts.len() - 1], &cs[cs.len() - 1]));
        mat.push(nr);
        if Instant::now() > deadline { println!("wall-clock stop"); break; }
    }
    let (x, y, v) = nash(&mat);
    println!("\npayoff matrix (rows T, cols CT, T win rate)");
    print!("{:34}", ""); for j in 0..cs.len() { print!(" c{j:<5}"); } println!();
    for (i, r) in mat.iter().enumerate() { print!("t{i:<2} {:30}", ts[i].name()); for v in r { print!(" {v:.3} "); } println!(); }
    for (j, c) in cs.iter().enumerate() { println!("c{j} = {}", c.name()); }
    println!("\nnash value (T win) {v:.4}");
    println!("T mix:  {}", x.iter().enumerate().filter(|p| *p.1 > 0.01).map(|(i, w)| format!("t{i}={w:.2}")).collect::<Vec<_>>().join(" "));
    println!("CT mix: {}", y.iter().enumerate().filter(|p| *p.1 > 0.01).map(|(i, w)| format!("c{i}={w:.2}")).collect::<Vec<_>>().join(" "));
    let (nts, ncs) = (T_PLANS.len(), CT_PLANS.len());
    let rowmin = |i: usize| (0..ncs).map(|j| mat[i][j]).fold(1.0, f64::min);
    let bt = (0..nts).max_by(|&a, &b| rowmin(a).partial_cmp(&rowmin(b)).unwrap()).unwrap();
    let colmin = |j: usize| (0..nts).map(|i| 1.0 - mat[i][j]).fold(1.0, f64::min);
    let bc = (0..ncs).max_by(|&a, &b| colmin(a).partial_cmp(&colmin(b)).unwrap()).unwrap();
    println!("\nNash T vs scripted CT (best scripted T = {:?}); win%", T_PLANS[bt]);
    let mut ok_t = true;
    for j in 0..ncs { let n: f64 = (0..ts.len()).map(|i| x[i] * mat[i][j]).sum(); let best = (0..nts).map(|i| mat[i][j]).fold(0.0, f64::max);
        println!("  vs {:?}: nash {:.1} | best-scripted-T {:.1} | per-plan best {:.1} | diff {:+.1}", CT_PLANS[j], 100.0 * n, 100.0 * mat[bt][j], 100.0 * best, 100.0 * (n - mat[bt][j])); ok_t &= n - mat[bt][j] >= 0.03; }
    println!("Nash CT vs scripted T (best scripted CT = {:?}); win%", CT_PLANS[bc]);
    let mut ok_c = true;
    for i in 0..nts { let n: f64 = (0..cs.len()).map(|j| y[j] * (1.0 - mat[i][j])).sum(); let best = (0..ncs).map(|j| 1.0 - mat[i][j]).fold(0.0, f64::max);
        println!("  vs {:?}: nash {:.1} | best-scripted-CT {:.1} | per-plan best {:.1} | diff {:+.1}", T_PLANS[i], 100.0 * n, 100.0 * (1.0 - mat[i][bc]), 100.0 * best, 100.0 * (n - (1.0 - mat[i][bc]))); ok_c &= n > 1.0 - mat[i][bc]; }
    let (dt, dc) = (x.iter().filter(|&&w| w >= 0.1).count(), y.iter().filter(|&&w| w >= 0.1).count());
    println!("distinct (weight>=0.1): T {dt} CT {dc}");
    println!("DONE(old) criteria: T>=+3 everywhere {ok_t}; CT better everywhere {ok_c}; T distinct>=3 {}", dt >= 3);

    // ---- exploitability: fresh CEM best response vs each target, same budget as double oracle ----
    let br_strat = |br_t: bool, target: &[(Strat, f64)], seed: u64| -> Strat {
        let dec = |v: &[f64]| if br_t { Strat::T(TP::decode(v)) } else { Strat::C(CP::decode(v)) };
        let (b, _) = cem(D, samples, iters, seed, Some(total), &|xs| par_map(&paths, threads, xs.len(), &|s, i| mix_eval(s, br_t, &dec(&xs[i]), target, n_cem, 5000)));
        dec(&b)
    };
    let best_resp = |br_t: bool, target: &[(Strat, f64)], pop: &[Strat], seed: u64| -> f64 {
        let mut cands = pop.to_vec(); cands.push(br_strat(br_t, target, seed));
        par_map(&paths, threads, cands.len(), &|s, i| mix_eval(s, br_t, &cands[i], target, m, MS)).into_iter().fold(0.0, f64::max)
    };
    let mixl = |p: &[Strat], w: &[f64]| -> Vec<(Strat, f64)> { p.iter().cloned().zip(w.iter().cloned()).filter(|o| o.1 > 1e-3).collect() };
    println!("\nexploitability: worst-case win of target vs fresh CEM best response (also tried vs whole population), M={m}");
    let wnash = 1.0 - best_resp(false, &mixl(&ts, &x), &cs, 9001);
    println!("  T  NashT worst-case T win {:.1}", 100.0 * wnash);
    if full {
        let mut wt = vec![wnash];
        for i in 0..nts { wt.push(1.0 - best_resp(false, &[(ts[i], 1.0)], &cs, 9002 + i as u64)); }
        let mut wc = vec![1.0 - best_resp(true, &mixl(&cs, &y), &ts, 9101)];
        for j in 0..ncs { wc.push(1.0 - best_resp(true, &[(cs[j], 1.0)], &ts, 9102 + j as u64)); }
        println!("  T  scripted worst-case: {:?}\n  CT NashCT then scripted worst-case: {:?}", wt, wc);
    }

    // ---- adaptive T v2: per observation bucket a MIX over the T population; restricted game vs CT plans ----
    const NB: usize = 7; // 6 buckets + "never saw a CT"
    let bname = ["A", "A+push", "B", "B+push", "even", "even+push", "none"];
    let sup: Vec<usize> = (0..ts.len().min(16)).filter(|&i| x[i] > 0.01).collect();
    let kk = sup.len();
    let mut pre = [0f32; 16]; for &i in &sup { pre[i] = x[i] as f32; }
    let pop = pop16(&ts);
    let probe = |k: usize| { let mut mix = [[0f32; 16]; 6]; for b in 0..6 { mix[b][sup[k]] = 1.0; } Strat::AdM(AdM { pop, pre, mix }) };
    // per CT plan: pb[b] = P(bucket), u[k][b] = win rate continuing with sup[k] given bucket b
    let est = |c: &Strat| -> ([f64; NB], Vec<[f64; NB]>) {
        let raw = par_map(&paths, threads, kk, &|s, k| { let mut v = [(0.0, 0.0); NB]; let pr = probe(k);
            for r in 0..m { let (w, b) = rollout_b(s, &pr, c, MS + r as u64); let b = b.unwrap_or(6); v[b].1 += 1.0; if w { v[b].0 += 1.0; } } v });
        let mut pb = [0.0; NB]; for v in &raw { for b in 0..NB { pb[b] += v[b].1 / (m * kk) as f64; } }
        let u = raw.iter().map(|v| { let all: f64 = v.iter().map(|e| e.0).sum::<f64>() / m as f64; let mut o = [0.0; NB]; for b in 0..NB { o[b] = if v[b].1 >= 5.0 { v[b].0 / v[b].1 } else { all }; } o }).collect();
        (pb, u)
    };
    let solve = |ests: &[([f64; NB], Vec<[f64; NB]>)]| -> ([[f64; 16]; 6], f64) {
        let nc = ests.len(); let eta = 0.05;
        let (mut ws, mut wq) = (vec![[1.0f64; 16]; 6], vec![1.0f64; nc]); let mut avg = [[0.0f64; 16]; 6];
        let norm = |v: &mut [f64]| { let t: f64 = v.iter().sum(); for e in v.iter_mut() { *e /= t; } };
        let mut sig = [[0.0f64; 16]; 6];
        for it in 0..20000 {
            for b in 0..6 { sig[b] = [0.0; 16]; for k in 0..kk { sig[b][k] = ws[b][k]; } norm(&mut sig[b][..kk]); }
            let mut q = wq.clone(); norm(&mut q);
            for b in 0..6 { for k in 0..kk { let g: f64 = (0..nc).map(|c| q[c] * ests[c].0[b] * ests[c].1[k][b]).sum(); ws[b][k] *= (eta * g).exp(); } norm(&mut ws[b][..kk]); }
            for c in 0..nc { let v: f64 = (0..NB).map(|b| ests[c].0[b] * if b < 6 { (0..kk).map(|k| sig[b][k] * ests[c].1[k][b]).sum::<f64>() } else { ests[c].1[0][6] }).sum(); wq[c] *= (-eta * v).exp(); }
            norm(&mut wq);
            if it >= 5000 { for b in 0..6 { for k in 0..kk { avg[b][k] += sig[b][k] / 15000.0; } } }
        }
        let val = (0..nc).map(|c| (0..NB).map(|b| ests[c].0[b] * if b < 6 { (0..kk).map(|k| avg[b][k] * ests[c].1[k][b]).sum::<f64>() } else { ests[c].1[0][6] }).sum::<f64>()).fold(1.0, f64::min);
        (avg, val)
    };
    let mut cl: Vec<Strat> = cs.clone();
    let mut ests: Vec<_> = cl.iter().map(|c| est(c)).collect();
    println!("\nobservation confusion: P(bucket | CT plan), %  (cols: {})", bname.join(" "));
    for j in 0..ncs { println!("  {:10} {}", format!("{:?}", CT_PLANS[j]), ests[j].0.iter().map(|p| format!("{:5.1}", 100.0 * p)).collect::<Vec<_>>().join(" ")); }
    let mk = |avg: &[[f64; 16]; 6]| { let mut mix = [[0f32; 16]; 6]; for b in 0..6 { for k in 0..kk { mix[b][sup[k]] = avg[b][k] as f32; } } Strat::AdM(AdM { pop, pre, mix }) };
    let (mut avg, mut val) = solve(&ests);
    println!("restricted-game value (min over {} CT plans) {:.3}  (Nash {:.3})", cl.len(), val, v);
    for round in 0..2 {
        let adm = mk(&avg);
        let br = br_strat(false, &[(adm, 1.0)], 9400 + round);
        cl.push(br); ests.push(est(&br));
        let r = solve(&ests); avg = r.0; val = r.1;
        println!("DO round {round}: +CT {}  value {:.3}  t={:.0}s", br.name(), val, t0.elapsed().as_secs_f64());
    }
    let adm = mk(&avg);
    println!("\nadaptive T per-bucket mix over T pop (t index: weight)");
    for b in 0..6 { println!("  {:10} {}", bname[b], (0..kk).map(|k| format!("t{}={:.2}", sup[k], avg[b][k])).collect::<Vec<_>>().join(" ")); }
    let vs = par_map(&paths, threads, ncs, &|s, j| mix_eval(s, true, &adm, &[(cs[j], 1.0)], m, MS));
    println!("adaptive T vs scripted CT (win%): adaptive | nash | best scripted T | best of whole T pop");
    let mut beat = 0;
    for j in 0..ncs {
        let nsh: f64 = (0..ts.len()).map(|i| x[i] * mat[i][j]).sum();
        let bs = (0..nts).map(|i| mat[i][j]).fold(0.0, f64::max); let bp = (0..ts.len()).map(|i| mat[i][j]).fold(0.0, f64::max);
        println!("  vs {:?}: {:.1} | {:.1} | {:.1} | {:.1}", CT_PLANS[j], 100.0 * vs[j], 100.0 * nsh, 100.0 * bs, 100.0 * bp); if vs[j] > nsh { beat += 1; }
    }
    let adx = 1.0 - best_resp(false, &[(adm, 1.0)], &cl, 9301);
    println!("adaptive worst-case T win vs fresh CEM CT / extended CT set {:.1} (Nash {:.1}) -> not more exploitable: {}", 100.0 * adx, 100.0 * wnash, adx >= wnash);
    println!("adaptive beats Nash vs {beat}/{ncs} scripted CT (need >=3): {}", beat >= 3);
    let mut out = format!("nash value {v:.4}\nT mix: {}\nCT mix: {}\n", mixl(&ts, &x).iter().map(|(s, w)| format!("{w:.3}*{s:?}")).collect::<Vec<_>>().join(" + "), mixl(&cs, &y).iter().map(|(s, w)| format!("{w:.3}*{s:?}")).collect::<Vec<_>>().join(" + "));
    out += &format!("adaptive pre-contact mix = Nash T mix; sup plans {:?}\n", sup);
    for b in 0..6 { out += &format!("bucket {} : {}\n", bname[b], (0..kk).map(|k| format!("t{}={:.3}", sup[k], avg[b][k])).collect::<Vec<_>>().join(" ")); }
    for &i in &sup { out += &format!("t{i} = {:?}\n", ts[i]); }
    std::fs::write("oracle_policy.txt", &out).unwrap();
}
