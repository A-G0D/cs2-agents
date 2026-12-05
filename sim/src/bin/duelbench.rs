use sim::duel::*;
use std::fmt::Write;
use std::time::Instant;

const CB: [&str; 3] = ["0-64", "64-160", "160-320"];
fn med(v: &mut Vec<f64>) -> f64 { if v.is_empty() { return f64::NAN; } v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }
fn stats(o: &mut String, a: &Arena) {
    let sp: f64 = a.spd_shots.iter().sum(); let cb: f64 = a.bin_shots.iter().sum();
    writeln!(o, "    shots at speed 0/72/143+: {:.3} / {:.3} / {:.3}  (pros 0.650 / 0.307 / 0.043)", a.spd_shots[0] / sp, a.spd_shots[1] / sp, a.spd_shots[2] / sp).unwrap();
    writeln!(o, "    crouched shots at burst 1-2 / 3-5 / 6+ (share of crouched shots): {:.3} / {:.3} / {:.3}  (pros 0.125 / 0.331 / 0.473)", a.bin_shots[0] / cb, a.bin_shots[1] / cb, a.bin_shots[2] / cb).unwrap();
    writeln!(o, "    median burst length {:.1} shots (pros 2)", med(&mut a.bursts.clone())).unwrap();
    writeln!(o, "    pauses with movement {:.3} of {} (pros 0.587)", a.pauses[1] / a.pauses[0].max(1.0), a.pauses[0]).unwrap();
    writeln!(o, "    duels with nobody dead {:.3} (pros 0.126)", a.nobody_dead).unwrap();
    writeln!(o, "    median first hit to death {:.3} s over {} deaths (pros 0.17)", med(&mut a.hit_to_death.clone()), a.hit_to_death.len()).unwrap();
}

fn main() {
    let m = Model::load(&Model::default_path()).unwrap();
    let list: [(usize, usize, usize); 10] = [(0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 1, 1), (1, 1, 0), (1, 1, 1), (0, 2, 1), (0, 2, 2), (0, 0, 1)];
    // DUEL_ONLY=1 -> cell (0,0,1,0.5); DUEL_ONLY="a,b,d,c" -> class a v class b, distance index d, c
    let only: Option<(usize, usize, usize, f64)> = std::env::var("DUEL_ONLY").ok().map(|v| { let f: Vec<&str> = v.split(',').collect();
        if f.len() == 4 { (f[0].parse().unwrap(), f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap()) } else { (0, 0, 1, 0.5) } });
    let list = &list[..9]; // the tenth entry was a duplicate; nine matchups
    let t0 = Instant::now(); let mut o = String::new(); let mut cut = vec![];
    let (mut i1, mut i2, mut i3, mut i6, mut sp, mut dg) = (String::new(), String::new(), String::new(), String::new(), String::new(), String::new());
    let (mut allm, mut maxex, mut e2, mut e3) = (vec![], 0.0f64, true, 0.0f64);
    let mut per: Vec<Vec<(f64, String)>> = vec![vec![]; 6];
    let (mut peek, mut i4, mut e4) = (String::new(), String::new(), String::new());
    for (k, &(ca, cb, d)) in list.iter().enumerate() {
        if t0.elapsed().as_secs() > std::env::var("DUEL_BUDGET").ok().and_then(|v| v.parse().ok()).unwrap_or(1200) { cut.push(format!("{} v {} @{}", CLS[ca], CLS[cb], DIST[d])); continue; }
        let _ = k;
        if let Some(o) = &only { if (ca, cb, d) != (o.0, o.1, o.2) { continue; } }
        for c in match &only { Some(o) => vec![o.3], None => vec![0.0, 0.5] } {
            let s = Solved::solve_cv(m.clone(), ca, cb, d, c, 2, 400, ca == 0 && cb == 0 && d == 1);
            let name = format!("{} v {} @{} c={}", CLS[ca], CLS[cb], DIST[d], c);
            writeln!(i1, "  {name}: value {:+.5}  (sweeps {}, final change {:.2e})", s.v[start_idx()], s.sweeps, s.delta).unwrap();
            writeln!(i6, "  {name}: {:.1} s", s.secs).unwrap();
            if ca == cb { e3 = e3.max(s.v[start_idx()].abs()); }
            let (ea, eb) = s.exploit(start_idx()); maxex = maxex.max(ea).max(eb);
            writeln!(i3, "  {name}: best-response gain A {:+.5} B {:+.5}", ea, eb).unwrap();
            if ca == cb {
                for f in 0..6 {
                    let a = arena(&m, ca, cb, d, c, &Pol::Solved(&s), &Pol::Fix(f), 20000, 1000 + (k * 100 + f * 2) as u64 + (c > 0.0) as u64, (start_own(), start_own()));
                    writeln!(i2, "  {name} v {}: win {:.3} loss {:.3} neither {:.3} mean {:+.4} [{:+.4}, {:+.4}]", FIX[f], a.win, a.loss, a.neither, a.mean, a.lo, a.hi).unwrap();
                    if a.mean < -0.01 { e2 = false; }
                    per[f].push((a.mean, format!("{name} v {}", FIX[f])));
                    allm.push((a.mean, format!("{name} v {}", FIX[f])));
                    if ca == 0 && d == 1 && c == 0.5 && (f == 0 || f == 3) {
                        let ev = m.vi(ca, cb, d, c, &Pol::Solved(&s), &Pol::Fix(f), &[start_idx()])[start_idx()];
                        let ad = arena_opt(&m, ca, cb, d, c, &Pol::Solved(&s), &Pol::Fix(f), 20000, 5000 + f as u64, (start_own(), start_own()), true);
                        writeln!(e4, "  v {}: arena {:+.4} model {:+.4} diff {:+.4} (need <= 0.015); arena with health re-binned {:+.4} diff {:+.4}", FIX[f], a.mean, ev, (a.mean - ev).abs(), ad.mean, (ad.mean - ev).abs()).unwrap();
                    }
                }
                if ca == 0 && d == 1 {
                    let a = arena(&m, ca, cb, d, c, &Pol::Solved(&s), &Pol::Solved(&s), 20000, 77, (start_own(), start_own()));
                    writeln!(i4, "  c={c}, rifle mirror @900, solved v solved, 20000 duels:").unwrap(); stats(&mut i4, &a);
                }
                if ca == 0 && d == 1 {
                    for (ia, ib) in [(0usize, 0usize), (0, 2), (1, 1)] {
                        let (oa, ob) = (Own { cv: ia, ..start_own() }, Own { cv: ib, ..start_own() });
                        let a = arena(&m, ca, cb, d, c, &Pol::Solved(&s), &Pol::Solved(&s), 20000, 99, (oa, ob));
                        let rs = a.reach[0] + a.reach[1];
                        let ex = s.exploit(gidx(&oa, &ob));
                        writeln!(sp, "  start A {} / B {}, c={c}: value {:+.4}, nobody dead {:.3}, cover reached {:.3} (A share {:.3}, B share {:.3}), exploit {:+.4}", CB[ia], CB[ib], s.v[gidx(&oa, &ob)], a.nobody_dead, rs, a.reach[0] / rs.max(1e-12), a.reach[1] / rs.max(1e-12), ex.0.max(ex.1)).unwrap();
                        if c == 0.5 { stats(&mut sp, &a); }
                    }
                }
                if ca == 0 && c == 0.5 {
                    let pk = Own { sp: 3, ..start_own() };
                    writeln!(peek, "  rifle mirror @{}: value to the holder {:+.4}", DIST[d], -s.v[gidx(&pk, &start_own())]).unwrap();
                }
            }
            for e in DIAG.lock().unwrap().drain(..) { writeln!(dg, "  {name}: {e}").unwrap(); }
            drop(s);
            // a run of an hour or more keeps its finished matchups if it is stopped
            std::fs::write(format!("{}/../results/duelbench_partial.txt", env!("CARGO_MANIFEST_DIR")), format!("{i1}\n{i2}\n{i3}\n{e4}\n{i6}\nmaxex {maxex} e2 {e2} e3 {e3}\n")).unwrap();
        }
    }
    allm.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    writeln!(o, "duelbench v3: total {:.0} s, 2 threads, release\n", t0.elapsed().as_secs_f64()).unwrap();
    writeln!(o, "CUT for the 20 minute budget: {}\n", if cut.is_empty() { "nothing".into() } else { cut.join(", ") }).unwrap();
    writeln!(o, "1. GAME VALUE at the standard start (value to A)\n{i1}").unwrap();
    writeln!(o, "2. ARENA, solved A v fixed B, 20000 duels per cell, mirror matchups\n{i2}").unwrap();
    for f in 0..6 { let mut v: Vec<f64> = per[f].iter().map(|e| e.0).collect(); if v.is_empty() { continue; } v.sort_by(|a, b| a.partial_cmp(b).unwrap()); writeln!(o, "  {}: min {:+.4} median {:+.4}", FIX[f], v[0], v[v.len() / 2]).unwrap(); }
    writeln!(o, "  three weakest cells:").unwrap(); for e in allm.iter().take(3) { writeln!(o, "    {} mean {:+.4}", e.1, e.0).unwrap(); }
    writeln!(o, "\n3. EXPLOITABILITY (single-player value iteration, standard start)\n{i3}").unwrap();
    writeln!(o, "4. WHAT THE SOLVED POLICY DOES\n{i4}").unwrap();
    writeln!(o, "4b. START COVER PAIRS (rifle v rifle @900, solved v solved, 20000 duels)\n{sp}").unwrap();
    writeln!(o, "5. PEEKER START (A at top speed, B still, c=0.5; pro holders win 0.584 / 0.672 / 0.761 by another definition)\n{peek}").unwrap();
    writeln!(o, "6. SOLVE SECONDS\n{i6}").unwrap();
    writeln!(o, "DIAG simplex retries {} unresolved {} vi cap hits {}", SIMPLEX_RETRY.load(std::sync::atomic::Ordering::Relaxed), SIMPLEX_BAD.load(std::sync::atomic::Ordering::Relaxed), VI_CAP.load(std::sync::atomic::Ordering::Relaxed)).unwrap();
    writeln!(o, "DIAG cells:\n{dg}").unwrap();
    writeln!(o, "PASS LINES (reported, nothing tuned)\n  E1 max exploitability {maxex:.5} (<= 0.02, and every best-response check converged): {}\n  E2 every arena mean >= -0.01: {}\n  E3 max |mirror value| {e3:.5} (<= 0.005): {}\n  E4:\n{e4}", maxex <= 0.02 && VI_CAP.load(std::sync::atomic::Ordering::Relaxed) == 0, e2, e3 <= 0.005).unwrap();
    let p = format!("{}/../results/duelbench_result.txt", env!("CARGO_MANIFEST_DIR"));
    std::fs::write(&p, &o).unwrap(); print!("{o}");
}
