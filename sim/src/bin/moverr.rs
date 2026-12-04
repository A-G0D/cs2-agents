// Movement replay error. usage: moverr [data/mv]. Split: sorted matches, every 4th is held out (16 of 64).
use sim::movement::*;
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Row { tick: u32, pid: u8, rnd: u8, hp: u8, flags: u16, wid: u16, duck: f64, p: [f64; 3], v: [f64; 3], yaw: f64, hit: bool }
impl Row { fn f(&self, b: u16) -> bool { self.flags >> b & 1 == 1 } }

fn load(path: &str) -> Vec<Row> {
    let b = std::fs::read(path).unwrap();
    let f = |c: &[u8], o: usize| f32::from_le_bytes(c[o..o + 4].try_into().unwrap()) as f64;
    let mut rows: Vec<Row> = b.chunks_exact(52).map(|c| Row {
        tick: u32::from_le_bytes(c[0..4].try_into().unwrap()), pid: c[4], rnd: c[5], hp: c[10], flags: u16::from_le_bytes([c[6], c[7]]),
        wid: u16::from_le_bytes([c[8], c[9]]), duck: c[11] as f64 / 255.0,
        p: [f(c, 12), f(c, 16), f(c, 20)], v: [f(c, 24), f(c, 28), f(c, 32)], yaw: f(c, 36), hit: false }).collect();
    // hit recently: health dropped between consecutive ticks within the last 32 ticks
    let hp: Vec<u8> = b.chunks_exact(52).map(|c| c[10]).collect();
    let mut last = i64::MIN / 2;
    for i in 0..rows.len() {
        if i > 0 && rows[i - 1].pid == rows[i].pid && rows[i - 1].tick + 1 == rows[i].tick && hp[i] < hp[i - 1] { last = rows[i].tick as i64; }
        else if i == 0 || rows[i - 1].pid != rows[i].pid { last = i64::MIN / 2; }
        rows[i].hit = rows[i].tick as i64 - last <= 32;
    }
    rows
}
fn load_grid(dir: &str, ms: &[String]) -> Grid {
    let mut g = Grid::default();
    for m in ms {
        for l in std::fs::read_to_string(format!("{dir}/{m}.grid")).unwrap().lines() {
            let x: Vec<&str> = l.split(',').collect();
            g.add(x[0].parse().unwrap(), x[1].parse().unwrap(), x[2].parse().unwrap(), x[4].parse().unwrap(), x[5].parse().unwrap());
        }
    }
    g
}
fn pct(v: &mut Vec<f64>, q: f64) -> f64 { if v.is_empty() { return f64::NAN; } v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * q) as usize] }
fn contiguous(r: &[Row], i: usize, n: usize) -> bool { i + n < r.len() && r[i + n].pid == r[i].pid && r[i + n].tick == r[i].tick + n as u32 }

type Maxspeed = HashMap<u16, f64>;
fn input(r: &[Row], i: usize, lag: (usize, usize), ms: &Maxspeed) -> Input {
    let (k, y) = (&r[i + lag.0], &r[i + lag.1]);
    input_from(k.flags, r[i].flags, y.yaw, r[i].duck, *ms.get(&r[i].wid).unwrap_or(&250.0))
}
fn st(r: &Row) -> St { start_state(r.p, r.v, r.f(0)) }

fn main() {
    let dir = std::env::args().nth(1).unwrap_or("data/mv".into());
    let mut ms: Vec<String> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.unwrap().file_name().to_str()?.strip_suffix(".bin").map(String::from)).collect();
    ms.sort();
    let (test, train): (Vec<_>, Vec<_>) = ms.iter().cloned().enumerate().partition(|(i, _)| i % 4 == 3);
    let (test, train): (Vec<String>, Vec<String>) = (test.into_iter().map(|x| x.1).collect(), train.into_iter().map(|x| x.1).collect());
    println!("matches: train {} test {}", train.len(), test.len());
    let tr: Vec<Vec<Row>> = train.iter().map(|m| load(&format!("{dir}/{m}.bin"))).collect();
    let te: Vec<Vec<Row>> = test.iter().map(|m| load(&format!("{dir}/{m}.bin"))).collect();

    // per-weapon maxspeed = p99 of grounded xy speed, walk=0, not ducking, not scoped
    let mut by: HashMap<u16, Vec<f64>> = HashMap::new();
    for r in tr.iter().flatten().filter(|r| r.f(0) && !r.f(8) && !r.f(1) && r.duck < 0.05) { by.entry(r.wid).or_default().push(r.v[0].hypot(r.v[1])); }
    let mut maxs = Maxspeed::new();
    let mut wl: Vec<_> = by.into_iter().collect(); wl.sort_by_key(|x| x.0);
    for (w, mut v) in wl { if v.len() >= 500 { let m = pct(&mut v, 0.99); println!("maxspeed wid {w}: {m:.1} (n={})", v.len()); maxs.insert(w, m); } }

    // training transitions (rows i -> i+1), subsampled
    let mut idx: Vec<(usize, usize)> = vec![];
    for (m, r) in tr.iter().enumerate() { for i in 0..r.len().saturating_sub(2) { if contiguous(r, i, 2) { idx.push((m, i)); } } }
    let step = (idx.len() / 250_000).max(1);
    let idx: Vec<_> = idx.into_iter().step_by(step).collect();
    let vloss = |p: &Params, lag: (usize, usize)| -> f64 {
        idx.iter().map(|&(m, i)| { let r = &tr[m]; let (v, _) = step_vel(p, &st(&r[i]), &input(r, i, lag, &maxs));
            let n = &r[i + 1].v; ((v[0] - n[0]).powi(2) + (v[1] - n[1]).powi(2) + (v[2] - n[2]).powi(2)).sqrt() }).sum::<f64>() / idx.len() as f64
    };
    let mut lag = (0, 0); let mut bl = f64::MAX;
    for l in [(0, 0), (0, 1), (1, 0), (1, 1)] { let x = vloss(&Params::default(), l); println!("lag (keys,yaw)={l:?} default-param vel err {x:.3}"); if x < bl { bl = x; lag = l; } }
    println!("chosen lag {lag:?}; {} fit transitions", idx.len());
    // staged fit: each group of parameters only on the transitions that identify it
    let all = |f: &dyn Fn(&Row, &Row, &Input) -> bool| -> Vec<(usize, usize)> { let mut o = vec![];
        for (m, r) in tr.iter().enumerate() { for i in 0..r.len().saturating_sub(2) { if contiguous(r, i, 2) && f(&r[i], &r[i + 1], &input(r, i, lag, &maxs)) { o.push((m, i)); } } }
        let st_ = (o.len() / 250_000).max(1); o.into_iter().step_by(st_).collect() };
    let sl = |set: &[(usize, usize)], dims: &[usize], p: &Params| -> f64 {
        set.iter().map(|&(m, i)| { let r = &tr[m]; let (v, _) = step_vel(p, &st(&r[i]), &input(r, i, lag, &maxs));
            dims.iter().map(|&d| (v[d] - r[i + 1].v[d]).powi(2)).sum::<f64>().sqrt() }).sum::<f64>() / set.len().max(1) as f64 };
    let ground = all(&|a, b, i| a.f(0) && b.f(0) && !i.jump);
    let takeoff = all(&|a, b, i| a.f(0) && !b.f(0) && i.jump);
    let air = all(&|a, b, _| !a.f(0) && !b.f(0));
    println!("fit sets: ground {} takeoff {} air {}", ground.len(), takeoff.len(), air.len());
    let mut p = Params::default();
    p = fit_idx(&|q| sl(&ground, &[0, 1], q), p, &[0, 2, 3, 4, 5, 6]).0;
    p = fit_idx(&|q| sl(&takeoff, &[2], q), p, &[7]).0;
    p = fit_idx(&|q| sl(&air, &[2], q), p, &[8]).0;
    p = fit_idx(&|q| sl(&air, &[0, 1], q), p, &[1, 9]).0;
    let l = vloss(&p, lag);
    for (n, (a, b)) in NAMES.iter().zip(Params::default().to_vec().iter().zip(p.to_vec().iter())) { println!("  {n}: default {a} fitted {b:.4}"); }

    let g48 = load_grid(&dir, &train);
    println!("grid cells (train48 only): {}", g48.cells.len());
    let mut g48f = load_grid(&dir, &train); let nf = g48f.fill_holes(); g48f.ztol = 26.0;
    println!("hole fill: +{nf} cells, ztol 20 -> 26 for the fill variants");
    let grids: [(&str, Option<&Grid>); 4] = [("noclamp", None), ("grid48", Some(&g48)), ("grid48+fill", Some(&g48f)), ("+fill+players", Some(&g48f))];
    // other players' recorded positions per tick, and each round's first tick (held-out matches)
    let oth: Vec<HashMap<u32, Vec<(u8, [f64; 3])>>> = te.iter().map(|r| { let mut m: HashMap<u32, Vec<(u8, [f64; 3])>> = HashMap::new(); for x in r { m.entry(x.tick).or_default().push((x.pid, x.p)); } m }).collect();
    // freeze end per (match, round) = first tick any player's recorded speed exceeds 1 (no side file needed: rows already carry vx,vy)
    // freeze end = first tick any player's xy moves >0.5u vs its previous tick, skipping each player's first tick (round-start velocity is garbage)
    let fend: Vec<HashMap<u8, u32>> = te.iter().map(|r| { let mut m: HashMap<u8, u32> = HashMap::new(); for k in 2..r.len() { let (a, b) = (&r[k - 1], &r[k]);
        if a.pid == b.pid && a.rnd == b.rnd && b.tick == a.tick + 1 && r[k - 2].pid == a.pid && r[k - 2].rnd == a.rnd && (b.p[0] - a.p[0]).hypot(b.p[1] - a.p[1]) > 0.5 { let e = m.entry(b.rnd).or_insert(b.tick); *e = (*e).min(b.tick); } } m }).collect();
    let rstart: Vec<HashMap<u8, u32>> = te.iter().map(|r| { let mut m: HashMap<u8, u32> = HashMap::new(); for x in r { let e = m.entry(x.rnd).or_insert(x.tick); *e = (*e).min(x.tick); } m }).collect();
    { let mut fl: Vec<f64> = vec![]; for (mi, m) in fend.iter().enumerate() { for (rn, &f) in m { if let Some(&s0) = rstart[mi].get(rn) { fl.push((f - s0) as f64 / 64.0); } } }
      println!("freeze length s (fend - round first tick): n {} med {:.1} p5 {:.1} p95 {:.1}", fl.len(), pct(&mut fl, 0.5), pct(&mut fl, 0.05), pct(&mut fl, 0.95)); }

    // 1-tick teacher-forced (xy position error), by state
    let cats: [(&str, fn(&Row) -> bool); 5] = [("all", |_| true), ("ground", |r| r.f(0)), ("air", |r| !r.f(0)), ("ducking", |r| r.duck >= 0.5), ("hit_recent", |r| r.hit)];
    let mut e1: Vec<Vec<Vec<f64>>> = vec![vec![vec![]; 5]; cats.len()]; // [cat][baseline, 3 models]
    for r in &te { for i in 0..r.len().saturating_sub(1) {
        if !contiguous(r, i, 1) { continue; }
        let nx = &r[i + 1].p; let s = st(&r[i]); let inp = input(r, i, lag, &maxs);
        let err = |q: [f64; 3]| (q[0] - nx[0]).hypot(q[1] - nx[1]);
        let base = err([s.pos[0] + s.vel[0] * DT, s.pos[1] + s.vel[1] * DT, 0.0]);
        let ms_: Vec<f64> = grids.iter().map(|(_, g)| err(advance(&p, *g, &s, &inp).pos)).collect();
        for (c, (_, f)) in cats.iter().enumerate() { if f(&r[i]) { e1[c][0].push(base); for k in 0..4 { e1[c][k + 1].push(ms_[k]); } } }
    } }
    let mut out = String::new();
    out += &format!("{:<22}{:>9} | {:>15} | {}\n", "1-tick xy err (u)", "n", "constvel med/p90", grids.iter().map(|g| format!("{:>22}", format!("{} med/p90", g.0))).collect::<Vec<_>>().join(" "));
    for (c, (n, _)) in cats.iter().enumerate() {
        let cell = |v: &mut Vec<f64>| format!("{:>9.3}/{:<9.3}", pct(v, 0.5), pct(v, 0.9));
        out += &format!("{:<22}{:>9} | {:>16} | {}\n", n, e1[c][0].len(), cell(&mut e1[c][0]), (1..5).map(|k| format!("{:>22}", cell(&mut e1[c][k]))).collect::<Vec<_>>().join(" "));
    }

    // free-running rollouts. Invalid windows (EOF, stream end = death/round end, round change, tick gap) are dropped and counted.
    let ng = grids.len();
    let hz = [16usize, 64, 128, 320];
    let mut er: Vec<Vec<Vec<f64>>> = vec![vec![vec![]; ng + 1]; hz.len()];
    let (mut windows, mut d_eof, mut d_end, mut d_rnd, mut d_gap) = (0, 0, 0, 0, 0);
    let tags = ["jump", "hit(hp drop)", "stuck(any)", "dz>40", "weapon_switch"];
    let causes = ["freeze(<15s of round)", "player_near(<48u)", "weapon_deploy", "other(plant/defuse/geom)"];
    struct W { e: [f64; 4], tg: [bool; 5], sa: [bool; 4], sb: [bool; 4], cause: usize }
    let mut ws: Vec<W> = vec![];
    for (mi, r) in te.iter().enumerate() { for i in (0..r.len()).step_by(64) {
        windows += 1;
        let mut bad = 0;
        for k in 0..320 { if i + k + 1 >= r.len() { bad = 1; break; }
            let (a, b) = (&r[i + k], &r[i + k + 1]);
            if b.pid != a.pid { bad = 2; break; } if b.rnd != a.rnd { bad = 3; break; } if b.tick != a.tick + 1 { bad = 4; break; } }
        match bad { 1 => { d_eof += 1; continue } 2 => { d_end += 1; continue } 3 => { d_rnd += 1; continue } 4 => { d_gap += 1; continue } _ => {} }
        let mut s: Vec<St> = vec![st(&r[i]); ng];
        let mut sm = [r[i].p; 4];
        let mut w = W { e: [0.0; 4], tg: [false; 5], sa: [false; 4], sb: [false; 4], cause: usize::MAX };
        let (mut zmin, mut zmax) = (r[i].p[2], r[i].p[2]);
        for k in 0..320 {
            if k % 32 == 0 { for j in 0..ng { sm[j] = s[j].pos; } }
            let inp = input(r, i + k, lag, &maxs);
            let (a, b) = (&r[i + k], &r[i + k + 1]);
            for (j, (_, g)) in grids.iter().enumerate() {
                let frozen = j >= 2 && fend[mi].get(&a.rnd).map_or(false, |&f| b.tick < f); // freeze time: keys held, no movement
                s[j] = roll_step(&p, *g, &s[j], &inp, frozen, a.pid, if j == 3 { oth[mi].get(&b.tick) } else { None });
            }
            w.tg[0] |= a.f(6); w.tg[1] |= b.hp < a.hp; w.tg[4] |= b.wid != a.wid;
            zmin = zmin.min(b.p[2]); zmax = zmax.max(b.p[2]);
            if k % 32 == 31 {
                let q = &r[i + k - 31].p; let t = (b.p[0] - q[0]).hypot(b.p[1] - q[1]) / (32.0 * DT);
                for j in 1..ng {
                    let m = (s[j].pos[0] - sm[j][0]).hypot(s[j].pos[1] - sm[j][1]) / (32.0 * DT);
                    if t > 50.0 && m < 5.0 { w.sa[j] = true; }
                    if m > 50.0 && t < 5.0 { w.sb[j] = true;
                        if j == 3 && w.cause == usize::MAX {
                            w.cause = if b.tick - rstart[mi][&b.rnd] < 960 { 0 }
                                else if oth[mi].get(&b.tick).map_or(false, |os| os.iter().any(|&(pid, op)| pid != b.pid && (b.p[0] - op[0]).hypot(b.p[1] - op[1]) < 48.0 && (b.p[2] - op[2]).abs() < 72.0)) { 1 }
                                else if r[i + k - 31..=i + k + 1].windows(2).any(|x| x[0].wid != x[1].wid) { 2 } else { 3 }; } }
                }
            }
            if let Some(h) = hz.iter().position(|&h| h == k + 1) {
                let tp = &b.p; let e = |q: [f64; 2]| (q[0] - tp[0]).hypot(q[1] - tp[1]);
                er[h][0].push(e([r[i].p[0] + r[i].v[0] * DT * (k + 1) as f64, r[i].p[1] + r[i].v[1] * DT * (k + 1) as f64]));
                for j in 0..ng { let x = e([s[j].pos[0], s[j].pos[1]]); er[h][j + 1].push(x); if k == 319 { w.e[j] = x; } }
            }
        }
        w.tg[3] = zmax - zmin > 40.0; w.tg[2] = w.sa[3] || w.sb[3];
        ws.push(w);
    } }
    out += &format!("\nwindows {windows}: kept {} dropped {} (eof {d_eof}, row stream ends = death/round end {d_end}, rnd change {d_rnd}, tick gap {d_gap})\n", ws.len(), windows - ws.len());
    out += &format!("\n{:<22}{:>9} | {:>15} | {}\n", "rollout xy err (u)", "n", "constvel med/p90", grids.iter().map(|g| format!("{:>22}", format!("{} med/p90", g.0))).collect::<Vec<_>>().join(" "));
    for (h, &n) in hz.iter().enumerate() {
        let cell = |v: &mut Vec<f64>| format!("{:>9.1}/{:<9.1}", pct(v, 0.5), pct(v, 0.9));
        out += &format!("{:<22}{:>9} | {:>16} | {}\n", format!("{:.2}s", n as f64 / 64.0), er[h][0].len(), cell(&mut er[h][0]), (1..ng + 1).map(|k| format!("{:>22}", cell(&mut er[h][k]))).collect::<Vec<_>>().join(" "));
    }
    // stuck split per model: (a) model blocked, real moves; (b) real stopped, model moves. tail = windows above that model's own 5s p90
    out += "\nstuck split (5s windows; a=model blocked/real moves, b=real stopped/model moves)\nmodel            p90    a_n  a_tail%    b_n  b_tail%\n";
    for j in 1..ng {
        let mut e: Vec<f64> = ws.iter().map(|x| x.e[j]).collect(); let p90 = pct(&mut e, 0.9);
        let tail = ws.iter().filter(|x| x.e[j] > p90).count().max(1) as f64;
        let sh = |f: &dyn Fn(&W) -> bool| ws.iter().filter(|x| x.e[j] > p90 && f(x)).count() as f64 / tail * 100.0;
        out += &format!("{:<16}{:>6.1}{:>7}{:>8.1}%{:>7}{:>8.1}%\n", grids[j].0, p90, ws.iter().filter(|x| x.sa[j]).count(), sh(&|x| x.sa[j]), ws.iter().filter(|x| x.sb[j]).count(), sh(&|x| x.sb[j]));
    }
    // 5 s error by tag, final model (+fill+players)
    let mut all5: Vec<f64> = ws.iter().map(|x| x.e[3]).collect(); let p90 = pct(&mut all5, 0.9);
    let tail = ws.iter().filter(|x| x.e[3] > p90).count().max(1);
    out += &format!("\n5s err by tag, {} (p90 overall {p90:.1}, {tail} windows above)\n{:<28}{:>7} {:>14} {:>14} {:>10}\n", grids[3].0, "tag", "n", "with med/p90", "without med/p90", "tail share");
    let mut preds: Vec<(String, Vec<bool>)> = (0..5).map(|t| (tags[t].to_string(), ws.iter().map(|x| x.tg[t]).collect())).collect();
    preds.push(("stuck_a".into(), ws.iter().map(|x| x.sa[3]).collect()));
    preds.push(("stuck_b".into(), ws.iter().map(|x| x.sb[3]).collect()));
    for (c, n) in causes.iter().enumerate() { preds.push((format!("  b cause {n}"), ws.iter().map(|x| x.cause == c).collect())); }
    preds.push(("no tag".into(), ws.iter().map(|x| !x.tg.iter().any(|&b| b)).collect()));
    for (n, h) in &preds {
        let mut a: Vec<f64> = ws.iter().zip(h).filter(|x| *x.1).map(|x| x.0.e[3]).collect();
        let mut b: Vec<f64> = ws.iter().zip(h).filter(|x| !*x.1).map(|x| x.0.e[3]).collect();
        let sh = ws.iter().zip(h).filter(|x| *x.1 && x.0.e[3] > p90).count() as f64 / tail as f64;
        out += &format!("{:<28}{:>7} {:>6.1}/{:<7.1} {:>6.1}/{:<7.1} {:>9.1}%\n", n, a.len(), pct(&mut a, 0.5), pct(&mut a, 0.9), pct(&mut b, 0.5), pct(&mut b, 0.9), sh * 100.0);
    }
    println!("\n{out}");
}
