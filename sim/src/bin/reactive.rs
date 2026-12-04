// Reactive layer: per-player next-place choice (multinomial logistic) + dwell model, shrunk to global, rolled through Follower2. usage: reactive [data/mv_all]
use sim::movement::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};

const NP: usize = 25; const NF: usize = 20; const MINRUN: usize = 16; const HZ: f64 = 64.0;
const LAMS: [f64; 5] = [0.3, 1.0, 3.0, 10.0, 30.0]; const KS: [f64; 4] = [1.0, 3.0, 10.0, 30.0];
const TBN: [&str; 4] = ["first 10 s", "10-25 s", "25-50 s", "after 50 s"];
#[derive(Clone, Copy)]
struct Row { tick: u32, pid: u8, rnd: u8, team: u8, place: u8, hp: u8, flags: u16, wid: u16, duck: f64, p: [f64; 3], v: [f64; 3], yaw: f64 }
impl Row { fn f(&self, b: u16) -> bool { self.flags >> b & 1 == 1 } }
fn load(bin: &str, pl: &str) -> Vec<Row> {
    let b = std::fs::read(bin).unwrap(); let q = std::fs::read(pl).unwrap();
    assert_eq!(q.len(), b.len() / 52 * 2);
    let f = |c: &[u8], o: usize| f32::from_le_bytes(c[o..o + 4].try_into().unwrap()) as f64;
    b.chunks_exact(52).enumerate().map(|(i, c)| Row {
        tick: u32::from_le_bytes(c[0..4].try_into().unwrap()), pid: c[4], rnd: c[5], team: q[2 * i], place: q[2 * i + 1], hp: c[10],
        flags: u16::from_le_bytes([c[6], c[7]]), wid: u16::from_le_bytes([c[8], c[9]]), duck: c[11] as f64 / 255.0,
        p: [f(c, 12), f(c, 16), f(c, 20)], v: [f(c, 24), f(c, 28), f(c, 32)], yaw: f(c, 36) }).collect()
}
fn pct(v: &mut Vec<f64>, q: f64) -> f64 { if v.is_empty() { return f64::NAN; } v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * q) as usize] }
fn mode_wid(r: &[Row]) -> u16 { let mut c: HashMap<u16, usize> = HashMap::new(); for x in r { *c.entry(x.wid).or_default() += 1; } c.into_iter().max_by_key(|x| (x.1, x.0)).map(|x| x.0).unwrap_or(0) }
fn tb_of(t: f64) -> usize { if t < 640.0 { 0 } else if t < 1600.0 { 1 } else if t < 3200.0 { 2 } else { 3 } }

/// One decision: entering place p at index t of the player's segment; next place q after dw seconds.
#[derive(Clone)]
struct Dec { p: u8, q: u8, dw: f64, tb: usize, died: bool, rnd: u8, par: usize, t: usize, x: [f64; NF], m: [u8; NP], cen: [f64; 2] }
impl Dec { fn new() -> Dec { Dec { p: 0, q: 0, dw: 1.0, tb: 0, died: false, rnd: 0, par: 0, t: 0, x: [0.0; NF], m: [0; NP], cen: [0.0; 2] } } }
// x: 0 bias | 1-4 time bucket | 5 teammate died <=5s | 6-8 alive adv (behind/even/ahead) | 9-11 hp (>=80/>=40/low) | 12 pistol | 13 bank>=20k | 14-16 score diff | 17-19 prev round (none/won/lost)
struct MC { at: HashMap<(u8, u32), Vec<usize>>, lt: HashMap<(u8, u8), Vec<(u8, u32)>>, rend: HashMap<u8, u32> }
fn mkdec(rows: &[Row], mc: &MC, r: &Row, t: usize, k: Option<&[i64; 6]>) -> Dec {
    let mut d = Dec::new(); d.t = t; d.rnd = r.rnd;
    let (mut a, mut e) = (0, 0);
    if let Some(v) = mc.at.get(&(r.rnd, r.tick)) { for &i in v { let o = &rows[i]; if o.team == r.team { a += 1; if o.pid != r.pid { d.m[(o.place as usize).min(NP - 1)] += 1; } } else { e += 1; } } }
    let re = mc.rend[&r.rnd];
    // shortcut: "died" = last alive row within 5 s and >1 s before round end; bomb-planted is not in the data, so no bomb feature
    d.died = mc.lt.get(&(r.rnd, r.team)).map_or(false, |v| v.iter().any(|&(pid, l)| pid != r.pid && l < r.tick && r.tick - l <= 320 && l + 64 < re));
    d.tb = tb_of(t as f64);
    let x = &mut d.x; x[0] = 1.0; x[1 + d.tb] = 1.0; x[5] = d.died as u8 as f64;
    x[6 + if a > e { 2 } else if a == e { 1 } else { 0 }] = 1.0;
    x[9 + if r.hp >= 80 { 0 } else if r.hp >= 40 { 1 } else { 2 }] = 1.0;
    if let Some(k) = k {
        let (own, opp, bank) = if r.team == 2 { (k[0], k[1], k[2]) } else { (k[1], k[0], k[3]) };
        x[12] = k[4] as f64; x[13] = (bank >= 20000) as u8 as f64; x[14 + ((own - opp).signum() + 1) as usize] = 1.0;
        x[17 + if k[5] == 0 { 0 } else if k[5] as u8 + 1 == r.team { 1 } else { 2 }] = 1.0;
    }
    d
}

#[derive(Clone)]
struct Ch { w: Vec<f64>, c: f64 } // w[(p*NP+q)*NF+f]; c = weight on "teammates currently in q"
fn probs(m: &Ch, d: &Dec) -> [f64; NP] {
    let p = d.p as usize; let mut s = [0.0; NP]; let mut mx = f64::NEG_INFINITY;
    for q in 1..NP { if q == p { continue; } let b = (p * NP + q) * NF; let mut z = m.c * d.m[q] as f64;
        for f in 0..NF { if d.x[f] != 0.0 { z += m.w[b + f] * d.x[f]; } } s[q] = z; mx = mx.max(z); }
    let mut t = 0.0; for q in 1..NP { if q != p { s[q] = (s[q] - mx).exp(); t += s[q]; } }
    for v in s.iter_mut() { *v /= t; } s
}
/// Penalised ML: maximise sum log p(q) - lam/2 |w - w0|^2 by block-wise 1/L gradient steps.
fn fit(ds: &[&Dec], w0: &Ch, lam: f64, it: usize, learn_c: bool) -> Ch {
    let mut m = w0.clone(); let mut n = [0usize; NP]; for d in ds { n[d.p as usize] += 1; }
    for _ in 0..it {
        let mut g = vec![0.0; m.w.len()]; let mut gc = 0.0;
        for d in ds { let pr = probs(&m, d); let (p, q) = (d.p as usize, d.q as usize);
            for k in 1..NP { if k == p { continue; } let r = (k == q) as u8 as f64 - pr[k]; let b = (p * NP + k) * NF;
                for f in 0..NF { if d.x[f] != 0.0 { g[b + f] += r * d.x[f]; } } gc += r * d.m[k] as f64; } }
        for p in 1..NP { let lr = 1.0 / (5.0 * n[p] as f64 + lam); for i in p * NP * NF..(p + 1) * NP * NF { m.w[i] += lr * (g[i] - lam * (m.w[i] - w0.w[i])); } }
        if learn_c { m.c += gc / (4.0 * ds.len() as f64 + 1.0); }
    }
    m
}
fn am(pr: &[f64; NP]) -> usize { (1..NP).max_by(|&a, &b| pr[a].partial_cmp(&pr[b]).unwrap()).unwrap() }
#[derive(Clone)]
struct Unit { ch: Ch, mu: Vec<f64>, cen: Vec<[f64; 2]> } // mu = mean ln dwell(s) per (place, time bucket); cen = place centroid
fn fit_mu(prior: &[f64], ds: &[&Dec], k: f64) -> Vec<f64> {
    let (mut s, mut n) = (vec![0.0; NP * 4], vec![0.0; NP * 4]);
    for d in ds { let i = d.p as usize * 4 + d.tb; s[i] += d.dw.ln(); n[i] += 1.0; }
    (0..NP * 4).map(|i| if n[i] + k == 0.0 { prior[i] } else { (s[i] + k * prior[i]) / (n[i] + k) }).collect()
}
fn fit_cen(prior: &[[f64; 2]], ds: &[&Dec], k: f64) -> Vec<[f64; 2]> {
    let (mut s, mut n) = (vec![[0.0; 2]; NP], vec![0.0; NP]);
    for d in ds { let i = d.p as usize; s[i][0] += d.cen[0]; s[i][1] += d.cen[1]; n[i] += 1.0; }
    (0..NP).map(|i| if n[i] + k == 0.0 { prior[i] } else { [(s[i][0] + k * prior[i][0]) / (n[i] + k), (s[i][1] + k * prior[i][1]) / (n[i] + k)] }).collect()
}
fn fit_unit(g: &Unit, ds: &[&Dec], lam: f64, kd: f64) -> Unit { Unit { ch: fit(ds, &g.ch, lam, 150, false), mu: fit_mu(&g.mu, ds, kd), cen: fit_cen(&g.cen, ds, 10.0) } }

struct Sg { a: usize, b: usize, pid: u8, team: u8, par: usize, runs: Vec<(u8, usize, usize)>, decs: Vec<Dec> }
struct Bd { rows: Vec<Row>, mc: MC, sg: Vec<Sg> }
fn build(dir: &str, m: &str) -> Bd {
    let rows = load(&format!("{dir}/{m}.bin"), &format!("{dir}/{m}.pl"));
    let cx: HashMap<u8, [i64; 6]> = std::fs::read_to_string(format!("{dir}/{m}.ctx")).map(|t| t.lines().filter_map(|l| { let v: Vec<i64> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect(); if v.len() == 7 { Some((v[0] as u8, [v[1], v[2], v[3], v[4], v[5], v[6]])) } else { None } }).collect()).unwrap_or_default();
    let (mut at, mut rend): (HashMap<(u8, u32), Vec<usize>>, HashMap<u8, u32>) = (HashMap::new(), HashMap::new());
    let mut lastp: HashMap<(u8, u8), (u8, u32)> = HashMap::new();
    for (i, r) in rows.iter().enumerate() {
        at.entry((r.rnd, r.tick)).or_default().push(i);
        let e = rend.entry(r.rnd).or_insert(0); *e = (*e).max(r.tick);
        let l = lastp.entry((r.rnd, r.pid)).or_insert((r.team, 0)); l.1 = l.1.max(r.tick);
    }
    let mut lt: HashMap<(u8, u8), Vec<(u8, u32)>> = HashMap::new();
    for (&(rnd, pid), &(team, l)) in &lastp { lt.entry((rnd, team)).or_default().push((pid, l)); }
    let mc = MC { at, lt, rend };
    let rank: HashMap<u8, usize> = rows.iter().map(|r| r.rnd).collect::<BTreeSet<_>>().into_iter().enumerate().map(|(i, r)| (r, i)).collect();
    let mut fend: HashMap<u8, u32> = HashMap::new(); // freeze end = first tick any player's xy moves >0.5u (as segment.rs)
    for k in 2..rows.len() { let (a, b) = (&rows[k - 1], &rows[k]);
        if a.pid == b.pid && a.rnd == b.rnd && b.tick == a.tick + 1 && rows[k - 2].pid == a.pid && rows[k - 2].rnd == a.rnd && (b.p[0] - a.p[0]).hypot(b.p[1] - a.p[1]) > 0.5 { let e = fend.entry(b.rnd).or_insert(b.tick); *e = (*e).min(b.tick); } }
    let mut sg = vec![]; let mut i = 0;
    while i < rows.len() {
        let mut j = i; while j < rows.len() && rows[j].pid == rows[i].pid && rows[j].rnd == rows[i].rnd { j += 1; }
        if let Some(&f) = fend.get(&rows[i].rnd) { if let Some(a) = (i..j).find(|&k| rows[k].tick == f) {
            let mut b = a + 1; while b < j && rows[b].tick == rows[b - 1].tick + 1 { b += 1; }
            let team = rows[a].team;
            if b - a >= 64 && (team == 2 || team == 3) {
                if let Some(first) = (a..b).map(|k| rows[k].place).find(|&x| x != 0) {
                    let mut cur = first; let mut runs: Vec<(u8, usize, usize)> = vec![];
                    for (n, k) in (a..b).enumerate() { if rows[k].place != 0 { cur = rows[k].place; }
                        match runs.last_mut() { Some(r) if r.0 == cur => r.2 = n + 1, _ => runs.push((cur, n, n + 1)) } }
                    while runs.len() > 1 { // merge flicker: runs < MINRUN ticks join the previous run
                        let Some(s) = runs.iter().position(|r| r.2 - r.1 < MINRUN) else { break };
                        if s > 0 { runs[s - 1].2 = runs[s].2; runs.remove(s); } else { runs[1].1 = 0; runs.remove(0); }
                        let mut o: Vec<(u8, usize, usize)> = vec![];
                        for r in runs.drain(..) { match o.last_mut() { Some(l) if l.0 == r.0 => l.2 = r.2, _ => o.push(r) } }
                        runs = o;
                    }
                    let rnd = rows[a].rnd; let par = rank[&rnd] % 2; let k = cx.get(&rnd);
                    let decs = (0..runs.len().saturating_sub(1)).map(|n| {
                        let (p, s, e) = runs[n]; let mut d = mkdec(&rows, &mc, &rows[a + s], s, k);
                        d.p = p; d.q = runs[n + 1].0; d.dw = ((e - s) as f64 / HZ).max(0.25); d.par = par;
                        let c = (s..e).fold([0.0; 2], |c, t| [c[0] + rows[a + t].p[0], c[1] + rows[a + t].p[1]]); d.cen = [c[0] / (e - s) as f64, c[1] / (e - s) as f64]; d }).collect();
                    sg.push(Sg { a, b, pid: rows[a].pid, team, par, runs, decs });
                }
            }
        } }
        i = j;
    }
    Bd { rows, mc, sg }
}
fn pmap<R: Send>(n: usize, f: &(dyn Fn(usize) -> R + Sync)) -> Vec<R> {
    std::thread::scope(|s| { let hs: Vec<_> = (0..4).map(|t| s.spawn(move || (t..n).step_by(4).map(|i| f(i)).collect::<Vec<_>>())).collect(); hs.into_iter().flat_map(|h| h.join().unwrap()).collect() })
}
fn units(bd: &Bd) -> BTreeMap<(u8, u8), Vec<&Sg>> { let mut u: BTreeMap<(u8, u8), Vec<&Sg>> = BTreeMap::new(); for s in &bd.sg { u.entry((s.pid, s.team)).or_default().push(s); } u }

/// CV for lambda / dwell shrink: fit on a unit's par-0 rounds with rnd%3!=0, score rnd%3==0 (par-1 never touched).
fn cv(bd: &Bd, gl: &[Unit]) -> ([f64; 5], [f64; 4]) {
    let (mut ll, mut sq) = ([0.0; 5], [0.0; 4]);
    for (&(_, team), v) in &units(bd) {
        let g = &gl[team as usize - 2];
        let f: Vec<&Dec> = v.iter().filter(|s| s.par == 0).flat_map(|s| s.decs.iter()).filter(|d| d.rnd % 3 != 0).collect();
        let h: Vec<&Dec> = v.iter().filter(|s| s.par == 0).flat_map(|s| s.decs.iter()).filter(|d| d.rnd % 3 == 0).collect();
        if f.len() < 5 || h.is_empty() { continue; }
        for (i, &l) in LAMS.iter().enumerate() { let ch = fit(&f, &g.ch, l, 150, false); for d in &h { ll[i] -= probs(&ch, d)[d.q as usize].max(1e-9).ln(); } }
        for (i, &k) in KS.iter().enumerate() { let mu = fit_mu(&g.mu, &f, k); for d in &h { sq[i] += (d.dw.ln() - mu[d.p as usize * 4 + d.tb]).powi(2); } }
    }
    (ll, sq)
}

/// Decisions -> waypoint plan: hold the rest of the current dwell, then walk to each predicted place centroid (argmax choice, median dwell).
struct Seg { pid: u8, team: u8, pts: Vec<[f64; 2]> }
struct Lib { spot: HashMap<(u8, u8, u8), [f64; 2]>, gspot: HashMap<(u8, u8), [f64; 2]>, seg: HashMap<(u8, u8), Vec<Seg>> } // spot (pid,team,place); gspot (team,place); seg (from,to)
fn d2(a: &[f64; 2], b: &[f64; 2]) -> f64 { (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) }
fn nearest(c: &[[f64; 2]], x: &[f64; 2]) -> usize { (0..c.len()).min_by(|&a, &b| d2(&c[a], x).partial_cmp(&d2(&c[b], x)).unwrap()).unwrap() }
fn kmeans(p: &[[f64; 2]], k: usize) -> Vec<[f64; 2]> {
    let n = p.len() as f64; let m = p.iter().fold([0.0; 2], |a, x| [a[0] + x[0] / n, a[1] + x[1] / n]);
    let mut c = vec![*p.iter().min_by(|a, b| d2(a, &m).partial_cmp(&d2(b, &m)).unwrap()).unwrap()];
    while c.len() < k { let dm = |a: &[f64; 2]| c.iter().map(|q| d2(a, q)).fold(f64::MAX, f64::min); let f = *p.iter().max_by(|a, b| dm(a).partial_cmp(&dm(b)).unwrap()).unwrap(); c.push(f); }
    for _ in 0..12 { let mut s = vec![[0.0; 3]; k];
        for x in p { let j = nearest(&c, x); s[j][0] += x[0]; s[j][1] += x[1]; s[j][2] += 1.0; }
        for j in 0..k { if s[j][2] > 0.0 { c[j] = [s[j][0] / s[j][2], s[j][1] / s[j][2]]; } } }
    c }
// dwell spots (k-means k<=4 over speed<50 positions, player's most-used spot shrunk to global spot frequency) + path library (real train hop segments, 16-tick resample); par-0 rounds only
fn build_lib(bd: &Bd) -> Lib {
    let rows = &bd.rows; let sp = |i: usize| rows[i].v[0].hypot(rows[i].v[1]);
    let mut pts: HashMap<(u8, u8), Vec<(u8, [f64; 2])>> = HashMap::new(); let mut seg: HashMap<(u8, u8), Vec<Seg>> = HashMap::new();
    for s in bd.sg.iter().filter(|s| s.par == 0) { for (n, &(p, a, b)) in s.runs.iter().enumerate() {
        for t in a..b { if sp(s.a + t) < 50.0 { pts.entry((s.team, p)).or_default().push((s.pid, [rows[s.a + t].p[0], rows[s.a + t].p[1]])); } }
        if let Some(&(q, _, e2)) = s.runs.get(n + 1) {
            let mut s0 = b; while s0 > a && sp(s.a + s0 - 1) >= 50.0 { s0 -= 1; }
            let mut e0 = b; while e0 + 1 < e2.min(b + 640) && (e0 < b + 16 || sp(s.a + e0) >= 50.0) { e0 += 1; }
            let v: Vec<[f64; 2]> = (s0..=e0).step_by(16).map(|t| [rows[s.a + t].p[0], rows[s.a + t].p[1]]).collect();
            if v.len() >= 2 { seg.entry((p, q)).or_default().push(Seg { pid: s.pid, team: s.team, pts: v }); }
        } } }
    let (mut spot, mut gspot) = (HashMap::new(), HashMap::new());
    for (&(tm, p), v) in &pts { if v.len() < 20 { continue; }
        let xy: Vec<[f64; 2]> = v.iter().map(|x| x.1).collect(); let k = (xy.len() / 40).clamp(1, 4); let c = kmeans(&xy, k);
        let mut gn = vec![0.0; k]; for x in &xy { gn[nearest(&c, x)] += 1.0; }
        let tot: f64 = gn.iter().sum(); gspot.insert((tm, p), c[(0..k).max_by(|&a, &b| gn[a].partial_cmp(&gn[b]).unwrap()).unwrap()]);
        let mut by: HashMap<u8, Vec<(usize, [f64; 2])>> = HashMap::new(); for (pid, x) in v { by.entry(*pid).or_default().push((nearest(&c, x), *x)); }
        for (pid, w) in by { let mut n = vec![0.0; k]; for (j, _) in &w { n[*j] += 1.0; }
            let j = (0..k).max_by(|&a, &b| (n[a] + 10.0 * gn[a] / tot).partial_cmp(&(n[b] + 10.0 * gn[b] / tot)).unwrap()).unwrap();
            let m: Vec<&[f64; 2]> = w.iter().filter(|x| x.0 == j).map(|x| &x.1).collect();
            spot.insert((pid, tm, p), if m.len() >= 5 { let l = m.len() as f64; [m.iter().map(|x| x[0]).sum::<f64>() / l, m.iter().map(|x| x[1]).sum::<f64>() / l] } else { c[j] }); } }
    Lib { spot, gspot, seg }
}
fn pick<'a>(l: &'a Lib, p: u8, q: u8, pid: u8, tm: u8, pos: [f64; 2]) -> Option<&'a Vec<[f64; 2]>> {
    let all = l.seg.get(&(p, q))?;
    let best = |own: bool| all.iter().filter(|s| s.team == tm && (!own || s.pid == pid)).map(|s| (d2(&s.pts[0], &pos), &s.pts)).min_by(|a, b| a.0.partial_cmp(&b.0).unwrap()).filter(|x| x.0 < 360000.0);
    best(true).or_else(|| best(false)).map(|x| x.1) }
fn ncdf(z: f64) -> f64 { let x = z.abs() / 2f64.sqrt(); let t = 1.0 / (1.0 + 0.3275911 * x); // A&S 7.1.26
    let e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp(); 0.5 * (1.0 + e * z.signum()) }
// predicted remaining dwell (s): conditional median of lognormal(mu, sg) given el s already elapsed (observable at t)
fn rem_dwell(mu: f64, sg: f64, el: f64) -> f64 {
    let s = (1.0 - ncdf((el.max(1e-3).ln() - mu) / sg)).max(1e-9); let tg = 1.0 - 0.5 * s; let (mut lo, mut hi) = (-8.0, 8.0);
    for _ in 0..40 { let m = 0.5 * (lo + hi); if ncdf(m) < tg { lo = m } else { hi = m } }
    ((mu + sg * 0.5 * (lo + hi)).exp() - el).max(0.25) }
// rem = remaining dwell (ticks) of the current place (predicted for headline, real for oracle rows); sq = real following (place, dwell ticks) (oracle-all); nw = (lib, key pid, team) -> spots + path library
fn plan(u: &Unit, d0: &Dec, rem: f64, r0: &Row, mx: f64, h: usize, gr: &Grid, first: u8, sq: Option<&[(u8, f64)]>, nw: Option<(&Lib, u8, u8)>) -> Vec<Wp> {
    let mut cur = d0.clone(); let mut pos = [r0.p[0], r0.p[1]]; let t0 = d0.t as f64; let mut cp = d0.p;
    let mut t = rem.max(1.0);
    let mut v = vec![Wp { p: r0.p, arrive: 0, dwell: t as u32, mode: Mode::Run, yaw: r0.yaw }];
    for hop in 0..12 {
        if t >= h as f64 { break; }
        let (q, dwo) = if let Some(s) = sq { match s.get(hop) { Some(&(q, d)) => (q as usize, Some(d)), None => break } } else {
            cur.tb = tb_of(t0 + t); for f in 1..5 { cur.x[f] = 0.0; } cur.x[1 + cur.tb] = 1.0; // shortcut: teammates/hp/alive held at the window-start real state
            let mut pr = probs(&u.ch, &cur); for q in 1..NP { if u.cen[q] == [0.0; 2] { pr[q] = 0.0; } }
            if pr.iter().sum::<f64>() <= 0.0 { break; }
            (if hop == 0 && first != 0 && u.cen[first as usize] != [0.0; 2] { first as usize } else { am(&pr) }, None) };
        let c = nw.and_then(|(l, k, tm)| l.spot.get(&(k, tm, q as u8)).or_else(|| l.gspot.get(&(tm, q as u8))).copied()).unwrap_or(u.cen[q]);
        if c == [0.0; 2] { break; }
        let sp = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) / (0.8 * mx) * HZ;
        let mut pw: Vec<([f64; 2], f64)> = vec![];
        if let Some(sg) = nw.and_then(|(l, k, tm)| pick(l, cp, q as u8, k, tm, pos)) { let mut lp = pos;
            for (i, w) in sg.iter().enumerate() { pw.push((*w, if i == 0 { sp(lp, *w) } else { 16.0 })); lp = *w; } pw.push((c, sp(lp, c)));
        } else { // fallback: A* to the target (spot or centroid)
            let route = astar(gr, [pos[0], pos[1], r0.p[2]], [c[0], c[1], r0.p[2]]); let n = route.len(); let mut lp = pos;
            for (i, w) in route.into_iter().enumerate() { if i + 1 < n && i % 4 != 3 { continue; } pw.push((w, sp(lp, w))); lp = w; } }
        let mut a = t;
        for (w, dt) in pw { a += dt; v.push(Wp { p: [w[0], w[1], r0.p[2]], arrive: a.max(1.0) as u32, dwell: 0, mode: Mode::Run, yaw: r0.yaw }); }
        let dw = dwo.unwrap_or_else(|| (u.mu[q * 4 + tb_of(t0 + a)].exp() * HZ)).max(1.0);
        v.last_mut().unwrap().dwell = dw as u32;
        pos = c; t = a + dw; cur.p = q as u8; cp = q as u8;
    }
    v
}

struct MR { mi: usize, tf: [[f64; 4]; 3], cl: [Vec<[f64; 13]>; 2], cand: Vec<(f64, String)>, dwc: Vec<(f64, String)> }
fn eval(dir: &str, m: &str, mi: usize, gl: &[Unit], lam: f64, kd: f64, maxs: &HashMap<u16, f64>, gr: &Grid, p: &Params, names: &[String]) -> MR {
    let bd = build(dir, m); let rows = &bd.rows;
    let mut oth: HashMap<(u8, u32), Vec<(u8, [f64; 3])>> = HashMap::new();
    for x in rows.iter() { oth.entry((x.rnd, x.tick)).or_default().push((x.pid, x.p)); }
    let us = units(&bd); let keys: Vec<(u8, u8)> = us.keys().cloned().collect();
    let un: HashMap<(u8, u8), Unit> = keys.iter().map(|k| { let ds: Vec<&Dec> = us[k].iter().filter(|s| s.par == 0).flat_map(|s| s.decs.iter()).collect(); (*k, fit_unit(&gl[k.1 as usize - 2], &ds, lam, kd)) }).collect();
    let lib = build_lib(&bd);
    let mut r = MR { mi, tf: [[0.0; 4]; 3], cl: [vec![], vec![]], cand: vec![], dwc: vec![] };
    for (ui, k) in keys.iter().enumerate() {
        let mates: Vec<&(u8, u8)> = keys.iter().filter(|x| x.1 == k.1 && *x != k).collect();
        let g = &gl[k.1 as usize - 2];
        let conds: [&Unit; 3] = [&un[k], if mates.is_empty() { &un[k] } else { &un[mates[ui % mates.len()]] }, g];
        let sig = { let (mut a, mut n) = (0.0, 0.0); for s in us[k].iter().filter(|s| s.par == 0) { for d in &s.decs { a += (d.dw.ln() - un[k].mu[d.p as usize * 4 + d.tb]).powi(2); n += 1.0; } } if n > 0.0 { (a / n).sqrt().max(0.3) } else { 1.0 } };
        let ck: [(u8, u8); 3] = [(k.0, k.1), if mates.is_empty() { (k.0, k.1) } else { *mates[ui % mates.len()] }, (255, k.1)];
        for sg in us[k].iter().filter(|s| s.par == 1) {
            for d in &sg.decs { for (c, u) in conds.iter().enumerate() {
                let pr = probs(&u.ch, d); let t = &mut r.tf[c];
                t[0] += (am(&pr) == d.q as usize) as u8 as f64; t[1] -= pr[d.q as usize].max(1e-9).ln(); t[2] += (d.dw.ln() - u.mu[d.p as usize * 4 + d.tb]).abs(); t[3] += 1.0; } }
            let (len, mx) = (sg.b - sg.a, *maxs.get(&mode_wid(&rows[sg.a..sg.b])).unwrap_or(&250.0));
            for (hi, h) in [320usize, 640].into_iter().enumerate() {
                for w0 in (0..len).step_by(h) {
                    if w0 + h >= len { break; }
                    let ri = sg.runs.iter().position(|x| w0 < x.2).unwrap();
                    let r0 = &rows[sg.a + w0]; let mut d0 = mkdec(rows, &bd.mc, r0, w0, None); d0.p = sg.runs[ri].0;
                    // ctx features for the window-start decision come from the round's .ctx via the segment's first decision when available
                    if let Some(f) = sg.decs.first() { for i in 12..NF { d0.x[i] = f.x[i]; } }
                    let el = (sg.runs[ri].2 as f64 - w0 as f64).max(1.0); let real = rows[sg.a + w0 + h].p; // el = REAL remaining dwell (oracle rows only)
                    let es = (w0 as f64 - sg.runs[ri].1 as f64).max(0.0) / HZ; // elapsed dwell, observable at t
                    let sq: Vec<(u8, f64)> = sg.runs[ri + 1..].iter().map(|x| (x.0, (x.2 - x.1) as f64)).collect();
                    let run = |wp: Vec<Wp>| { let mut fo = Follower2::new(wp); let mut s = start_state(r0.p, r0.v, r0.f(0));
                        for t in 0..h { let inp = fo.input(t as u32, &s, p, mx, Some(gr)); s = roll_step(p, Some(gr), &s, &inp, false, sg.pid, oth.get(&(r0.rnd, rows[sg.a + w0 + t + 1].tick))); }
                        s.pos };
                    // hedge: shrink the forecast displacement toward the observed position by a (a priori 0.5 ~ top-1 place accuracy); a=1 is the raw plan
                    let er = |q: [f64; 3], a: f64| (r0.p[0] + a * (q[0] - r0.p[0]) - real[0]).hypot(r0.p[1] + a * (q[1] - r0.p[1]) - real[1]);
                    let mut e = [0.0; 13];
                    for (c, u) in conds.iter().enumerate() {
                        let rp = rem_dwell(u.mu[d0.p as usize * 4 + tb_of(sg.runs[ri].1 as f64)], sig, es) * HZ; // predicted remaining dwell
                        let nw = Some((&lib, ck[c].0, ck[c].1));
                        let q0 = run(plan(u, &d0, rp, r0, mx, h, gr, 0, None, nw)); e[c] = er(q0, 0.5); if c == 0 { e[10] = er(q0, 1.0); e[11] = er(q0, 0.25); e[12] = er(q0, 0.75); }
                        e[4 + c] = er(run(plan(u, &d0, el, r0, mx, h, gr, sg.runs.get(ri + 1).map_or(0, |x| x.0), None, nw)), 1.0); // oracle-first-hop
                    }
                    e[3] = (r0.p[0] - real[0]).hypot(r0.p[1] - real[1]);
                    e[7] = er(run(plan(conds[0], &d0, el, r0, mx, h, gr, 0, None, None)), 1.0); // oracle-dwell, old abstraction
                    e[8] = er(run(plan(conds[0], &d0, el, r0, mx, h, gr, 0, Some(&sq), None)), 1.0);
                    e[9] = er(run(plan(conds[0], &d0, el, r0, mx, h, gr, 0, Some(&sq), Some((&lib, ck[0].0, ck[0].1)))), 1.0);
                    r.cl[hi].push(e);
                }
            }
        }
        // distinctive params: own (shrunk) vs global, on this unit's par-0 decisions
        let ds: Vec<&Dec> = us[k].iter().filter(|s| s.par == 0).flat_map(|s| s.decs.iter()).collect();
        let mut grp: HashMap<(u8, bool), Vec<&Dec>> = HashMap::new(); let mut dg: HashMap<(u8, usize), usize> = HashMap::new();
        for d in &ds { grp.entry((d.p, d.died)).or_default().push(d); *dg.entry((d.p, d.tb)).or_default() += 1; }
        let side = if k.1 == 2 { "T" } else { "CT" };
        for (&(p0, died), v) in &grp { if v.len() < 10 { continue; }
            let (mut a, mut b) = ([0.0; NP], [0.0; NP]);
            for d in v { let (po, pg) = (probs(&conds[0].ch, d), probs(&g.ch, d)); for q in 0..NP { a[q] += po[q]; b[q] += pg[q]; } }
            let n = v.len() as f64; let q = (1..NP).max_by(|&x, &y| (a[x] - b[x]).abs().partial_cmp(&(a[y] - b[y]).abs()).unwrap()).unwrap();
            r.cand.push(((a[q] - b[q]).abs() / n, format!("match {m} pid {} ({side}), n={}: from {}{}, goes to {} with prob {:.2} (own) vs {:.2} (global)", k.0, v.len(), names[p0 as usize],
                if died { " right after a teammate died (last 5 s)" } else { " with no recent teammate death" }, names[q], a[q] / n, b[q] / n))); }
        for (&(p0, tb), &n) in &dg { if n < 10 { continue; }
            let (o, gg) = (conds[0].mu[p0 as usize * 4 + tb].exp(), g.mu[p0 as usize * 4 + tb].exp());
            r.dwc.push(((o - gg).abs(), format!("match {m} pid {} ({side}), n={n}: holds {} in the {} for {:.1} s (own) vs {:.1} s (global)", k.0, names[p0 as usize], TBN[tb], o, gg))); }
    }
    for v in [&mut r.cand, &mut r.dwc] { v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()); v.truncate(5); }
    r
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or("data/mv_all".into());
    let mut ms: Vec<String> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.unwrap().file_name().to_str()?.strip_suffix(".bin").map(String::from)).collect(); ms.sort();
    let names: Vec<String> = std::iter::once("none".to_string()).chain(std::fs::read_to_string(format!("{dir}/places.txt")).unwrap().lines().map(String::from)).collect();
    assert_eq!(names.len(), NP);
    let (tests, trains): (Vec<usize>, Vec<usize>) = ((0..ms.len()).filter(|i| i % 4 == 3).collect(), (0..ms.len()).filter(|i| i % 4 != 3).collect());
    let tr = pmap(trains.len(), &|i| { let bd = build(&dir, &ms[trains[i]]);
        let mut h: HashMap<u16, Vec<u32>> = HashMap::new();
        for r in bd.rows.iter().filter(|r| r.f(0) && !r.f(8) && !r.f(1) && r.duck < 0.05) { h.entry(r.wid).or_insert_with(|| vec![0; 1024])[(r.v[0].hypot(r.v[1]) as usize).min(1023)] += 1; }
        let d: Vec<Dec> = bd.sg.iter().filter(|s| s.par == 0).flat_map(|s| s.decs.iter().map(move |d| { let mut d = d.clone(); d.t = s.team as usize; d })).collect(); (d, h) });
    let mut hist: HashMap<u16, Vec<u32>> = HashMap::new(); let mut dt: [Vec<Dec>; 2] = [vec![], vec![]];
    for (d, h) in tr { for x in d { let t = x.t - 2; dt[t].push(x); } for (w, v) in h { let e = hist.entry(w).or_insert_with(|| vec![0; 1024]); for i in 0..1024 { e[i] += v[i]; } } }
    let maxs: HashMap<u16, f64> = hist.iter().filter_map(|(w, h)| { let n: u32 = h.iter().sum(); if n < 500 { return None; } let mut c = 0; for (b, &x) in h.iter().enumerate() { c += x; if c as f64 >= 0.99 * n as f64 { return Some((*w, b as f64)); } } None }).collect();
    let prior = Unit { ch: Ch { w: vec![0.0; NP * NP * NF], c: 0.0 }, mu: vec![4f64.ln(); NP * 4], cen: vec![[0.0; 2]; NP] };
    let gl: Vec<Unit> = dt.iter().map(|v| { let ds: Vec<&Dec> = v.iter().collect(); Unit { ch: fit(&ds, &prior.ch, 1.0, 300, true), mu: fit_mu(&prior.mu, &ds, 3.0), cen: fit_cen(&prior.cen, &ds, 0.0) } }).collect();
    let mut gfl = Grid::default(); for &i in &trains { for l in std::fs::read_to_string(format!("{dir}/{}.grid", ms[i])).unwrap().lines() { let x: Vec<&str> = l.split(',').collect(); gfl.add(x[0].parse().unwrap(), x[1].parse().unwrap(), x[2].parse().unwrap(), x[4].parse().unwrap(), x[5].parse().unwrap()); } }
    gfl.fill_holes(); gfl.ztol = 26.0; gfl.block = false;
    let p = Params::from_vec(&[2.2736, 29.2435, 1.9381, 58.6085, 0.5199, 0.3398, 0.5, 264.0352, 767.9955, 30.0]);
    let cvs = pmap(tests.len(), &|i| cv(&build(&dir, &ms[tests[i]]), &gl));
    let (mut ll, mut sq) = ([0.0; 5], [0.0; 4]); for (a, b) in &cvs { for i in 0..5 { ll[i] += a[i]; } for i in 0..4 { sq[i] += b[i]; } }
    let bl = (0..5).min_by(|&a, &b| ll[a].partial_cmp(&ll[b]).unwrap()).unwrap(); let bk = (0..4).min_by(|&a, &b| sq[a].partial_cmp(&sq[b]).unwrap()).unwrap();
    let (lam, kd) = (LAMS[bl], KS[bk]);
    let res = pmap(tests.len(), &|i| eval(&dir, &ms[tests[i]], tests[i], &gl, lam, kd, &maxs, &gfl, &p, &names));
    let live: Vec<&MR> = res.iter().filter(|r| r.tf[0][3] > 0.0).collect();
    let mut rng = 0x1234567u64; let mut nx = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    let reps: Vec<Vec<usize>> = (0..1000).map(|_| (0..live.len()).map(|_| (nx() % live.len() as u64) as usize).collect()).collect();
    let ci = |f: &dyn Fn(&[usize]) -> f64| { let mut v: Vec<f64> = reps.iter().map(|r| f(r)).filter(|x| x.is_finite()).collect(); (pct(&mut v, 0.025), pct(&mut v, 0.975)) };
    let all: Vec<usize> = (0..live.len()).collect();
    let mut o = format!("reactive: train matches {} test matches {} (with data {}); dt choice lambda {} (CV over {:?}), dwell shrink k {} (CV over {:?}); train decisions T {} CT {}\n", trains.len(), tests.len(), live.len(), lam, LAMS, kd, KS, dt[0].len(), dt[1].len());
    o += "features: place-conditional multinomial logistic on time bucket, teammate died <=5s, alive advantage, own hp, ctx (pistol, bank, score diff, prev round) + teammates-in-candidate-place; bomb-planted not in data (no feature). Decision = stable place change (>=16 ticks); dwell = ln-seconds mean per (place, time bucket).\n";
    o += "\n== teacher-forced next decision, test = par-1 rounds, params fit on par-0 of the same match (own/mate) or train par-0 (global) ==\n[95% CI over matches, 1000 bootstrap]\n";
    for (m, nm, sc) in [(0, "next-place accuracy", 1.0), (1, "next-place log-loss (nats)", 1.0), (2, "dwell |ln s error|", 1.0)] {
        o += &format!("{nm}:"); let k = if m == 0 { 0 } else { m };
        for (c, cn) in ["own", "mate", "global"].iter().enumerate() {
            let st = |ix: &[usize]| ix.iter().map(|&i| live[i].tf[c][k]).sum::<f64>() / ix.iter().map(|&i| live[i].tf[c][3]).sum::<f64>() * sc;
            let (lo, hi) = ci(&st); o += &format!("  {cn} {:.3} [{lo:.3},{hi:.3}]", st(&all)); }
        o += "\n";
    }
    o += &format!("decisions tested {}\n", live.iter().map(|r| r.tf[0][3]).sum::<f64>());
    o += "\n== closed loop: HEADLINE rows own/mate/global/stay-still: re-sync to the real position, remaining dwell PREDICTED from elapsed dwell (lognormal hazard), next place PREDICTED, dwell spots + path library; rows named oracle-* use real future info (remaining dwell, next place or place sequence); later decisions rolled -> A* routes between centroids -> Follower2 (walls-off grid); median xy error at the horizon (u) ==\n";
    o += "refs (plan_engine_result.txt RUN 8): 5 s replay parity 28.4u; plan follower window re-seed 5 s median 19.5u (p90 120.8)\n";
    for (hi, hn) in ["5 s (320 ticks)", "10 s (640 ticks)"].iter().enumerate() {
        o += &format!("H={hn}: windows {}\n", live.iter().map(|r| r.cl[hi].len()).sum::<usize>());
        let st = |c: usize, ix: &[usize]| { let mut v: Vec<f64> = ix.iter().flat_map(|&i| live[i].cl[hi].iter().map(move |e| e[c])).collect(); pct(&mut v, 0.5) };
        for (c, cn) in ["own", "mate", "global", "stay-still", "oracle-first-hop own", "oracle-first-hop mate", "oracle-first-hop global", "oracle-dwell own (old abstraction)", "oracle-all-old", "oracle-all-new", "own unhedged (a=1)", "own hedge a=0.25", "own hedge a=0.75"].iter().enumerate() { let (lo, hi2) = ci(&|ix| st(c, ix)); o += &format!("\n  {cn} {:.1} [{lo:.1},{hi2:.1}]", st(c, &all)); }
        for (c, cn) in [(1, "own-mate"), (2, "own-global"), (3, "own-stay")] { let (lo, hi2) = ci(&|ix| st(0, ix) - st(c, ix)); o += &format!("\n  | {cn} {:.1} [{lo:.1},{hi2:.1}]", st(0, &all) - st(c, &all)); }
        o += "\n";
    }
    let (mut cand, mut dwc): (Vec<(f64, String)>, Vec<(f64, String)>) = (vec![], vec![]);
    for r in &res { cand.extend(r.cand.iter().cloned()); dwc.extend(r.dwc.iter().cloned()); }
    cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()); dwc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    o += "\n== top 3 player-distinctive choice params (own - global gap in mean prob, shrunk own fit, in-sample par-0) ==\n";
    for (g, s) in cand.iter().take(3) { o += &format!("gap {g:.2}: {s}\n"); }
    o += "== top 3 player-distinctive dwell params ==\n";
    for (g, s) in dwc.iter().take(3) { o += &format!("gap {g:.1} s: {s}\n"); }
    print!("{o}");
    std::fs::write(format!("{dir}/../../reactive_result.txt"), &o).ok();
}

#[cfg(test)]
mod tests {
    use super::*;
    fn dec(q: u8, died: bool) -> Dec { let mut d = Dec::new(); d.p = 1; d.q = q; d.x[0] = 1.0; d.x[5] = died as u8 as f64; d }
    #[test]
    fn choice_learns_rule_and_shrinks() {
        let z = Ch { w: vec![0.0; NP * NP * NF], c: 0.0 };
        let ds: Vec<Dec> = (0..40).map(|i| if i % 2 == 0 { dec(3, true) } else { dec(2, false) }).collect();
        let r: Vec<&Dec> = ds.iter().collect();
        let m = fit(&r, &z, 0.1, 500, false);
        let (a, b) = (probs(&m, &dec(0, true)), probs(&m, &dec(0, false)));
        assert!(a[3] > 0.8 && b[2] > 0.8 && a[1] == 0.0, "{} {} {}", a[3], b[2], a[1]); // after a teammate death -> 3, else 2; never stays
        let s = probs(&fit(&r, &z, 1e6, 500, false), &dec(0, true));
        assert!((s[3] - 1.0 / 23.0).abs() < 0.01, "{}", s[3]); // huge lambda keeps the prior (uniform over 23 other places)
    }
}
