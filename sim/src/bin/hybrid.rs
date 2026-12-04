// Per-player motion matching: kNN over 1 s futures of fine-grain state samples, own library + global library, per-player diagonal metric.
// usage: motionmatch [data/mv_all]   (par-0 rounds train, par-1 rounds test; matches i%4==3 are test, as reactive.rs). Zero crates.
use std::collections::{BTreeSet, HashMap};

const NF: usize = 11; const CELL: f32 = 0.1; const NK: usize = 4; const NO: usize = 4;
const KS: [usize; NK] = [4, 8, 16, 32]; const OWS: [f32; NO] = [1.0, 0.5, 0.25, 0.1]; const HS: [usize; 4] = [1, 2, 5, 10];
const FNAME: [&str; NF] = ["map position x", "map position y", "velocity x", "velocity y", "time since freeze end", "yaw (sin)", "yaw (cos)",
    "own-team alive count", "enemy alive count", "own hp", "teammate-died-in-last-5s flag"];
const MN: [&str; 6] = ["motionmatch (no goal)", "hybrid-own", "hybrid-mate", "hybrid-global", "stay-still", "oracle-goal (UPPER BOUND)"];

#[derive(Clone, Copy)]
struct Row { tick: u32, pid: u8, rnd: u8, team: u8, pl: u8, hp: u8, p: [f64; 2], yaw: f64 }
fn load(bin: &str, pl: &str) -> Vec<Row> {
    let b = std::fs::read(bin).unwrap(); let q = std::fs::read(pl).unwrap();
    assert_eq!(q.len(), b.len() / 52 * 2);
    let f = |c: &[u8], o: usize| f32::from_le_bytes(c[o..o + 4].try_into().unwrap()) as f64;
    b.chunks_exact(52).enumerate().map(|(i, c)| Row { tick: u32::from_le_bytes(c[0..4].try_into().unwrap()), pid: c[4], rnd: c[5], team: q[2 * i], pl: q[2 * i + 1],
        hp: c[10], p: [f(c, 12), f(c, 16)], yaw: f(c, 36) }).collect()
}
fn pct(v: &mut Vec<f64>, q: f64) -> f64 { if v.is_empty() { return f64::NAN; } v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * q) as usize] }
fn pmap<R: Send>(n: usize, f: &(dyn Fn(usize) -> R + Sync)) -> Vec<R> {
    const T: usize = 8;
    let mut o: Vec<(usize, R)> = std::thread::scope(|s| { let hs: Vec<_> = (0..T).map(|t| s.spawn(move || (t..n).step_by(T).map(|i| (i, f(i))).collect::<Vec<_>>())).collect(); hs.into_iter().flat_map(|h| h.join().unwrap()).collect() });
    o.sort_by_key(|x| x.0); o.into_iter().map(|x| x.1).collect()
}
fn rnd(s: &mut u64) -> u64 { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; *s }

/// One player-round from freeze end, one entry per tick.
struct Sg { pid: u8, team: u8, par: usize, rnd: u8, pl: Vec<u8>, x: Vec<f32>, y: Vec<f32>, yaw: Vec<f32>, hp: Vec<u8>, ao: Vec<u8>, ae: Vec<u8>, td: Vec<u8> }
fn build_segs(dir: &str, m: &str) -> Vec<Sg> {
    let rows = load(&format!("{dir}/{m}.bin"), &format!("{dir}/{m}.pl"));
    let mut rng: HashMap<u8, (u32, u32)> = HashMap::new(); let mut last: HashMap<(u8, u8), (u8, u32)> = HashMap::new();
    for r in &rows { let e = rng.entry(r.rnd).or_insert((r.tick, r.tick)); e.0 = e.0.min(r.tick); e.1 = e.1.max(r.tick);
        let l = last.entry((r.rnd, r.pid)).or_insert((r.team, 0)); l.1 = l.1.max(r.tick); }
    let mut cnt: HashMap<u8, Vec<[u8; 2]>> = rng.iter().map(|(&k, &(a, b))| (k, vec![[0u8; 2]; (b - a + 1) as usize])).collect();
    for r in &rows { if r.team == 2 || r.team == 3 { cnt.get_mut(&r.rnd).unwrap()[(r.tick - rng[&r.rnd].0) as usize][(r.team - 2) as usize] += 1; } }
    let mut deaths: HashMap<(u8, u8), Vec<(u8, u32)>> = HashMap::new();
    for (&(rn, pid), &(team, l)) in &last { if l + 2 < rng[&rn].1 { deaths.entry((rn, team)).or_default().push((pid, l)); } }
    let rank: HashMap<u8, usize> = rows.iter().map(|r| r.rnd).collect::<BTreeSet<_>>().into_iter().enumerate().map(|(i, r)| (r, i)).collect();
    let mut fend: HashMap<u8, u32> = HashMap::new(); // freeze end = first tick any player's xy moves >0.5u (as reactive.rs)
    for k in 2..rows.len() { let (a, b) = (&rows[k - 1], &rows[k]);
        if a.pid == b.pid && a.rnd == b.rnd && b.tick == a.tick + 1 && rows[k - 2].pid == a.pid && rows[k - 2].rnd == a.rnd && (b.p[0] - a.p[0]).hypot(b.p[1] - a.p[1]) > 0.5 { let e = fend.entry(b.rnd).or_insert(b.tick); *e = (*e).min(b.tick); } }
    let mut out = vec![]; let mut i = 0;
    while i < rows.len() {
        let mut j = i; while j < rows.len() && rows[j].pid == rows[i].pid && rows[j].rnd == rows[i].rnd { j += 1; }
        if let Some(&f) = fend.get(&rows[i].rnd) { if let Some(a) = (i..j).find(|&k| rows[k].tick == f) {
            let mut b = a + 1; while b < j && rows[b].tick == rows[b - 1].tick + 1 { b += 1; }
            let (team, rn, pid) = (rows[a].team, rows[a].rnd, rows[a].pid);
            if b - a >= 64 && (team == 2 || team == 3) {
                let mut s = Sg { pid, team, par: rank[&rn] % 2, rnd: rn, pl: vec![], x: vec![], y: vec![], yaw: vec![], hp: vec![], ao: vec![], ae: vec![], td: vec![] };
                for r in &rows[a..b] { let c = cnt[&rn][(r.tick - rng[&rn].0) as usize]; let o = (team - 2) as usize;
                    s.pl.push(r.pl); s.x.push(r.p[0] as f32); s.y.push(r.p[1] as f32); s.yaw.push(r.yaw.to_radians() as f32); s.hp.push(r.hp); s.ao.push(c[o]); s.ae.push(c[1 - o]);
                    s.td.push(deaths.get(&(rn, team)).map_or(false, |v| v.iter().any(|&(p, l)| p != pid && l <= r.tick && r.tick < l + 320)) as u8); }
                out.push(s);
            } } }
        i = j;
    }
    out
}
fn feat(s: &Sg, t: usize) -> [f32; NF] {
    [s.x[t], s.y[t], (s.x[t] - s.x[t - 32]) * 2.0, (s.y[t] - s.y[t - 32]) * 2.0, t as f32 / 64.0, s.yaw[t].sin(), s.yaw[t].cos(), s.ao[t] as f32, s.ae[t] as f32, s.hp[t] as f32, s.td[t] as f32]
}
/// library samples of one segment: every 8 ticks, feature + next 64 ticks of displacement
fn samples(s: &Sg, mut f: impl FnMut([f32; NF], [f32; 2], u8)) { let mut t = 32; while t + 64 < s.x.len() { f(feat(s, t), [s.x[t + 64] - s.x[t], s.y[t + 64] - s.y[t]], goal_at(s, t)); t += 8; } }

struct Stats { mu: [f32; NF], sd: [f32; NF] }
impl Stats { fn norm(&self, f: &[f32; NF]) -> [f32; NF] { let mut o = *f; for j in 0..NF { o[j] = (f[j] - self.mu[j]) / self.sd[j]; } o } }

/// z-scored samples + uniform xy grid hash (cell CELL in z units)
struct Lib { gl: Vec<u8>, f: Vec<[f32; NF]>, u: Vec<[f32; 2]>, m: Vec<u16>, r: Vec<u8>, cells: HashMap<(i32, i32), Vec<u32>>, b: [i32; 4] }
fn cell(q: &[f32; NF]) -> (i32, i32) { ((q[0] / CELL).floor() as i32, (q[1] / CELL).floor() as i32) }
impl Lib {
    fn new(f: Vec<[f32; NF]>, u: Vec<[f32; 2]>, m: Vec<u16>, r: Vec<u8>, gl: Vec<u8>) -> Lib {
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new(); let mut b = [i32::MAX, i32::MIN, i32::MAX, i32::MIN];
        for (i, x) in f.iter().enumerate() { let c = cell(x); cells.entry(c).or_default().push(i as u32); b = [b[0].min(c.0), b[1].max(c.0), b[2].min(c.1), b[3].max(c.1)]; }
        Lib { gl, f, u, m, r, cells, b }
    }
    /// k nearest by diag-metric sq distance * sc; ex(i) excludes sample i. Exact: rings of cells stop once the xy-only lower bound passes the kth.
    fn knn(&self, q: &[f32; NF], w: &[f32; NF], k: usize, sc: f32, goal: Option<u8>, ex: &dyn Fn(usize) -> bool) -> Vec<(f32, u32)> {
        let mut res: Vec<(f32, u32)> = Vec::with_capacity(k + 1); if self.f.is_empty() { return res; }
        let (cx, cy) = cell(q); let wm = w[0].min(w[1]).max(1e-6);
        let maxr = (cx - self.b[0]).abs().max((cx - self.b[1]).abs()).max((cy - self.b[2]).abs()).max((cy - self.b[3]).abs());
        for r in 0..=maxr {
            if r >= 1 && res.len() == k && sc * wm * (((r - 1) as f32) * CELL).powi(2) >= res[k - 1].0 { break; }
            let mut visit = |ci: (i32, i32)| { if let Some(v) = self.cells.get(&ci) { for &i in v { let i = i as usize; if ex(i) { continue; }
                let f = &self.f[i]; let mut d = 0.0f32; for j in 0..NF { let e = f[j] - q[j]; d += w[j] * e * e; } d *= sc; if goal.map_or(false, |g| g != self.gl[i]) { d += sc * pen(); }
                if res.len() < k || d < res[res.len() - 1].0 { let p = res.partition_point(|x| x.0 <= d); res.insert(p, (d, i as u32)); if res.len() > k { res.pop(); } } } } };
            if r == 0 { visit((cx, cy)); } else { for dx in -r..=r { visit((cx + dx, cy - r)); visit((cx + dx, cy + r)); } for dy in (-r + 1)..r { visit((cx - r, cy + dy)); visit((cx + r, cy + dy)); } }
        }
        res
    }
}
/// mean 1 s displacement of the k nearest over global lib g (scale 1) and optional own lib o (distance scaled by ow < 1 = favoured)
fn predict(g: &Lib, o: Option<&Lib>, q: &[f32; NF], w: &[f32; NF], k: usize, ow: f32, goal: Option<u8>, eg: &dyn Fn(usize) -> bool, eo: &dyn Fn(usize) -> bool) -> [f32; 2] {
    let mut c: Vec<(f32, [f32; 2])> = g.knn(q, w, k, 1.0, goal, eg).iter().map(|&(d, i)| (d, g.u[i as usize])).collect();
    if let Some(o) = o { c.extend(o.knn(q, w, k, ow, goal, eo).iter().map(|&(d, i)| (d, o.u[i as usize]))); }
    c.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap()); c.truncate(k); if c.is_empty() { return [0.0; 2]; }
    let n = c.len() as f32; [c.iter().map(|x| x.1[0]).sum::<f32>() / n, c.iter().map(|x| x.1[1]).sum::<f32>() / n]
}
fn miss(p: [f32; 2], t: [f32; 2]) -> f64 { ((p[0] - t[0]).hypot(p[1] - t[1]) as f64).min(600.0) }
fn gerr(g: &Lib, qs: &[usize], w: &[f32; NF], k: usize) -> f64 {
    let c = qs.len().div_ceil(8);
    pmap(8, &|t| qs[(t * c).min(qs.len())..((t + 1) * c).min(qs.len())].iter().map(|&qi| miss(predict(g, None, &g.f[qi], w, k, 1.0, None, &|i| g.m[i] == g.m[qi], &|_| false), g.u[qi])).sum::<f64>()).iter().sum::<f64>() / qs.len() as f64
}
fn oerr(g: &Lib, o: &Lib, qs: &[usize], w: &[f32; NF], k: usize, ow: f32) -> f64 { // leave-own-round-out
    qs.iter().map(|&qi| miss(predict(g, Some(o), &o.f[qi], w, k, ow, None, &|_| false, &|i| o.r[i] == o.r[qi]), o.u[qi])).sum::<f64>() / qs.len() as f64
}
/// coordinate descent on log-scale weights: try x0.4 / x2.5 per feature, keep if error drops
fn cd(start: [f32; NF], sweeps: usize, f: &dyn Fn(&[f32; NF]) -> f64) -> [f32; NF] {
    let mut w = start; let mut best = f(&w);
    for _ in 0..sweeps { for j in 0..NF { for fac in [0.4f32, 2.5] {
        let mut t = w; t[j] = (t[j] * fac).clamp(if j < 2 { 0.05 } else { 0.01 }, 20.0); if t[j] == w[j] { continue; }
        let e = f(&t); if e < best - 1e-9 { best = e; w = t; break; } } } }
    w
}
fn rollout(g: &Lib, o: Option<&Lib>, st: &Stats, s0: [f32; NF], w: &[f32; NF], k: usize, ow: f32, goal: Option<u8>, steps: usize) -> Vec<[f32; 2]> {
    let (mut cur, mut cum, mut out) = (s0, [0.0f32; 2], vec![]);
    for _ in 0..steps { let d = predict(g, o, &st.norm(&cur), w, k, ow, goal, &|_| false, &|_| false); cum = [cum[0] + d[0], cum[1] + d[1]];
        cur[0] += d[0]; cur[1] += d[1]; cur[2] = d[0]; cur[3] = d[1]; cur[4] += 1.0; out.push(cum); }
    out
}
struct P { dm: Dm, ti: usize, pid: u8, team: u8, own: Lib, cve: [f64; NK * NO], w: [f32; NF], ow: f32 }

fn main() {
    let dir = std::env::args().nth(1).unwrap_or("data/mv_all".into());
    let mut ms: Vec<String> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.unwrap().file_name().to_str()?.strip_suffix(".bin").map(String::from)).collect(); ms.sort();
    let (tests, trains): (Vec<usize>, Vec<usize>) = ((0..ms.len()).filter(|i| i % 4 == 3).collect(), (0..ms.len()).filter(|i| i % 4 != 3).collect());
    let tr = pmap(trains.len(), &|i| { let mut v: Vec<([f32; NF], [f32; 2], u16, u8, u8)> = vec![];
        for s in build_segs(&dir, &ms[trains[i]]).iter().filter(|s| s.par == 0) { samples(s, |f, u, gg| v.push((f, u, i as u16, s.rnd, gg))); } v });
    let n: usize = tr.iter().map(|v| v.len()).sum();
    let (mut mu, mut sd) = ([0f64; NF], [0f64; NF]);
    for v in &tr { for x in v { for j in 0..NF { mu[j] += x.0[j] as f64; } } }
    for j in 0..NF { mu[j] /= n as f64; }
    for v in &tr { for x in v { for j in 0..NF { sd[j] += (x.0[j] as f64 - mu[j]).powi(2); } } }
    let st = Stats { mu: mu.map(|x| x as f32), sd: sd.map(|x| ((x / n as f64).sqrt() as f32).max(1e-3)) };
    let (mut f, mut u, mut m, mut r, mut gl) = (vec![], vec![], vec![], vec![], vec![]);
    for v in tr { for x in v { f.push(st.norm(&x.0)); u.push(x.1); m.push(x.2); r.push(x.3); gl.push(x.4); } }
    let g = Lib::new(f, u, m, r, gl);
    if let Ok(v) = std::env::var("HPEN") { PEN.store(v.parse::<f32>().unwrap().to_bits(), std::sync::atomic::Ordering::Relaxed); }
    let mut gdm = Dm::default(); for i in 0..trains.len() { for s in build_segs(&dir, &ms[trains[i]]).iter().filter(|s| s.par == 0) { gdm.add(s); } }
    let mut seed = 0x9e3779b97f4a7c15u64;
    let gq: Vec<usize> = (0..1500).map(|_| (rnd(&mut seed) % n as u64) as usize).collect();
    let wg = cd([1.0; NF], 3, &|w| gerr(&g, &gq, w, 16));
    let segs: Vec<Vec<Sg>> = pmap(tests.len(), &|i| build_segs(&dir, &ms[tests[i]]));
    // players with enough own par-0 data and at least one par-1 round
    let mut keys: Vec<(usize, u8, u8)> = vec![];
    for (ti, ss) in segs.iter().enumerate() { let mut ks: Vec<(u8, u8)> = ss.iter().map(|s| (s.pid, s.team)).collect::<BTreeSet<_>>().into_iter().collect(); ks.dedup_by_key(|k| k.0); for (p, t) in ks { keys.push((ti, p, t)); } }
    let mut pl: Vec<P> = pmap(keys.len(), &|i| { let (ti, pid, team) = keys[i]; let (mut f, mut u, mut m, mut r, mut gl) = (vec![], vec![], vec![], vec![], vec![]); let mut dm = Dm::default();
        for s in segs[ti].iter().filter(|s| s.pid == pid && s.par == 0) { dm.add(s); samples(s, |a, b, gg| { f.push(st.norm(&a)); u.push(b); m.push(0u16); r.push(s.rnd); gl.push(gg); }); }
        P { ti, pid, team, dm, own: Lib::new(f, u, m, r, gl), cve: [0.0; NK * NO], w: wg, ow: 1.0 } }).into_iter().filter(|p| p.own.f.len() >= 300).collect();
    let qsel = |o: &Lib, s: u64| -> Vec<usize> { let mut sd = s; (0..120).map(|_| (rnd(&mut sd) % o.f.len() as u64) as usize).collect() };
    // stage A: CV over (k, own weight) with the global metric
    let cvs = pmap(pl.len(), &|i| { let p = &pl[i]; let qs = qsel(&p.own, 77 + i as u64); let mut e = [0.0; NK * NO];
        for a in 0..NK { for b in 0..NO { e[a * NO + b] = oerr(&g, &p.own, &qs, &wg, KS[a], OWS[b]); } } e });
    for (p, e) in pl.iter_mut().zip(cvs) { p.cve = e; }
    let tot: Vec<f64> = (0..NK * NO).map(|c| pl.iter().map(|p| p.cve[c]).sum()).collect();
    let bc = (0..NK * NO).min_by(|&a, &b| tot[a].partial_cmp(&tot[b]).unwrap()).unwrap(); let (bk, bog) = (bc / NO, OWS[bc % NO]); let k = KS[bk];
    // stage B: per-player own weight (shrunk geometrically to pooled) and metric (CD on own LOO error, shrunk geometrically to global)
    let tuned = pmap(pl.len(), &|i| { let p = &pl[i]; let bo = (0..NO).min_by(|&a, &b| p.cve[bk * NO + a].partial_cmp(&p.cve[bk * NO + b]).unwrap()).unwrap();
        let ow = (bog * OWS[bo]).sqrt(); let qs = qsel(&p.own, 1000 + i as u64);
        let wc = cd(wg, 2, &|w| oerr(&g, &p.own, &qs, w, k, ow)); let mut w = wg; for j in 0..NF { w[j] = (wg[j] * wc[j]).sqrt(); } (w, ow) });
    for (p, (w, ow)) in pl.iter_mut().zip(tuned) { p.w = w; p.ow = ow; }
    let mate: Vec<usize> = (0..pl.len()).map(|i| { let c: Vec<usize> = (0..pl.len()).filter(|&j| pl[j].ti == pl[i].ti && pl[j].team == pl[i].team).collect(); let a = c.iter().position(|&j| j == i).unwrap(); if c.len() > 1 { c[(a + 1) % c.len()] } else { i } }).collect();
    // stage C: closed-loop windows on par-1 rounds, every 10 s from 5 s; errors at H = 1, 2, 5, 10 s after re-sync
    let ev = pmap(pl.len(), &|i| { let (p, q) = (&pl[i], &pl[mate[i]]); let mut out: Vec<[[f32; 4]; 6]> = vec![];
        for sg in segs[p.ti].iter().filter(|s| s.pid == p.pid && s.par == 1) { let nn = sg.x.len(); let mut s = 320;
            while s + 640 < nn { let s0 = feat(sg, s); let mut e = [[0f32; 4]; 6]; let (cp, tb) = (cur_place(sg, s), (s / 320).min(3) as u8);
                let gl = |d: Option<&Dm>| Some(Dm::pick(d, &gdm, cp, tb)).filter(|&x| x != 255); let go = Some(goal_at(sg, s)).filter(|&x| x != 255);
                let ro = [rollout(&g, Some(&p.own), &st, s0, &p.w, k, p.ow, None, 10), rollout(&g, Some(&p.own), &st, s0, &p.w, k, p.ow, gl(Some(&p.dm)), 10),
                    rollout(&g, Some(&p.own), &st, s0, &p.w, k, p.ow, gl(Some(&q.dm)), 10), rollout(&g, Some(&p.own), &st, s0, &p.w, k, p.ow, gl(None), 10), rollout(&g, Some(&p.own), &st, s0, &p.w, k, p.ow, go, 10)];
                for (h, &hh) in HS.iter().enumerate() { let t = s + 64 * hh; let (dx, dy) = (sg.x[t] - sg.x[s], sg.y[t] - sg.y[s]);
                    for (c, c2) in [(0, 0), (1, 1), (2, 2), (3, 3), (5, 4)] { e[c][h] = (ro[c2][hh - 1][0] - dx).hypot(ro[c2][hh - 1][1] - dy); }
                    e[4][h] = dx.hypot(dy); }
                out.push(e); s += 640; } } out });
    let tis: Vec<usize> = pl.iter().map(|p| p.ti).collect();
    let recs: Vec<(usize, usize, [[f32; 4]; 6])> = ev.iter().enumerate().flat_map(|(i, v)| { let t = tis[i]; v.iter().map(move |e| (t, i, *e)) }).collect();
    let live: Vec<usize> = recs.iter().map(|r| r.0).collect::<BTreeSet<_>>().into_iter().collect();
    let by: Vec<Vec<usize>> = live.iter().map(|&t| (0..recs.len()).filter(|&i| recs[i].0 == t).collect()).collect();
    let mut sg_ = 0x1234567u64; let reps: Vec<Vec<usize>> = (0..1000).map(|_| (0..live.len()).map(|_| (rnd(&mut sg_) % live.len() as u64) as usize).collect()).collect();
    let med = |c: usize, h: usize, ix: &[usize]| { let mut v: Vec<f64> = ix.iter().flat_map(|&b| by[b].iter().map(|&i| recs[i].2[c][h] as f64)).collect(); pct(&mut v, 0.5) };
    let ci = |f: &dyn Fn(&[usize]) -> f64| { let mut v: Vec<f64> = reps.iter().map(|r| f(r)).filter(|x| x.is_finite()).collect(); (pct(&mut v, 0.025), pct(&mut v, 0.975)) };
    let all: Vec<usize> = (0..live.len()).collect();
    let mut o = format!("hybrid: train matches {} test matches {} (with windows {}), players {}, windows {}; library samples {}; stride 8 ticks, future 64 ticks\n", trains.len(), tests.len(), live.len(), pl.len(), recs.len(), n);
    o += &format!("CV (own LOO over par-0 rounds, pooled): k={} own-weight (distance scale)={}; per-player own weight shrunk geometrically to pooled, metric = sqrt(global*coordinate-descent). Goal = predicted next place (own/mate/global decision counts by current place x 5s bucket, own shrunk to global with 3 pseudo-counts); kNN goal-mismatch penalty {} (HPEN). Goal fixed during each rollout. Physical variant NOT run.\n", k, bog, pen()); let _ = ("\n", k, bog);
    o += "== median xy error (u) on par-1 rounds, re-sync every H s, windows every 10 s from 5 s; [95% match-bootstrap CI, 1000 reps] ==\n";
    o += "method              "; for h in HS { o += &format!(" | H={h:<2}s                "); } o += "\n";
    for c in 0..6 { o += &format!("{:<26}", MN[c]); for h in 0..4 { let (lo, hi) = ci(&|ix| med(c, h, ix)); o += &format!(" | {:6.1} [{:6.1},{:6.1}]", med(c, h, &all), lo, hi); } o += "\n"; }
    for (a, b, nm) in [(1, 2, "own-mate"), (1, 0, "hyb-own minus motionmatch"), (1, 3, "hyb-own minus hyb-global"), (1, 4, "hyb-own minus stay")] { o += &format!("{nm:<26}"); for h in 0..4 { let d = |ix: &[usize]| med(a, h, ix) - med(b, h, ix); let (lo, hi) = ci(&d); o += &format!(" | {:6.1} [{:6.1},{:6.1}]", d(&all), lo, hi); } o += "\n"; }
    print!("{o}");
}

use std::sync::atomic::{AtomicU32, Ordering};
static PEN: AtomicU32 = AtomicU32::new(0x40000000); // 2.0
fn pen() -> f32 { f32::from_bits(PEN.load(Ordering::Relaxed)) }
/// last nonzero place at or before t (0 if none)
fn cur_place(s: &Sg, t: usize) -> u8 { s.pl[..=t].iter().rev().copied().find(|&p| p != 0).unwrap_or(0) }
/// first place after t that differs from the current one; 255 if none
fn goal_at(s: &Sg, t: usize) -> u8 { let c = cur_place(s, t); s.pl[t + 1..].iter().copied().find(|&p| p != 0 && p != c).unwrap_or(255) }
/// next-place counts keyed by (current place, 5 s bucket)
#[derive(Default)]
struct Dm { c: HashMap<(u8, u8), HashMap<u8, f32>> }
impl Dm {
    fn add(&mut self, s: &Sg) { let mut t = 32; while t + 64 < s.x.len() { let g = goal_at(s, t); if g != 255 { *self.c.entry((cur_place(s, t), (t / 320).min(3) as u8)).or_default().entry(g).or_insert(0.0) += 1.0; } t += 8; } }
    /// counts for (cp, tb); falls back to all buckets when empty
    fn counts(&self, cp: u8, tb: u8) -> HashMap<u8, f32> {
        if let Some(m) = self.c.get(&(cp, tb)) { return m.clone(); }
        let mut o: HashMap<u8, f32> = HashMap::new(); for ((c, _), m) in &self.c { if *c == cp { for (k, v) in m { *o.entry(*k).or_insert(0.0) += v; } } } o }
    /// argmax of own counts + 3 * normalised global; 255 if nothing known
    fn pick(own: Option<&Dm>, g: &Dm, cp: u8, tb: u8) -> u8 {
        let gc = g.counts(cp, tb); let tot: f32 = gc.values().sum::<f32>().max(1e-6);
        let mut sc: HashMap<u8, f32> = gc.iter().map(|(&k, &v)| (k, 3.0 * v / tot)).collect();
        if let Some(o) = own { for (k, v) in o.counts(cp, tb) { *sc.entry(k).or_insert(0.0) += v; } }
        sc.into_iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then(b.0.cmp(&a.0))).map_or(255, |x| x.0)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hash_knn_matches_brute_force() {
        let mut s = 99u64; let mut r = || (rnd(&mut s) % 100000) as f32 / 100000.0;
        let n = 3000; let f: Vec<[f32; NF]> = (0..n).map(|_| { let mut a = [0f32; NF]; for j in 0..NF { a[j] = if j < 2 { r() * 4.0 - 2.0 } else { r() * 2.0 - 1.0 }; } a }).collect();
        let lib = Lib::new(f.clone(), vec![[0.0; 2]; n], vec![0; n], vec![0; n], vec![0; n]);
        let mut w = [1f32; NF]; for j in 0..NF { w[j] = 0.1 + r() * 3.0; }
        for qi in 0..20 { let q = f[qi * 7]; let ex = |i: usize| i % 5 == 0; let got = lib.knn(&q, &w, 10, 0.5, None, &ex);
            let mut bf: Vec<f32> = (0..n).filter(|&i| !ex(i)).map(|i| 0.5 * (0..NF).map(|j| w[j] * (f[i][j] - q[j]).powi(2)).sum::<f32>()).collect();
            bf.sort_by(|a, b| a.partial_cmp(b).unwrap());
            assert_eq!(got.len(), 10); for t in 0..10 { assert!((got[t].0 - bf[t]).abs() < 1e-4, "{} {} {}", qi, got[t].0, bf[t]); } }
    }
    #[test]
    fn own_decisions_override_global_prior() {
        let mk = |pl: Vec<u8>| { let n = pl.len(); Sg { pid: 0, team: 2, par: 0, rnd: 0, pl, x: vec![0.0; n], y: vec![0.0; n], yaw: vec![0.0; n], hp: vec![0; n], ao: vec![0; n], ae: vec![0; n], td: vec![0; n] } };
        let (mut a, mut b, mut g) = (Dm::default(), Dm::default(), Dm::default());
        let to = |p: u8| { let mut v = vec![1u8; 200]; for t in 100..200 { v[t] = p; } v };
        for _ in 0..10 { g.add(&mk(to(7))); } for _ in 0..10 { a.add(&mk(to(9))); } let _ = &mut b;
        assert_eq!(goal_at(&mk(to(7)), 40), 7);
        assert_eq!(Dm::pick(None, &g, 1, 0), 7); assert_eq!(Dm::pick(Some(&a), &g, 1, 0), 9);
    }
}

