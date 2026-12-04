// Per-player generator theta_u -> plan -> Follower2. usage: generator [data/mv]
use sim::movement::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};

const NC: usize = 108; // real ctx: pistol*econ*scorediff*prevround*teammate-site; old 6-key if no .ctx // ctx = buy(2: weapon top speed >=235 light / else heavy)*3 + teammates' modal first site (A,B,mid)
const W: usize = 1280; const A: f64 = 32.0; const KEEP: usize = 3840;
#[derive(Clone, Copy)]
struct Row { tick: u32, pid: u8, rnd: u8, team: u8, place: u8, flags: u16, wid: u16, duck: f64, p: [f64; 3], v: [f64; 3], yaw: f64 }
impl Row { fn f(&self, b: u16) -> bool { self.flags >> b & 1 == 1 } }
fn load(bin: &str, pl: &str) -> Vec<Row> {
    let b = std::fs::read(bin).unwrap(); let q = std::fs::read(pl).unwrap();
    assert_eq!(q.len(), b.len() / 52 * 2);
    let f = |c: &[u8], o: usize| f32::from_le_bytes(c[o..o + 4].try_into().unwrap()) as f64;
    b.chunks_exact(52).enumerate().map(|(i, c)| Row {
        tick: u32::from_le_bytes(c[0..4].try_into().unwrap()), pid: c[4], rnd: c[5], team: q[2 * i], place: q[2 * i + 1],
        flags: u16::from_le_bytes([c[6], c[7]]), wid: u16::from_le_bytes([c[8], c[9]]), duck: c[11] as f64 / 255.0,
        p: [f(c, 12), f(c, 16), f(c, 20)], v: [f(c, 24), f(c, 28), f(c, 32)], yaw: f(c, 36) }).collect()
}
fn pct(v: &mut Vec<f64>, q: f64) -> f64 { if v.is_empty() { return f64::NAN; } v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * q) as usize] }
fn mode_wid(r: &[Row]) -> u16 { let mut c: HashMap<u16, usize> = HashMap::new(); for x in r { *c.entry(x.wid).or_default() += 1; } c.into_iter().max_by_key(|x| (x.1, x.0)).map(|x| x.0).unwrap_or(0) }

type Pts = [f64; 16]; // 8 xy points
#[derive(Clone, Default)]
struct Rd { ctx: usize, pid: u8, team: u8, rnd: u8, par: usize, wid: u16, route: Vec<u8>, enter: Vec<usize>, leave: usize,
    holds: Vec<(u8, f64, f64)>, tp: Vec<((u8, u8), Pts, f64)>, ent: Vec<(u8, [f64; 2])>, modes: Vec<(u8, [f64; 3])>, seg: Vec<Row> }
fn resample(xy: &[[f64; 2]]) -> Pts {
    let mut cum = vec![0.0]; for i in 1..xy.len() { cum.push(cum[i - 1] + (xy[i][0] - xy[i - 1][0]).hypot(xy[i][1] - xy[i - 1][1])); }
    let tot = *cum.last().unwrap(); let mut o = [0.0; 16]; let mut i = 0;
    for j in 0..8 {
        let tg = tot * j as f64 / 7.0; while i + 2 < xy.len() && cum[i + 1] < tg { i += 1; }
        let (a, b) = (xy[i], xy[(i + 1).min(xy.len() - 1)]); let sl = cum[(i + 1).min(xy.len() - 1)] - cum[i];
        let f = if sl < 1e-9 { 0.0 } else { ((tg - cum[i]) / sl).clamp(0.0, 1.0) };
        o[2 * j] = a[0] + (b[0] - a[0]) * f; o[2 * j + 1] = a[1] + (b[1] - a[1]) * f;
    }
    o
}
fn mk(seg: &[Row], keep: bool) -> Option<Rd> {
    let w = &seg[..seg.len().min(W + 1)];
    let (mut route, mut enter) = (vec![], vec![]);
    for (i, x) in w.iter().enumerate() { if x.place != 0 && !route.contains(&x.place) { route.push(x.place); enter.push(i); if route.len() == 4 { break; } } }
    if route.len() < 2 { return None; }
    let n = route.len();
    let leave = w.iter().position(|x| (x.p[0] - w[0].p[0]).hypot(x.p[1] - w[0].p[1]) > 8.0).unwrap_or(w.len());
    let end = |k: usize| if k + 1 < n { enter[k + 1] } else { w.len() };
    let (mut holds, mut hend) = (vec![], vec![0usize; n]);
    for k in 1..n {
        let (lo, hi) = (enter[k].max(leave), end(k)); let mut run = 0;
        for i in lo..hi {
            if w[i].v[0].hypot(w[i].v[1]) < 30.0 { run += 1; } else { run = 0; }
            if run >= 32 {
                let hs = i + 1 - run; let mut he = i + 1; while he < hi && w[he].v[0].hypot(w[he].v[1]) < 30.0 { he += 1; }
                hend[k] = he; holds.push((route[k], (he - lo) as f64, w[(hs + he) / 2].yaw.to_radians())); break;
            }
        }
    }
    let ts = |k: usize| (if hend[k] > 0 { hend[k] } else { enter[k].max(leave) }).min(end(k));
    let mut tp = vec![];
    for k in 0..n - 1 { let (s, e) = (ts(k), enter[k + 1]); if e > s { let xy: Vec<[f64; 2]> = w[s..=e].iter().map(|x| [x.p[0], x.p[1]]).collect(); tp.push(((route[k], route[k + 1]), resample(&xy), ((e - s) as f64).max(4.0))); } }
    let ent = (0..n).map(|k| (route[k], [w[enter[k]].p[0], w[enter[k]].p[1]])).collect();
    let modes = (0..n).map(|k| { let mut c = [0.0; 3]; for x in &w[enter[k]..end(k)] { c[if x.f(8) { 1 } else if x.duck > 0.5 { 2 } else { 0 }] += 1.0; } (route[k], c) }).collect();
    Some(Rd { route, enter, leave, holds, tp, ent, modes, wid: mode_wid(w), seg: if keep { seg[..seg.len().min(KEEP)].to_vec() } else { vec![] }, ..Default::default() })
}

#[derive(Clone, Default)]
struct Hd { vis: f64, k: f64, dmed: f64, sy: f64, cy: f64 }
#[derive(Clone, Default)]
struct Th { cnt: HashMap<(u8, u8), f64>, rs: HashMap<u8, f64>, path: HashMap<(u8, u8), (Pts, usize)>, transit: HashMap<(u8, u8), (f64, usize)>,
    leave: (f64, usize), hold: HashMap<u8, Hd>, mode: HashMap<u8, [f64; 3]>, cent: HashMap<u8, ([f64; 2], usize)> }
// context-conditional theta: ctx counts + 0.5*base counts; transit/leave from ctx rounds when n>=2, else base
fn fit_ctx(rds: &[&Rd], base: &Th, c: usize) -> Th {
    let sub: Vec<&Rd> = rds.iter().filter(|r| r.ctx == c).cloned().collect(); let mut t = base.clone(); if sub.is_empty() { return t; }
    let x = fit(&sub);
    // row-normalized prior (was flat 0.5*base, which swamped a bucket's own counts ~50:1): each row keeps at most 4 pseudo-counts
    let sc = |a: u8| (4.0 / base.rs.get(&a).copied().unwrap_or(1.0).max(1e-9)).min(0.5);
    for (k, v) in t.cnt.iter_mut() { *v *= sc(k.0); } for (k, v) in t.rs.iter_mut() { *v *= sc(*k); }
    for (k, v) in &x.cnt { *t.cnt.entry(*k).or_default() += v; } for (k, v) in &x.rs { *t.rs.entry(*k).or_default() += v; }
    for (k, v) in &x.transit { if v.1 >= 2 { t.transit.insert(*k, *v); } } if x.leave.1 >= 2 { t.leave = x.leave; } t
}
impl Th { fn nparams(&self) -> usize { self.cnt.len() + self.path.len() * 16 + self.transit.len() + 1 + self.hold.len() * 3 + self.mode.len() * 3 } }
fn fit(rds: &[&Rd]) -> Th {
    let mut t = Th::default();
    let (mut tr, mut lv, mut dw): (HashMap<(u8, u8), Vec<f64>>, Vec<f64>, HashMap<u8, Vec<f64>>) = Default::default();
    for r in rds {
        let mut prev = 0u8; for &p in &r.route { *t.cnt.entry((prev, p)).or_default() += 1.0; *t.rs.entry(prev).or_default() += 1.0; prev = p; }
        for (k, pts, tt) in &r.tp { let e = t.path.entry(*k).or_insert(([0.0; 16], 0)); for i in 0..16 { e.0[i] += pts[i]; } e.1 += 1; tr.entry(*k).or_default().push(*tt); }
        lv.push(r.leave as f64);
        for &p in &r.route[1..] { t.hold.entry(p).or_default().vis += 1.0; }
        for &(p, d, y) in &r.holds { let h = t.hold.entry(p).or_default(); h.k += 1.0; h.sy += y.sin(); h.cy += y.cos(); dw.entry(p).or_default().push(d); }
        for (p, c) in &r.modes { let m = t.mode.entry(*p).or_default(); for i in 0..3 { m[i] += c[i]; } }
        for (p, xy) in &r.ent { let c = t.cent.entry(*p).or_insert(([0.0; 2], 0)); c.0[0] += xy[0]; c.0[1] += xy[1]; c.1 += 1; }
    }
    for e in t.path.values_mut() { for i in 0..16 { e.0[i] /= e.1 as f64; } }
    for (k, mut v) in tr { let n = v.len(); t.transit.insert(k, (pct(&mut v, 0.5), n)); }
    for (p, mut v) in dw { t.hold.get_mut(&p).unwrap().dmed = pct(&mut v, 0.5); }
    for c in t.cent.values_mut() { c.0[0] /= c.1 as f64; c.0[1] /= c.1 as f64; }
    t.leave = (pct(&mut lv, 0.5), lv.len()); t
}

struct Gen<'a> { o: &'a Th, g: &'a Th, ab: [bool; 5], np: usize, a: f64, gate: usize, mt: Option<&'a Th> } // ab[i]: use global for component route,path,timing,holds,modes
impl<'a> Gen<'a> {
    fn raw(&self, a: u8, b: u8) -> f64 {
        let k = (a, b); let z = |m: Option<&f64>| m.copied().unwrap_or(0.0);
        let (oc, or) = if self.ab[0] { (0.0, 0.0) } else { (z(self.o.cnt.get(&k)), z(self.o.rs.get(&a))) };
        let pg = (z(self.g.cnt.get(&k)) + 0.5) / (z(self.g.rs.get(&a)) + 0.5 * (self.np - 1) as f64);
        let pg = self.mt.map_or(pg, |m| (z(m.cnt.get(&k)) + self.a * pg) / (z(m.rs.get(&a)) + self.a)); // shrink toward teammate
        (oc + self.a * pg) / (or + self.a)
    }
    fn next(&self, r: &[u8]) -> Vec<(u8, f64)> {
        let a = *r.last().unwrap_or(&0);
        let mut c: Vec<(u8, f64)> = (1..self.np as u8).filter(|b| !r.contains(b)).map(|b| (b, self.raw(a, b))).collect();
        let s: f64 = c.iter().map(|x| x.1).sum(); for x in &mut c { x.1 /= s; } c
    }
    fn ml(&self) -> Vec<u8> {
        let mut beam: Vec<(Vec<u8>, f64)> = vec![(vec![], 0.0)];
        for _ in 0..4 {
            let mut nb = vec![]; for (r, l) in &beam { for (b, p) in self.next(r) { let mut r2 = r.clone(); r2.push(b); nb.push((r2, l + p.ln())); } }
            nb.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap()); nb.truncate(32); beam = nb;
        }
        beam.remove(0).0
    }
    fn sample(&self, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1; let mut r = vec![];
        for _ in 0..4 {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17; let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            let c = self.next(&r); let mut acc = 0.0; let mut pick = c.last().unwrap().0;
            for (b, p) in &c { acc += p; if u < acc { pick = *b; break; } }
            r.push(pick);
        }
        r
    }
    fn hold(&self, b: u8) -> (f64, f64, Option<f64>) {
        let gh = self.g.hold.get(&b); let oh = if self.ab[3] { None } else { self.o.hold.get(&b) };
        let pg = gh.filter(|h| h.vis > 0.0).map_or(0.2, |h| h.k / h.vis);
        let (k, v) = oh.map_or((0.0, 0.0), |h| (h.k, h.vis));
        let src = oh.filter(|h| h.k >= 1.0).or(gh.filter(|h| h.k >= 1.0));
        ((k + 4.0 * pg) / (v + 4.0), src.map_or(0.0, |h| h.dmed), src.map(|h| h.sy.atan2(h.cy).to_degrees()))
    }
    fn mode(&self, b: u8) -> Mode {
        let sh = |c: &[f64; 3]| { let n: f64 = c.iter().sum(); if n > 0.0 { [c[0] / n, c[1] / n, c[2] / n] } else { [1.0, 0.0, 0.0] } };
        let gs = self.g.mode.get(&b).map_or([1.0, 0.0, 0.0], sh);
        let oc = if self.ab[4] { None } else { self.o.mode.get(&b) }; let n: f64 = oc.map_or(0.0, |c| c.iter().sum());
        let v: Vec<f64> = (0..3).map(|i| (oc.map_or(0.0, |c| c[i]) + 4.0 * gs[i]) / (n + 4.0)).collect();
        if v[1] > v[0] && v[1] >= v[2] { Mode::Walk } else if v[2] > v[0] { Mode::Crouch } else { Mode::Run }
    }
    fn plan(&self, route: &[u8], start: [f64; 3]) -> (Vec<Wp>, Vec<f64>) {
        let (o, g, ab) = (self.o, self.g, self.ab);
        let lv = if !ab[2] && o.leave.1 >= self.gate { o.leave.0 } else { self.mt.filter(|m| m.leave.1 >= self.gate).map_or(g.leave.0, |m| m.leave.0) };
        let mut w = vec![Wp { p: start, arrive: 0, dwell: lv as u32, mode: Mode::Run, yaw: 0.0 }];
        let (mut t, mut arr, mut pos) = (lv, vec![0.0], [start[0], start[1]]);
        for k in 0..route.len().saturating_sub(1) {
            let (a, b) = (route[k], route[k + 1]);
            let pth = (if !ab[1] { o.path.get(&(a, b)).filter(|x| x.1 >= self.gate) } else { None }).or_else(|| self.mt.and_then(|m| m.path.get(&(a, b)).filter(|x| x.1 >= self.gate))).or_else(|| g.path.get(&(a, b))).map(|x| x.0);
            let tro = (if !ab[2] { o.transit.get(&(a, b)).filter(|x| x.1 >= self.gate) } else { None }).or_else(|| self.mt.and_then(|m| m.transit.get(&(a, b)).filter(|x| x.1 >= self.gate))).or_else(|| g.transit.get(&(a, b))).map(|x| x.0);
            let pts: Pts = match pth { Some(p) => p, None => match g.cent.get(&b) {
                Some(c) => { let mut p = [0.0; 16]; for j in 0..8 { let f = j as f64 / 7.0; p[2 * j] = pos[0] + (c.0[0] - pos[0]) * f; p[2 * j + 1] = pos[1] + (c.0[1] - pos[1]) * f; } p }
                None => break } };
            let len: f64 = (1..8).map(|j| (pts[2 * j] - pts[2 * j - 2]).hypot(pts[2 * j + 1] - pts[2 * j - 1])).sum();
            let tr = tro.unwrap_or(len / 150.0 * 64.0).max(4.0); let m = self.mode(b);
            let mut prev = pos;
            for j in 1..8 {
                let arrive = ((t + tr * j as f64 / 7.0).round() as u32).max(w.last().unwrap().arrive + 1);
                let q = [pts[2 * j], pts[2 * j + 1]];
                w.push(Wp { p: [q[0], q[1], start[2]], arrive, dwell: 0, mode: m, yaw: (q[1] - prev[1]).atan2(q[0] - prev[0]).to_degrees() }); prev = q;
            }
            pos = prev; t += tr; arr.push(t);
            let (ph, dm, yw) = self.hold(b); let d = (ph * dm).round() as u32;
            if d > 0 { let l = w.last_mut().unwrap(); l.dwell = d; if let Some(y) = yw { l.yaw = y; } }
            t += d as f64;
        }
        (w, arr)
    }
}
fn follow(plan: Vec<Wp>, seg: &[Row], p: &Params, mx: f64, gr: Option<&Grid>) -> (f64, f64) {
    let mut fo = Follower2::new(plan); let mut s = start_state(seg[0].p, seg[0].v, seg[0].f(0));
    let (mut sum, mut e10) = (0.0, f64::NAN);
    for t in 0..seg.len() - 1 {
        let inp = fo.input(t as u32, &s, p, mx, gr);
        s = roll_step(p, gr, &s, &inp, false, seg[0].pid, None);
        let e = (s.pos[0] - seg[t + 1].p[0]).hypot(s.pos[1] - seg[t + 1].p[1]); sum += e; if t + 1 == 640 { e10 = e; }
    }
    (sum / (seg.len() - 1) as f64, e10)
}
fn mix(a: u64, b: u64) -> u64 { let mut x = a ^ b.wrapping_mul(0x9E3779B97F4A7C15); x = (x ^ x >> 30).wrapping_mul(0xBF58476D1CE4E5B9); x ^ x >> 27 }
// [e1w, e1t, e2w(best of 16), e2ml, mml, mb, terr]
fn eval_round(g: &Gen, rd: &Rd, p: &Params, mx: f64, seed: u64, gf: &Grid) -> [f64; 10] {
    let (seg, st) = (&rd.seg, rd.seg[0].p);
    let (e1w, e1t) = follow(g.plan(&rd.route, st).0, seg, p, mx, None);
    let mlr = g.ml(); let hit = |r: &[u8]| r.len() >= rd.route.len() && r[..rd.route.len()] == rd.route[..];
    let (pl, arr) = g.plan(&mlr, st); let (e2ml, e2t) = follow(pl.clone(), seg, p, mx, None); let (e3w, e3t) = follow(pl, seg, p, mx, Some(gf));
    let (mut best, mut mb) = (f64::INFINITY, hit(&mlr));
    for i in 0..16 { let r = g.sample(mix(seed, i)); mb |= hit(&r); best = best.min(follow(g.plan(&r, st).0, seg, p, mx, None).0); }
    let te: Vec<f64> = (1..=2).filter(|&k| k < rd.route.len() && k < arr.len()).map(|k| (arr[k] - rd.enter[k] as f64).abs()).collect();
    [e1w, e1t, best, e2ml, hit(&mlr) as u8 as f64, mb as u8 as f64, if te.is_empty() { f64::NAN } else { te.iter().sum::<f64>() / te.len() as f64 }, e2t, e3w, e3t]
}
fn build(rows: &[Row], test: bool) -> Vec<Rd> {
    let ranks: BTreeSet<u8> = rows.iter().map(|r| r.rnd).collect(); let rank: HashMap<u8, usize> = ranks.iter().enumerate().map(|(i, &r)| (r, i)).collect();
    let mut fend: HashMap<u8, u32> = HashMap::new();
    for k in 2..rows.len() { let (a, b) = (&rows[k - 1], &rows[k]);
        if a.pid == b.pid && a.rnd == b.rnd && b.tick == a.tick + 1 && rows[k - 2].pid == a.pid && rows[k - 2].rnd == a.rnd && (b.p[0] - a.p[0]).hypot(b.p[1] - a.p[1]) > 0.5 { let e = fend.entry(b.rnd).or_insert(b.tick); *e = (*e).min(b.tick); } }
    let (mut out, mut i) = (vec![], 0);
    while i < rows.len() {
        let mut j = i; while j < rows.len() && rows[j].pid == rows[i].pid && rows[j].rnd == rows[i].rnd { j += 1; }
        let par = rank[&rows[i].rnd] % 2;
        if let Some(&f) = fend.get(&rows[i].rnd) { if test || par == 0 { if let Some(a) = (i..j).find(|&k| rows[k].tick == f) {
            let mut b = a + 1; while b < j && rows[b].tick == rows[b - 1].tick + 1 { b += 1; }
            if b - a >= 64 { if let Some(mut r) = mk(&rows[a..b], test) { r.pid = rows[i].pid; r.team = rows[a].team; r.rnd = rows[i].rnd; r.par = par; out.push(r); } }
        } } }
        i = j;
    }
    out
}
fn eval_match(mi: usize, rds: &[Rd], g: &Th, gc: &[Th], np: usize, maxs: &HashMap<u16, f64>, p: &Params, gf: &Grid, fa: f64, fb: f64) -> (Vec<(usize, [f64; 10])>, Vec<usize>) {
    let mut un: BTreeMap<(u8, u8), Vec<&Rd>> = BTreeMap::new(); for r in rds { un.entry((r.pid, r.team)).or_default().push(r); }
    let (mut out, mut np_u) = (vec![], vec![]);
    for (&(pid, tm), rs) in &un {
        let tr: Vec<&Rd> = rs.iter().filter(|r| r.par == 0).cloned().collect(); let te: Vec<&&Rd> = rs.iter().filter(|r| r.par == 1 && r.seg.len() >= 64).collect();
        let mates: Vec<u8> = un.keys().filter(|k| k.1 == tm && k.0 != pid).map(|k| k.0).collect();
        if te.is_empty() || mates.is_empty() { continue; }
        let mut all = mates.clone(); all.push(pid); all.sort();
        let mate = mates[all.iter().position(|&q| q == pid).unwrap() % mates.len()];
        let mt: Vec<&Rd> = un[&(mate, tm)].iter().filter(|r| r.par == 0).cloned().collect();
        let (own, mth) = (fit(&tr), fit(&mt)); np_u.push(own.nparams());
        let (oc, mc): (Vec<Th>, Vec<Th>) = (0..NC).map(|c| (fit_ctx(&tr, &own, c), fit_ctx(&mt, &mth, c))).unzip();
        let mut gens = vec![Gen { o: &own, g, ab: [false; 5], np, a: A, gate: 2, mt: None }, Gen { o: &mth, g, ab: [false; 5], np, a: A, gate: 2, mt: None }, Gen { o: g, g, ab: [false; 5], np, a: A, gate: 2, mt: None }];
        for i in 0..5 { let mut ab = [false; 5]; ab[i] = true; gens.push(Gen { o: &own, g, ab, np, a: A, gate: 2, mt: None }); }
        gens.push(Gen { o: &own, g, ab: [false; 5], np, a: fa, gate: 1, mt: Some(&mth) });
        for q in [&own, &mth, g] { gens.push(Gen { o: q, g, ab: [false; 5], np, a: fb, gate: 1, mt: None }); }
        for r in te { let mx = *maxs.get(&r.wid).unwrap_or(&250.0); let seed = mix(mix(mi as u64, pid as u64), r.rnd as u64);
            for (c, ge) in gens.iter().enumerate() { out.push((c, eval_round(ge, r, p, mx, seed, gf))); }
            for (c, (o, g2)) in [(&oc[r.ctx], &gc[r.ctx]), (&mc[r.ctx], &gc[r.ctx]), (&gc[r.ctx], g)].iter().enumerate() { out.push((12 + c, eval_round(&Gen { o, g: g2, ab: [false; 5], np, a: fb, gate: 1, mt: None }, r, p, mx, seed, gf))); } }
    }
    (out, np_u)
}

// pick route prior strength A: max held-out route log-lik of the last third of each unit's train rounds
fn cv_a(rds: &[Vec<Rd>], tests: &[usize], g: &Th, np: usize, sm: bool) -> f64 {
    let grid = [2.0, 4.0, 8.0, 16.0, 32.0]; let mut ll = [0.0f64; 5];
    for &mi in tests {
        let mut un: BTreeMap<(u8, u8), Vec<&Rd>> = BTreeMap::new(); for r in &rds[mi] { if r.par == 0 { un.entry((r.pid, r.team)).or_default().push(r); } }
        for (&(pid, tm), rs) in &un {
            let Some(mate) = un.keys().find(|k| k.1 == tm && k.0 != pid) else { continue }; let k = rs.len() * 2 / 3; if k < 1 || rs.len() - k < 1 { continue; }
            let (own, mth) = (fit(&rs[..k]), fit(&un[mate])); 
            for (i, &a) in grid.iter().enumerate() { let ge = Gen { o: &own, g, ab: [false; 5], np, a, gate: 1, mt: if sm { Some(&mth) } else { None } };
                for r in &rs[k..] { for j in 0..r.route.len() { if let Some(p) = ge.next(&r.route[..j]).iter().find(|x| x.0 == r.route[j]) { ll[i] += p.1.ln(); } } } }
        }
    }
    (0..5).max_by(|&a, &b| ll[a].partial_cmp(&ll[b]).unwrap()).map_or(32.0, |i| grid[i])
}
fn perr(a: &[Row], b: &[Row]) -> (f64, f64) {
    let n = a.len().min(b.len()).min(KEEP); if n < 2 { return (f64::NAN, f64::NAN); }
    let e = |t: usize| (a[t].p[0] - b[t].p[0]).hypot(a[t].p[1] - b[t].p[1]);
    ((0..n).map(e).sum::<f64>() / n as f64, if n > 640 { e(640) } else { f64::NAN })
}
fn med(v: Vec<f64>) -> f64 { let mut v: Vec<f64> = v.into_iter().filter(|x| x.is_finite()).collect(); pct(&mut v, 0.5) }
// (a) own-vs-global plan diff and (b) real-round pool ceiling; reps index into `live` test slots
fn diag(rds: &[Vec<Rd>], tests: &[usize], g: &Th, np: usize, reps: &[Vec<usize>]) -> String {
    let mut o = String::from("\n== (a) plan diff own vs global (route given) ==\n");
    let (mut nd, mut nf, mut shown) = (0usize, 0usize, 0);
    let pools = ["own", "mate", "othermatch-sameside", "random"]; let nt = tests.len();
    let mut by: Vec<Vec<Vec<[f64; 4]>>> = vec![vec![vec![]; nt]; 4];
    for (ti, &mi) in tests.iter().enumerate() {
        let un: BTreeMap<(u8, u8), Vec<&Rd>> = rds[mi].iter().fold(BTreeMap::new(), |mut m, r| { m.entry((r.pid, r.team)).or_insert_with(Vec::new).push(r); m });
        let others: Vec<&Rd> = tests.iter().filter(|&&x| x != mi).flat_map(|&x| rds[x].iter().filter(|r| r.par == 0)).collect();
        for (&(pid, tm), rs) in &un {
            let tr: Vec<&Rd> = rs.iter().filter(|r| r.par == 0).cloned().collect(); let te: Vec<&&Rd> = rs.iter().filter(|r| r.par == 1 && r.seg.len() >= 64).collect();
            let mates: Vec<u8> = un.keys().filter(|k| k.1 == tm && k.0 != pid).map(|k| k.0).collect();
            if te.is_empty() || mates.is_empty() { continue; }
            let mut all = mates.clone(); all.push(pid); all.sort();
            let mate = mates[all.iter().position(|&q| q == pid).unwrap() % mates.len()];
            let mt: Vec<&Rd> = un[&(mate, tm)].iter().filter(|r| r.par == 0).cloned().collect();
            let own = fit(&tr); let (go, gg) = (Gen { o: &own, g, ab: [false; 5], np, a: A, gate: 2, mt: None }, Gen { o: g, g, ab: [false; 5], np, a: A, gate: 2, mt: None });
            let ss: Vec<&Rd> = others.iter().filter(|r| r.team == tm).cloned().collect();
            for r in te {
                let (po, pg) = (go.plan(&r.route, r.seg[0].p), gg.plan(&r.route, r.seg[0].p));
                let (wo, wg) = (&po.0, &pg.0); let m = wo.len().max(wg.len());
                for i in 0..m { nf += 5; match (wo.get(i), wg.get(i)) { (Some(a), Some(b)) => {
                    nd += (a.p[0] != b.p[0] || a.p[1] != b.p[1]) as usize + (a.arrive != b.arrive) as usize + (a.dwell != b.dwell) as usize + (std::mem::discriminant(&a.mode) != std::mem::discriminant(&b.mode)) as usize + (a.yaw != b.yaw) as usize; }
                    _ => nd += 5 } }
                if shown < 3 { shown += 1;
                    o += &format!("round m{mi} p{pid} r{} route {:?}\n  own arrive {:?}\n  glb arrive {:?}\n", r.rnd, r.route, wo.iter().map(|w| w.arrive).collect::<Vec<_>>(), wg.iter().map(|w| w.arrive).collect::<Vec<_>>());
                    o += &format!("  own xy {:?}\n  glb xy {:?}\n", wo.iter().take(5).map(|w| (w.p[0].round(), w.p[1].round())).collect::<Vec<_>>(), wg.iter().take(5).map(|w| (w.p[0].round(), w.p[1].round())).collect::<Vec<_>>()); }
                let pl: [Vec<&Rd>; 4] = [tr.clone(), mt.clone(), ss.clone(), others.clone()];
                let mut row = vec![];
                for (c, pool) in pl.iter().enumerate() {
                    let mut idx: Vec<usize> = (0..pool.len()).collect(); let sd = mix(mix(mi as u64, pid as u64), r.rnd as u64 + 77 * c as u64);
                    idx.sort_by_key(|&i| mix(sd, i as u64)); idx.truncate(12);
                    let es: Vec<(f64, f64)> = idx.iter().map(|&i| perr(&r.seg, &pool[i].seg)).collect();
                    let fin = |f: &dyn Fn(&(f64, f64)) -> f64| es.iter().map(f).filter(|x| x.is_finite()).fold(f64::NAN, f64::min);
                    row.push([es.first().map_or(f64::NAN, |e| e.0), fin(&|e| e.0), es.first().map_or(f64::NAN, |e| e.1), fin(&|e| e.1)]);
                }
                for c in 0..4 { by[c][ti].push(row[c]); }
            }
        }
    }
    o += &format!("share of plan fields (xy,arrive,dwell,mode,yaw per waypoint) where own != global: {:.4} ({} of {})\n", nd as f64 / nf.max(1) as f64, nd, nf);
    o += "\n== (b) real-round pool ceiling: 12 odd rounds per pool (pools drawn from the 16 test matches; other-match pools exclude own match) ==\nmedian xy err [95% CI over matches]; metrics: whole rand, whole best-of-12, 10s rand, 10s best-of-12\n";
    let live: Vec<usize> = (0..nt).filter(|&t| !by[0][t].is_empty()).collect();
    let st = |c: usize, idx: &[usize], m: usize| med(idx.iter().flat_map(|&t| by[c][t].iter().map(move |r| r[m])).collect());
    let ci = |f: &dyn Fn(&[usize]) -> f64| { let mut v: Vec<f64> = reps.iter().map(|r| f(r)).filter(|x| x.is_finite()).collect(); (pct(&mut v, 0.025), pct(&mut v, 0.975)) };
    for (m, mn) in ["whole rand", "whole best12", "10s rand", "10s best12"].iter().enumerate() {
        o += &format!("{mn}:"); for (c, cn) in pools.iter().enumerate() { let (lo, hi) = ci(&|r| st(c, r, m)); o += &format!("  {cn} {:.1} [{:.1},{:.1}]", st(c, &live, m), lo, hi); }
        let (lo, hi) = ci(&|r| st(0, r, m) - st(1, r, m)); o += &format!("  | own-mate {:.1} [{:.1},{:.1}]", st(0, &live, m) - st(1, &live, m), lo, hi);
        let (lo, hi) = ci(&|r| st(0, r, m) - st(3, r, m)); o += &format!("  own-random {:.1} [{:.1},{:.1}]\n", st(0, &live, m) - st(3, &live, m), lo, hi);
    }
    o
}
fn main() {
    let dir = std::env::args().nth(1).unwrap_or("data/mv".into());
    let mut ms: Vec<String> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.unwrap().file_name().to_str()?.strip_suffix(".bin").map(String::from)).collect(); ms.sort();
    let np = std::fs::read_to_string(format!("{dir}/places.txt")).unwrap().lines().count() + 1;
    let mut cxs: Vec<HashMap<u8, [i64; 6]>> = vec![];
    let (mut rds, mut hist): (Vec<Vec<Rd>>, HashMap<u16, Vec<u32>>) = (vec![], HashMap::new());
    for (i, m) in ms.iter().enumerate() {
        let rows = load(&format!("{dir}/{m}.bin"), &format!("{dir}/{m}.pl")); let test = i % 4 == 3;
        if !test { for r in rows.iter().filter(|r| r.f(0) && !r.f(8) && !r.f(1) && r.duck < 0.05) { hist.entry(r.wid).or_insert_with(|| vec![0; 1024])[(r.v[0].hypot(r.v[1]) as usize).min(1023)] += 1; } }
        rds.push(build(&rows, test));
        cxs.push(std::fs::read_to_string(format!("{dir}/{m}.ctx")).map(|t| t.lines().filter_map(|l| { let v: Vec<i64> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect(); if v.len() == 7 { Some((v[0] as u8, [v[1], v[2], v[3], v[4], v[5], v[6]])) } else { None } }).collect()).unwrap_or_default());
    }
    let maxs: HashMap<u16, f64> = hist.iter().filter_map(|(w, h)| { let n: u32 = h.iter().sum(); if n < 500 { return None; } let mut c = 0; for (b, &x) in h.iter().enumerate() { c += x; if c as f64 >= 0.99 * n as f64 { return Some((*w, b as f64)); } } None }).collect();
    let site: Vec<usize> = std::fs::read_to_string(format!("{dir}/places.txt")).unwrap().lines().map(|n| match n { "ARamp"|"BombsiteA"|"ExtendedA"|"Hole"|"LongA"|"LongDoors"|"OutsideLong"|"Pit"|"ShortStairs"|"UnderA" => 0, "BDoors"|"BombsiteB"|"LowerTunnel"|"OutsideTunnel"|"TunnelStairs"|"UpperTunnel"|"Side" => 1, _ => 2 }).collect();
    for (v, cx) in rds.iter_mut().zip(&cxs) {
        let first: Vec<(u8, u8, u8, usize)> = v.iter().map(|r| (r.rnd, r.team, r.pid, if r.route.len() > 1 && r.enter[1] < 960 { site[r.route[1] as usize - 1] } else { 3 })).collect();
        for r in v.iter_mut() { let mut c = [0usize; 4]; for f in &first { if f.0 == r.rnd && f.1 == r.team && f.2 != r.pid { c[f.3] += 1; } }
            let m = (0..3).max_by_key(|&i| (c[i], 3 - i)).unwrap(); let site3 = if c[m] == 0 { 2 } else { m };
            r.ctx = match cx.get(&r.rnd) { Some(k) => { let (own, opp, bank) = if r.team == 2 { (k[0], k[1], k[2]) } else { (k[1], k[0], k[3]) };
                // k = tscore ctscore bal_t bal_ct pistol prevwin(0 none,1 T,2 CT); bank = own team pre-buy balance sum
                let d = (own - opp).signum() + 1; let pv = if k[5] == 0 { 0 } else if k[5] as u8 + 1 == r.team { 1 } else { 2 };
                ((((k[4] as usize) * 2 + (bank >= 20000) as usize) * 3 + d as usize) * 3 + pv) * 3 + site3 }
                None => (if *maxs.get(&r.wid).unwrap_or(&250.0) >= 235.0 { 0 } else { 1 }) * 3 + site3 }; }
    }
    let tr_all: Vec<&Rd> = rds.iter().enumerate().filter(|(i, _)| i % 4 != 3).flat_map(|(_, v)| v.iter().filter(|r| r.par == 0)).collect();
    let g = fit(&tr_all); let p = Params::from_vec(&[2.2736, 29.2435, 1.9381, 58.6085, 0.5199, 0.3398, 0.5, 264.0352, 767.9955, 30.0]);
    let tests: Vec<usize> = (0..ms.len()).filter(|i| i % 4 == 3).collect();
    let gc: Vec<Th> = (0..NC).map(|c| fit_ctx(&tr_all, &g, c)).collect();
    let fa = cv_a(&rds, &tests, &g, np, true); let fb = cv_a(&rds, &tests, &g, np, false);
    let mut gfl = Grid::default(); for m in ms.iter() { for l in std::fs::read_to_string(format!("{dir}/{m}.grid")).unwrap().lines() { let x: Vec<&str> = l.split(',').collect(); gfl.add(x[0].parse().unwrap(), x[1].parse().unwrap(), x[2].parse().unwrap(), x[4].parse().unwrap(), x[5].parse().unwrap()); } }
    gfl.fill_holes(); gfl.ztol = 26.0; gfl.block = false; // E3: walls-off grid copy as in segment.rs
    let (rr, gg, mm, pp, gcr) = (&rds, &g, &maxs, &p, &gc);
    let res: Vec<(usize, Vec<(usize, [f64; 10])>, Vec<usize>)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..4).map(|t| { let tests = &tests; let gfl = &gfl; s.spawn(move || tests.iter().skip(t).step_by(4).map(|&mi| { let (o, n) = eval_match(mi, &rr[mi], gg, gcr, np, mm, pp, gfl, fa, fb); (mi, o, n) }).collect::<Vec<_>>()) }).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect() });
    let nt = tests.len(); let mut by: Vec<Vec<Vec<[f64; 10]>>> = vec![vec![vec![]; nt]; 15]; let mut npu = vec![];
    for (mi, o, n) in &res { let ti = tests.iter().position(|x| x == mi).unwrap(); for (c, v) in o { by[*c][ti].push(*v); } npu.extend(n.iter().cloned()); }
    let live: Vec<usize> = (0..nt).filter(|&t| !by[0][t].is_empty()).collect();
    let stat = |c: usize, idx: &[usize], m: usize| { let mut v: Vec<f64> = idx.iter().flat_map(|&t| by[c][t].iter().map(|r| r[m])).filter(|x| x.is_finite()).collect(); if !matches!(m, 4 | 5 | 6) { pct(&mut v, 0.5) } else { v.iter().sum::<f64>() / v.len().max(1) as f64 } };
    let names = ["E1 whole-round xy median", "E1 10s xy median", "E2 best-of-16 whole xy median", "E2 ML-route whole xy median", "E2 ML place match", "E2 any-of-17 place match", "E2 timing err first 3 places (ticks, mean)"];
    let mut rng = 0x1234567u64; let mut nx = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    let reps: Vec<Vec<usize>> = (0..1000).map(|_| (0..live.len()).map(|_| live[(nx() % live.len() as u64) as usize]).collect()).collect();
    let ci = |f: &dyn Fn(&[usize]) -> f64| { let mut v: Vec<f64> = reps.iter().map(|r| f(r)).filter(|x| x.is_finite()).collect(); (pct(&mut v, 0.025), pct(&mut v, 0.975)) };
    let mut up = npu.clone(); up.sort();
    let mut o = format!("generator: test matches {} (with data {}), units {}, params/unit mean {:.0} median {}\n", nt, live.len(), npu.len(), npu.iter().sum::<usize>() as f64 / npu.len().max(1) as f64, up.get(up.len() / 2).copied().unwrap_or(0));
    o += "cond: own/teammate/global; [95% CI over matches, 1000 bootstrap]; diff = own - teammate\n";
    let mut dci = vec![];
    for (m, nm) in names.iter().enumerate() {
        o += &format!("{nm}:");
        for (c, cn) in ["own", "mate", "glob"].iter().enumerate() { let (lo, hi) = ci(&|r| stat(c, r, m)); o += &format!("  {cn} {:.3} [{:.3},{:.3}]", stat(c, &live, m), lo, hi); }
        let (lo, hi) = ci(&|r| stat(0, r, m) - stat(1, r, m)); o += &format!("  diff {:.3} [{:.3},{:.3}]\n", stat(0, &live, m) - stat(1, &live, m), lo, hi); dci.push((lo, hi));
    }
    let done = dci[0].1 < 0.0 && dci[5].0 > 0.0; let done_ml = dci[0].1 < 0.0 && dci[4].0 > 0.0;
    o += &format!("DONE (E1 whole diff CI<0 and E2 any-of-17 match diff CI>0): {done}; with ML match instead: {done_ml}\n");
    o += "Ablation (own with one component set to global); share of own->global gap lost = (abl-own)/(glob-own)\n";
    for (i, cn) in ["route", "path", "timing", "holds", "modes"].iter().enumerate() {
        let sh = |m: usize| (stat(3 + i, &live, m) - stat(0, &live, m)) / (stat(2, &live, m) - stat(0, &live, m));
        o += &format!("  {cn}: E1whole {:.3} (abl {:.1}) ; E2 any-match {:.3} (abl {:.3}) ; ML match {:.3}\n", sh(0), stat(3 + i, &live, 0), sh(5), stat(3 + i, &live, 5), sh(4));
    }
    let (f, ow, mw) = (stat(8, &live, 0), stat(0, &live, 0), stat(1, &live, 0)); let (lo, hi) = ci(&|r| stat(8, r, 0) - stat(1, r, 0));
    o += &format!("\n== FIXED theta (gate>=1, A={fa} by CV, shrink toward teammate) ==\n");
    for (m, nm) in names.iter().enumerate() { o += &format!("{nm}: fixed {:.3}  own {:.3}  mate {:.3}  glob {:.3}\n", stat(8, &live, m), stat(0, &live, m), stat(1, &live, m), stat(2, &live, m)); }
    o += &format!("fixed-mate E1 whole {:.1} [{lo:.1},{hi:.1}]; recreation vs generator mate/own = {:.1}%\n", f - mw, 100.0 * (f - mw) / (ow - mw));
    o += &format!("recreation vs real-pool (mate 1312.4, own 1004.7, whole rand) = {:.1}%\n", 100.0 * (f - 1312.4) / (1004.7 - 1312.4));
    o += &format!("\n== RUN3: fixed procedure (gate>=1, A={fb} by CV, shrink toward GLOBAL), fitted on own / teammate / global train rounds ==\n");
    for (m, nm) in [(3, "E2 ML-route whole xy median"), (7, "E2 ML-route 10s xy median"), (4, "E2 ML place match"), (6, "E2 timing err first 3 places (ticks)")] {
        let (lo, hi) = ci(&|r| stat(9, r, m) - stat(10, r, m));
        o += &format!("{nm}: th_own {:.3}  th_mate {:.3}  th_glob {:.3}  own-mate {:.3} [{lo:.3},{hi:.3}]\n", stat(9, &live, m), stat(10, &live, m), stat(11, &live, m), stat(9, &live, m) - stat(10, &live, m));
    }
    { let (lo, hi) = ci(&|r| stat(9, r, 0) - stat(10, r, 0)); o += &format!("E1 whole: th_own {:.3} th_mate {:.3} th_glob {:.3} own-mate {:.3} [{lo:.3},{hi:.3}]\n", stat(9, &live, 0), stat(10, &live, 0), stat(11, &live, 0), stat(9, &live, 0) - stat(10, &live, 0)); }
    o += &format!("recreation (th_mate - th_own)/(mate pool 1312.4 - own pool 1004.7), whole rand: ML-route {:.1}%  E1 whole {:.1}%\n", 100.0 * (stat(10, &live, 3) - stat(9, &live, 3)) / (1312.4 - 1004.7), 100.0 * (stat(10, &live, 0) - stat(9, &live, 0)) / (1312.4 - 1004.7));
        o += "\n== RUN4: context (buy proxy x teammates' first-site), A by CV, gate>=1; th_own+ctx / th_own / th_mate+ctx / ctx-only global ==\n";
    for (m, nm) in [(3, "E2 ML-route whole xy median"), (7, "E2 ML-route 10s xy median"), (4, "E2 ML place match")] {
        let d = |a: usize, b: usize| { let (lo, hi) = ci(&|r| stat(a, r, m) - stat(b, r, m)); format!("{:.3} [{lo:.3},{hi:.3}]", stat(a, &live, m) - stat(b, &live, m)) };
        o += &format!("{nm}: own+ctx {:.3} own {:.3} mate+ctx {:.3} ctx-glob {:.3} glob {:.3} | own+ctx-own {} | own+ctx-mate+ctx {} | own+ctx-ctxglob {}\n", stat(12, &live, m), stat(9, &live, m), stat(13, &live, m), stat(14, &live, m), stat(11, &live, m), d(12, 9), d(12, 13), d(12, 14));
    }
    o += &format!("ctx-glob vs glob: {} ML-route whole\n", { let (lo, hi) = ci(&|r| stat(14, r, 3) - stat(11, r, 3)); format!("{:.1} [{lo:.1},{hi:.1}]", stat(14, &live, 3) - stat(11, &live, 3)) });
    o += "\n== RUN6 E3: profile -> ML route+timing -> waypoints -> Follower2 on walls-off grid; median per-round mean xy err, th_own vs th_mate ==\n";
    for (m, nm) in [(8, "E3 whole"), (9, "E3 10s")] { let (lo, hi) = ci(&|r| stat(9, r, m) - stat(10, r, m)); let c1 = ci(&|r| stat(9, r, m)); let c2 = ci(&|r| stat(10, r, m));
        o += &format!("{nm}: own {:.1} [{:.1},{:.1}] mate {:.1} [{:.1},{:.1}] diff {:.1} [{lo:.1},{hi:.1}]\n", stat(9, &live, m), c1.0, c1.1, stat(10, &live, m), c2.0, c2.1, stat(9, &live, m) - stat(10, &live, m)); }
    { let mut cn = vec![0usize; NC]; for r in &tr_all { cn[r.ctx] += 1; } o += &format!("ctx bucket train-round counts (nonzero): {:?}\n", cn.iter().enumerate().filter(|x| *x.1 > 0).collect::<Vec<_>>()); }
    { let d: Vec<f64> = (0..nt).flat_map(|t| by[9][t].iter().map(|r| (r[8] - r[3]).abs())).filter(|x| x.is_finite()).collect(); o += &format!("E3 sanity: grid cells {}, mean |E3 whole - E2 whole| per round {:.3} over {} rounds (block=false, so grid changes only ground/visibility, not walls)\n", gfl.cells.len(), d.iter().sum::<f64>() / d.len().max(1) as f64, d.len()); }
    let lr: Vec<Vec<usize>> = reps.clone(); o += &diag(&rds, &tests, &g, np, &lr);
    print!("{o}"); std::fs::write(format!("{dir}/../../generator_result.txt"), &o).ok();
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fit_synthetic() {
        let rows: Vec<Row> = (0..200u32).map(|t| Row { tick: t, pid: 0, rnd: 0, team: 2, place: 1 + (t / 50).min(3) as u8, flags: 1, wid: 1, duck: 0.0, p: [t as f64 * 3.0, 0.0, 0.0], v: [192.0, 0.0, 0.0], yaw: 0.0 }).collect();
        let rd = mk(&rows, false).unwrap();
        assert_eq!(rd.route, vec![1, 2, 3, 4]); assert_eq!(rd.enter, vec![0, 50, 100, 150]); assert_eq!(rd.leave, 3);
        let th = fit(&[&rd]);
        assert_eq!(th.transit[&(1, 2)].0, 47.0); assert_eq!(th.cnt[&(0, 1)], 1.0);
        let pt = th.path[&(1, 2)].0; assert!(pt[0] < pt[14] && (pt[14] - 150.0).abs() < 1e-6, "{pt:?}");
        let ge = Gen { o: &th, g: &th, ab: [false; 5], np: 6, a: A, gate: 2, mt: None }; assert_eq!(ge.ml(), vec![1, 2, 3, 4]);
        assert!(ge.plan(&rd.route, rows[0].p).0.len() > 20);
    }
    #[test]
    fn ctx_changes_prediction() {
        let mk1 = |ctx: usize, b: u8| { let rows: Vec<Row> = (0..200u32).map(|t| Row { tick: t, pid: 0, rnd: 0, team: 2, place: if t < 50 { 1 } else { b }, flags: 1, wid: 1, duck: 0.0, p: [t as f64 * 3.0, 0.0, 0.0], v: [192.0, 0.0, 0.0], yaw: 0.0 }).collect(); let mut r = mk(&rows, false).unwrap(); r.ctx = ctx; r };
        let rds: Vec<Rd> = (0..400).map(|i| mk1(i % 2, if i % 2 == 0 { 2 } else { 3 })).collect(); let rf: Vec<&Rd> = rds.iter().collect();
        let g = fit(&rf); let (c0, c1) = (fit_ctx(&rf, &g, 0), fit_ctx(&rf, &g, 1));
        let p = |t: &Th| Gen { o: t, g: &g, ab: [false; 5], np: 6, a: 2.0, gate: 1, mt: None }.next(&[1]).iter().find(|x| x.0 == 2).unwrap().1;
        assert!(p(&c0) > 0.6 && p(&c1) < 0.4, "{} {}", p(&c0), p(&c1));
    }
}
