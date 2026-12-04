//! Parametric plans, CEM best response, Nash solver for double oracle. Plan vectors live in [0,1]^6.
//! Driven by `act_t` / `act_c` below (mirrors policy::act, parameterised) so no hook in policy.rs/sim.rs is needed.
use crate::combat::Combat;
use crate::map::Map;
use crate::policy::{self, Plan};
use crate::sim::*;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub const D: usize = 6;
pub fn q(v: f64, n: usize) -> usize { ((v.clamp(0.0, 1.0) * n as f64) as usize).min(n - 1) }
fn qc(i: usize, n: usize) -> f64 { (i as f64 + 0.5) / n as f64 }
fn tick16(v: f64, max: f64) -> u32 { ((v.clamp(0.0, 1.0) * max / 16.0).round() as u32) * 16 }

/// T plan: site (0=A,1=B,2=random), players to main site, execute tick, group-wait threshold, fake duration, post-plant spread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TP { pub site: u8, pub n_main: usize, pub start: u32, pub wait: usize, pub fake: u32, pub spread: f64 }
impl TP {
    pub fn decode(v: &[f64]) -> TP { TP { site: q(v[0], 3) as u8, n_main: 1 + q(v[1], 5), start: tick16(v[2], 1600.0), wait: 1 + q(v[3], 5), fake: tick16(v[4], 1600.0), spread: v[5].clamp(0.0, 1.0) } }
    pub fn encode(&self) -> [f64; D] { [qc(self.site as usize, 3), qc(self.n_main - 1, 5), self.start as f64 / 1600.0, qc(self.wait - 1, 5), self.fake as f64 / 1600.0, self.spread] }
}
/// CT plan: anchors on A (rest on B), push?, push tick, rotate sighting count, rotate delay, retake grouping wait.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CP { pub a_cnt: usize, pub push: bool, pub push_tick: u32, pub rot_cnt: usize, pub rot_delay: u32, pub retake: u32 }
impl CP {
    pub fn decode(v: &[f64]) -> CP { CP { a_cnt: q(v[0], 6), push: v[1] > 0.5, push_tick: tick16(v[2], 800.0), rot_cnt: 1 + q(v[3], 4), rot_delay: tick16(v[4], 320.0), retake: tick16(v[5], 400.0) } }
    pub fn encode(&self) -> [f64; D] { [qc(self.a_cnt, 6), if self.push { 0.75 } else { 0.25 }, self.push_tick as f64 / 800.0, qc(self.rot_cnt - 1, 4), self.rot_delay as f64 / 320.0, self.retake as f64 / 400.0] }
}

#[derive(Clone, Copy, Debug)]
pub enum Pl { Scr(Plan), T(TP) }
/// Adaptive T: plays pop[pre] until the T team has seen a CT, then pop[tab[bucket]] (bucket = observed CT setup).
#[derive(Clone, Copy, Debug)]
pub struct AdP { pub pop: [Pl; 16], pub pre: usize, pub tab: [usize; 6] }
#[derive(Clone, Copy, Debug)]
pub struct AdM { pub pop: [Pl; 16], pub pre: [f32; 16], pub mix: [[f32; 16]; 6] }
#[derive(Clone, Copy, Debug)]
pub enum Strat { Scr(Plan), T(TP), C(CP), Ad(AdP), AdM(AdM) }
pub fn pop16(ts: &[Strat]) -> [Pl; 16] {
    let mut pop = [Pl::Scr(Plan::Default); 16];
    for (i, t) in ts.iter().take(16).enumerate() { pop[i] = match t { Strat::Scr(p) => Pl::Scr(*p), Strat::T(p) => Pl::T(*p), _ => panic!("T plans only") }; }
    pop
}
fn pick(w: &[f32], u: f32) -> usize { let tot: f32 = w.iter().sum(); let mut a = 0.0; for (i, x) in w.iter().enumerate() { a += *x; if u * tot < a { return i; } } w.len() - 1 }
/// AdM draws its pre-contact plan and one continuation per bucket from the rollout seed (a mixed strategy per bucket).
fn resolve(t: &Strat, seed: u64) -> Strat {
    if let Strat::AdM(m) = t {
        let mut r = Rng::new(seed ^ 0x9e37_79b9); let pre = pick(&m.pre, r.f()); let mut tab = [0; 6];
        for b in 0..6 { tab[b] = pick(&m.mix[b], r.f()); }
        Strat::Ad(AdP { pop: m.pop, pre, tab })
    } else { *t }
}
/// Bucket of last-seen CTs: heavier site (A/B/even) x any CT seen off-site (push). None before first contact.
pub fn obs(s: &Sim) -> Option<usize> {
    let (mut a, mut b, mut o, mut n) = (0, 0, 0, 0);
    for &(x, y, t) in s.mem[T].iter() {
        if t == 0 { continue; }
        n += 1;
        match s.map.idx_of(x, y).map(|c| s.map.site[c]) { Some(1) => a += 1, Some(2) => b += 1, _ => o += 1 }
    }
    if n == 0 { return None; }
    Some((if a > b { 0 } else if b > a { 1 } else { 2 }) * 2 + (o > 0) as usize)
}
impl Strat {
    pub fn adaptive(ts: &[Strat], pre: usize, tab: [usize; 6]) -> Strat {
        let mut pop = [Pl::Scr(Plan::Default); 16];
        for (i, t) in ts.iter().take(16).enumerate() { pop[i] = match t { Strat::Scr(p) => Pl::Scr(*p), Strat::T(p) => Pl::T(*p), _ => panic!("T plans only") }; }
        Strat::Ad(AdP { pop, pre, tab })
    }
}
impl Strat {
    pub fn act(&self, s: &Sim, i: usize) -> Action { match self { Strat::Scr(p) => policy::act(s, *p, i), Strat::T(p) => act_t(s, p, i), Strat::C(p) => act_c(s, p, i),
        Strat::AdM(_) => panic!("resolve first"),
        Strat::Ad(a) => match a.pop[obs(s).map_or(a.pre, |b| a.tab[b])] { Pl::Scr(p) => policy::act(s, p, i), Pl::T(p) => act_t(s, &p, i) } } }
    pub fn name(&self) -> String { match self {
        Strat::Ad(_) => "Adaptive".into(), Strat::AdM(_) => "AdaptiveMix".into(), Strat::Scr(p) => format!("{p:?}"), Strat::T(p) => format!("T[{}{} n{} go{} w{} fk{} sp{:.1}]", ["A", "B", "?"][p.site as usize], "", p.n_main, p.start, p.wait, p.fake, p.spread),
        Strat::C(p) => format!("C[a{} {} pt{} rc{} rd{} rt{}]", p.a_cnt, if p.push { "push" } else { "hold" }, p.push_tick, p.rot_cnt, p.rot_delay, p.retake) } }
}

fn go(s: &Sim, c: usize, walk: bool) -> Action { Action::Move { x: (c % s.map.w) as u16, y: (c / s.map.w) as u16, walk } }

pub fn act_t(s: &Sim, tp: &TP, i: usize) -> Action {
    let p = &s.p[i];
    if !p.alive { return Action::None; }
    let m = &s.map;
    let me = s.cell_xy(i).unwrap_or(0);
    let k = i % 5;
    let face = |t: (f32, f32)| Action::Hold((t.1 - p.y).atan2(t.0 - p.x));
    let at = |c: usize| { let q = m.center(c); (q.0 - p.x).abs() < 20.0 && (q.1 - p.y).abs() < 20.0 };
    let main = if tp.site == 2 { s.t_site as usize } else { tp.site as usize };
    if let Bomb::Planted { site: ps, x: bx, y: by, .. } = s.bomb {
        let si = (ps as usize).saturating_sub(1).min(1);
        let mut cs: Vec<usize> = m.site_front[si].iter().copied().filter(|&c| s.los(m.center(c), (bx, by))).collect();
        if cs.is_empty() { cs.push(m.site_goal[si]); }
        let c = cs[((k as f64 * tp.spread * cs.len() as f64 / 5.0) as usize) % cs.len()];
        return if at(c) { face((bx, by)) } else { go(s, c, false) };
    }
    if let Bomb::Dropped(bx, by) = s.bomb {
        let near = (0..5).filter(|&j| s.p[j].alive).min_by(|&a, &b| { let d = |j: usize| (s.p[j].x - bx).powi(2) + (s.p[j].y - by).powi(2); d(a).partial_cmp(&d(b)).unwrap() }).unwrap_or(0);
        if let Some(c) = m.idx_of(bx, by) { if k == near { return go(s, c, false); } }
    }
    let stage = m.waypoint[k % 2];
    if s.tick < tp.start { return if at(stage) { face(m.ct_center) } else { go(s, stage, true) }; }
    if s.tick < tp.start + 320 {
        let near = (0..5).filter(|&j| s.p[j].alive && { let q = m.center(m.waypoint[j % 2]); (q.0 - s.p[j].x).abs() < 120.0 && (q.1 - s.p[j].y).abs() < 120.0 }).count();
        let (qx, qy) = m.center(stage); let left = s.real.is_some() && ((qx - s.p[i].x).abs() > 120.0 || (qy - s.p[i].y).abs() > 120.0) && !at(stage); // real only: grid test pins the wait
        if !left && near < tp.wait.min(s.alive_count(T)) { return if at(stage) { face(m.ct_center) } else { go(s, stage, true) }; }
    }
    let t = s.tick - tp.start;
    let carrier = s.bomb == Bomb::Carried(i);
    let site = if carrier || k < tp.n_main || t >= tp.fake { main } else { 1 - main };
    if carrier { let g = m.site_goal[site]; return if m.site[me] != 0 { Action::Plant } else { go(s, g, false) }; }
    if site == main {
        if k == 1 && (96..112).contains(&t) { let g = m.site_goal[site]; return Action::Smoke((g % m.w) as u16, (g / m.w) as u16); }
        if k == 2 && (150..166).contains(&t) { let g = m.site_goal[site]; return Action::Flash((g % m.w) as u16, (g / m.w) as u16); }
    }
    let fr = &m.site_front[site];
    let c = fr[k % fr.len()];
    if at(c) { face(m.ct_center) } else { go(s, c, false) }
}

pub fn act_c(s: &Sim, cp: &CP, i: usize) -> Action {
    let p = &s.p[i];
    if !p.alive { return Action::None; }
    let m = &s.map;
    let k = i % 5;
    let face = |t: (f32, f32)| Action::Hold((t.1 - p.y).atan2(t.0 - p.x));
    let at = |c: usize| { let q = m.center(c); (q.0 - p.x).abs() < 20.0 && (q.1 - p.y).abs() < 20.0 };
    if let Bomb::Planted { x, y, at: boom, .. } = s.bomb {
        let (nt, nc) = (s.alive_count(T), s.alive_count(CT));
        let stage = |wait: bool| { let c = m.nearest_walkable(m.ct_center); let _ = wait; if at(c) { face(m.t_center) } else { go(s, c, true) } };
        if p.prog == 0 && (nc < nt || s.tick + 160 > boom) { return stage(false); }
        if p.prog == 0 && s.tick < (boom - FUSE_TICKS) + cp.retake { return stage(true); }
        if let Some(c) = m.idx_of(x, y) {
            let d = ((x - p.x).powi(2) + (y - p.y).powi(2)).sqrt();
            return if d <= 60.0 { Action::Defuse } else { go(s, c, false) };
        }
    }
    if cp.push && k < 2 && s.tick < cp.push_tick {
        let q = m.center(m.waypoint[k % 2]);
        let c = m.nearest_walkable((q.0 * 0.65 + m.ct_center.0 * 0.35, q.1 * 0.65 + m.ct_center.1 * 0.35));
        return if at(c) { face(m.t_center) } else { go(s, c, false) };
    }
    let mut site = if k < cp.a_cnt { 0 } else { 1 };
    let mut cnt = [0usize; 3];
    for &(x, y, t) in s.mem[CT].iter() {
        if t == 0 || s.tick < t + cp.rot_delay { continue; }
        if let Some(c) = m.idx_of(x, y) { cnt[m.site[c] as usize] += 1; }
    }
    let best = if cnt[1] >= cnt[2] { 0 } else { 1 };
    if cnt[best + 1] >= cp.rot_cnt { site = best; }
    let fr = &m.site_front[site];
    let c = fr[(k / 2) % fr.len()];
    if at(c) { face(m.t_center) } else { go(s, c, true) }
}

/// One round from a fresh match state; true if T wins.
pub fn rollout(s: &mut Sim, t: &Strat, c: &Strat, seed: u64) -> bool { rollout_b(s, t, c, seed).0 }
/// Also returns the final observation bucket of the T side (None = never saw a CT).
pub fn rollout_b(s: &mut Sim, t: &Strat, c: &Strat, seed: u64) -> (bool, Option<usize>) {
    let t = &resolve(t, seed);
    s.rng = Rng::new(seed); s.match_over = true; s.next_round();
    let mut a = [Action::None; 10];
    while !s.done {
        for i in 0..10 { a[i] = if s.tick % 8 == 0 { if i < 5 { t.act(s, i) } else { c.act(s, i) } } else { Action::None }; }
        s.step(&a, 1);
        if s.tick > ROUND_TICKS + FUSE_TICKS + 2000 { break; }
    }
    (s.winner == Some(T), obs(s))
}

#[derive(Clone)]
pub struct Paths { pub grid: String, pub combat: String }
pub fn new_sim(p: &Paths) -> Sim { Sim::new(Rc::new(Map::load(&p.grid).expect("grid")), Rc::new(Combat::load(&p.combat).expect("combat")), 0) }

/// Run f(sim, 0..n) over `threads` workers (each owns its Sim: Rc is not Send).
pub fn par_map<R: Send, F: Fn(&mut Sim, usize) -> R + Sync>(p: &Paths, threads: usize, n: usize, f: &F) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let mut out: Vec<(usize, R)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads.max(1)).map(|_| sc.spawn(|| {
            let mut s = new_sim(p); let mut v = vec![];
            loop { let i = next.fetch_add(1, Ordering::Relaxed); if i >= n { break; } v.push((i, f(&mut s, i))); }
            v
        })).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

/// T win rate of t vs a mixed opponent over n rollouts with common seeds (opponent picked by stratified inverse CDF).
pub fn mix_eval(s: &mut Sim, t_side: bool, me: &Strat, opp: &[(Strat, f64)], n: usize, seed0: u64) -> f64 {
    let tot: f64 = opp.iter().map(|o| o.1).sum();
    let mut w = 0.0;
    for r in 0..n {
        let u = (r as f64 + 0.5) / n as f64 * tot; let mut acc = 0.0; let mut o = &opp[opp.len() - 1].0;
        for (st, wt) in opp { acc += wt; if u < acc { o = st; break; } }
        let tw = if t_side { rollout(s, me, o, seed0 + r as u64) } else { rollout(s, o, me, seed0 + r as u64) };
        if tw == t_side { w += 1.0; }
    }
    w / n as f64
}

/// Cross-entropy method maximising eval(batch) over [0,1]^dim. Returns best sample seen and its fitness.
pub fn cem(dim: usize, samples: usize, iters: usize, seed: u64, deadline: Option<Instant>, eval: &dyn Fn(&[Vec<f64>]) -> Vec<f64>) -> (Vec<f64>, f64) {
    let mut rng = Rng::new(seed);
    let (mut mu, mut sd) = (vec![0.5; dim], vec![0.3; dim]);
    let mut best = (mu.clone(), f64::MIN);
    let ne = (samples / 6).max(2);
    for _ in 0..iters {
        let xs: Vec<Vec<f64>> = (0..samples).map(|_| (0..dim).map(|d| (mu[d] + sd[d] * rng.norm() as f64).clamp(0.0, 1.0)).collect()).collect();
        let fs = eval(&xs);
        let mut idx: Vec<usize> = (0..samples).collect();
        idx.sort_by(|&a, &b| fs[b].partial_cmp(&fs[a]).unwrap());
        if fs[idx[0]] > best.1 { best = (xs[idx[0]].clone(), fs[idx[0]]); }
        for d in 0..dim {
            let m: f64 = idx[..ne].iter().map(|&j| xs[j][d]).sum::<f64>() / ne as f64;
            let v: f64 = idx[..ne].iter().map(|&j| (xs[j][d] - m).powi(2)).sum::<f64>() / ne as f64;
            mu[d] = 0.3 * mu[d] + 0.7 * m; sd[d] = (0.3 * sd[d] + 0.7 * v.sqrt()).max(0.03);
        }
        if deadline.map_or(false, |d| Instant::now() > d) { break; }
    }
    best
}

/// Zero-sum matrix game (row maximises). Regret matching+ with linear averaging. Returns (row mix, col mix, value).
pub fn nash(m: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>, f64) {
    let (r, c) = (m.len(), m[0].len());
    let (mut qx, mut qy) = (vec![0.0; r], vec![0.0; c]);
    let (mut ax, mut ay) = (vec![0.0; r], vec![0.0; c]);
    let norm = |q: &[f64]| { let s: f64 = q.iter().sum(); if s > 1e-12 { q.iter().map(|v| v / s).collect::<Vec<_>>() } else { vec![1.0 / q.len() as f64; q.len()] } };
    for t in 1..=40000 {
        let (x, y) = (norm(&qx), norm(&qy));
        let u: Vec<f64> = (0..r).map(|i| (0..c).map(|j| m[i][j] * y[j]).sum()).collect();
        let w: Vec<f64> = (0..c).map(|j| (0..r).map(|i| m[i][j] * x[i]).sum()).collect();
        let v: f64 = (0..r).map(|i| x[i] * u[i]).sum();
        for i in 0..r { qx[i] = (qx[i] + u[i] - v).max(0.0); ax[i] += t as f64 * x[i]; }
        for j in 0..c { qy[j] = (qy[j] + v - w[j]).max(0.0); ay[j] += t as f64 * y[j]; }
    }
    let (x, y) = (norm(&ax), norm(&ay));
    let v = (0..r).map(|i| (0..c).map(|j| x[i] * m[i][j] * y[j]).sum::<f64>()).sum();
    (x, y, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn nash_rps() {
        let m = vec![vec![0., -1., 1.], vec![1., 0., -1.], vec![-1., 1., 0.]];
        let (x, y, v) = nash(&m);
        for p in x.iter().chain(y.iter()) { assert!((p - 1.0 / 3.0).abs() < 0.02, "{x:?} {y:?}"); }
        assert!(v.abs() < 0.02);
    }
    #[test] fn cem_toy() {
        let f = |xs: &[Vec<f64>]| xs.iter().map(|x| -x.iter().map(|v| (v - 0.8).powi(2)).sum::<f64>()).collect::<Vec<_>>();
        let start = f(&[vec![0.5; 4]])[0];
        let (b, fit) = cem(4, 64, 8, 3, None, &f);
        assert!(fit > start && fit > -0.05, "{b:?} {fit}");
    }
    #[test] fn vector_roundtrip() {
        let v = [0.9, 0.3, 0.41, 0.77, 0.12, 0.55];
        let t = TP::decode(&v); assert_eq!(TP::decode(&t.encode()), t);
        let c = CP::decode(&v); assert_eq!(CP::decode(&c.encode()), c);
    }
    #[test] fn vector_plans_finish_a_round() {
        let d = env!("CARGO_MANIFEST_DIR");
        let p = Paths { grid: format!("{d}/stubs/dust2_grid.json"), combat: format!("{d}/stubs/combat.json") };
        let mut s = new_sim(&p);
        let (t, c) = (Strat::T(TP::decode(&[0.1, 0.5, 0.3, 0.5, 0.2, 0.5])), Strat::C(CP::decode(&[0.5, 0.9, 0.3, 0.3, 0.2, 0.3])));
        rollout(&mut s, &t, &c, 1); assert!(s.winner.is_some());
        let ad = Strat::adaptive(&[Strat::Scr(Plan::RushA), t], 0, [1; 6]);
        rollout(&mut s, &ad, &c, 2); assert!(s.winner.is_some());
    }
}
