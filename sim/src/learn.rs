//! Self-play league for macro team strategy. Net: F -> H tanh -> NA softmax, hand backprop, Adam, REINFORCE + EMA baseline.
use crate::map::Map;
use crate::policy::*;
use crate::sim::*;
use crate::combat::Combat;
use std::rc::Rc;
use std::time::Instant;

pub const F: usize = 38;
pub const H: usize = 64;
pub const NA: usize = 15; // 0-5 zone targets, 6 hold, 7/8 smoke A/B goal, 9/10 flash A/B goal, 11.. commit to scripted plan (T: rush_a, rush_b, default; CT: hold, stack_a, stack_b, deep)
const NW: usize = H * F + H + NA * H + NA;

#[derive(Clone)]
pub struct Net { pub w: Vec<f64> }
impl Net {
    pub fn new(rng: &mut Rng) -> Net {
        let mut w = vec![0.0; NW];
        for i in 0..H * F { w[i] = rng.norm() as f64 * 0.3; }
        for i in 0..NA * H { w[H * F + H + i] = rng.norm() as f64 * 0.1; }
        Net { w }
    }
    /// Warm start: bias action `a` to ~0.995 team-level probability (e^8 vs 14 others) so the agent starts at that scripted plan's strength.
    pub fn warm(self, a: usize) -> Net { self.warm_bias(a, 8.0) }
    pub fn warm_bias(mut self, a: usize, bias: f64) -> Net { self.w[H * F + H + NA * H + a] = bias; self }
    /// writes hidden activations and softmax probabilities
    pub fn forward(&self, x: &[f32; F], h: &mut [f64; H], p: &mut [f64; NA]) {
        let (w1, rest) = self.w.split_at(H * F); let (b1, rest) = rest.split_at(H); let (w2, b2) = rest.split_at(NA * H);
        for j in 0..H { let mut a = b1[j]; for k in 0..F { a += w1[j * F + k] * x[k] as f64; } h[j] = a.tanh(); }
        let mut mx = f64::MIN;
        for i in 0..NA { let mut a = b2[i]; for j in 0..H { a += w2[i * H + j] * h[j]; } p[i] = a; mx = mx.max(a); }
        let mut s = 0.0; for i in 0..NA { p[i] = (p[i] - mx).exp(); s += p[i]; } for i in 0..NA { p[i] /= s; }
    }
    pub fn logp(&self, x: &[f32; F], a: usize) -> f64 { let (mut h, mut p) = ([0.0; H], [0.0; NA]); self.forward(x, &mut h, &mut p); p[a].ln() }
    /// g += coef * d logp(a) + ent * d Entropy (ascent direction)
    pub fn backward(&self, x: &[f32; F], a: usize, coef: f64, ent: f64, g: &mut [f64]) {
        let (mut h, mut p) = ([0.0; H], [0.0; NA]); self.forward(x, &mut h, &mut p);
        let he: f64 = -p.iter().map(|&q| q * q.max(1e-12).ln()).sum::<f64>();
        let mut dz = [0.0; NA];
        for i in 0..NA { dz[i] = coef * ((i == a) as u8 as f64 - p[i]) + ent * (-p[i] * (p[i].max(1e-12).ln() + he)); }
        let (o1, o2, o3) = (H * F, H * F + H, H * F + H + NA * H);
        let mut dh = [0.0; H];
        for i in 0..NA { g[o3 + i] += dz[i]; for j in 0..H { g[o2 + i * H + j] += dz[i] * h[j]; dh[j] += dz[i] * self.w[o2 + i * H + j]; } }
        for j in 0..H { let da = dh[j] * (1.0 - h[j] * h[j]); g[o1 + j] += da; for k in 0..F { g[j * F + k] += da * x[k] as f64; } }
    }
}
#[derive(Clone)]
pub struct Opt { m: Vec<f64>, v: Vec<f64>, t: i32 }
impl Opt {
    fn new() -> Opt { Opt { m: vec![0.0; NW], v: vec![0.0; NW], t: 0 } }
    fn step(&mut self, net: &mut Net, g: &[f64], lr: f64) {
        self.t += 1; let (b1, b2) = (0.9f64, 0.999f64);
        for i in 0..NW {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i]; self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            net.w[i] += lr * (self.m[i] / (1.0 - b1.powi(self.t))) / ((self.v[i] / (1.0 - b2.powi(self.t))).sqrt() + 1e-8);
        }
    }
}

pub enum Ctrl<'a> { Plan(Plan), Net(&'a Net) }

fn features(s: &Sim, i: usize, used: &[[f32; 2]; 2]) -> [f32; F] {
    let side = i / 5; let m = &s.map; let mut x = [0f32; F];
    x[0] = s.alive_count(T) as f32 / 5.0; x[1] = s.alive_count(CT) as f32 / 5.0; x[2] = s.tick as f32 / ROUND_TICKS as f32;
    match s.bomb { Bomb::Carried(_) => x[3] = 1.0, Bomb::Dropped(..) => x[4] = 1.0, Bomb::Planted { site, .. } => { x[5] = 1.0; x[6] = (site == 1) as u8 as f32; } }
    for &(ex, ey, t) in s.mem[side].iter() {
        if t == 0 { continue; }
        let z = m.idx_of(ex, ey).map(|c| m.site[c] as usize).unwrap_or(0);
        if s.tick < t + 80 { x[[9, 7, 8][z]] += 0.2; } else if z != 0 { x[9 + z] += 0.2; }
    }
    x[12] = s.p[side * 5..side * 5 + 5].iter().map(|p| p.money).sum::<i32>() as f32 / 5.0 / 16000.0;
    x[13] = s.p[i].hp as f32 / 100.0; x[14] = s.p[i].smokes as f32; x[15] = s.p[i].flashes as f32 / 2.0;
    x[16] = (s.bomb == Bomb::Carried(i)) as u8 as f32;
    let z = s.cell_xy(i).map(|c| m.site[c] as usize).unwrap_or(0); x[17 + z.min(2)] = 1.0;
    x[20 + i % 5] = 1.0; x[25] = 1.0;
    // fog-of-war memory: freshest sighting age per zone, mean last-seen position, sighting count
    let (mut age, mut sx, mut sy, mut n) = ([1.0f32; 3], 0f32, 0f32, 0f32);
    for &(ex, ey, t) in s.mem[side].iter() {
        if t == 0 { continue; }
        let c = match m.idx_of(ex, ey) { Some(c) => c, None => continue };
        let z = m.site[c] as usize; let a = ((s.tick.saturating_sub(t)) as f32 / 640.0).min(1.0);
        age[z.min(2)] = age[z.min(2)].min(a); sx += (c % m.w) as f32 / m.w as f32; sy += (c / m.w) as f32 / m.h as f32; n += 1.0;
    }
    x[26] = 1.0 - age[0]; x[27] = 1.0 - age[1]; x[28] = 1.0 - age[2];
    if n > 0.0 { x[29] = sx / n; x[30] = sy / n; } x[31] = n / 5.0;
    // utility spent so far this round: own then enemy (smokes, flashes)
    x[32] = used[side][0] / 5.0; x[33] = used[side][1] / 10.0; x[34] = used[1 - side][0] / 5.0; x[35] = used[1 - side][1] / 10.0;
    x[36] = s.p[side * 5..side * 5 + 5].iter().map(|p| p.hp.max(0)).sum::<i32>() as f32 / 500.0;
    x[37] = s.p[(1 - side) * 5..(1 - side) * 5 + 5].iter().map(|p| p.hp.max(0)).sum::<i32>() as f32 / 500.0;
    x
}

static MASK_CT_UTIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn mask_ct_util(on: bool) { MASK_CT_UTIL.store(on, std::sync::atomic::Ordering::Relaxed); }

/// Returns (action, overridden): overridden decisions ignore the sampled action and must not be credited.
fn macro_action(s: &Sim, i: usize, a: usize) -> (Action, bool) {
    let m = &s.map; let p = &s.p[i]; let k = i % 5; let side = i / 5;
    let me = s.cell_xy(i).unwrap_or(0);
    if let Bomb::Planted { .. } = s.bomb { return (act(s, Plan::RushA, i), true); }
    if side == T {
        if let Bomb::Dropped(bx, by) = s.bomb {
            let near = (0..5).filter(|&j| s.p[j].alive).min_by(|&a, &b| { let d = |j: usize| (s.p[j].x - bx).powi(2) + (s.p[j].y - by).powi(2); d(a).partial_cmp(&d(b)).unwrap() }).unwrap_or(0);
            if near == i { return (act(s, Plan::RushA, i), true); }
        }
        if s.bomb == Bomb::Carried(i) && m.site[me] != 0 { return (Action::Plant, true); }
    }
    let a = if side == CT && (7..=10).contains(&a) && MASK_CT_UTIL.load(std::sync::atomic::Ordering::Relaxed) { 6 } else { a };
    let enemy = if side == T { m.ct_center } else { m.t_center };
    let face = Action::Hold((enemy.1 - p.y).atan2(enemy.0 - p.x));
    let goal = |z: usize| { let g = m.site_goal[z]; ((g % m.w) as u16, (g / m.w) as u16) };
    let cell = match a {
        0 | 1 => { let f = &m.site_front[a]; f[k % f.len()] }
        2 | 3 => m.waypoint[a - 2], 4 | 5 => m.site_goal[a - 4],
        7 | 8 => return (if p.smokes > 0 { let g = goal(a - 7); Action::Smoke(g.0, g.1) } else { face }, false),
        9 | 10 => return (if p.flashes > 0 { let g = goal(a - 9); Action::Flash(g.0, g.1) } else { face }, false),
        _ => return (face, false),
    };
    let q = m.center(cell);
    (if (q.0 - p.x).abs() < 20.0 && (q.1 - p.y).abs() < 20.0 { face } else { Action::Move { x: (cell % m.w) as u16, y: (cell / m.w) as u16, walk: false } }, false)
}

fn sample(p: &[f64; NA], n: usize, rng: &mut Rng) -> usize {
    let r = rng.f() as f64 * p[..n].iter().sum::<f64>(); let mut c = 0.0;
    for j in 0..n { c += p[j]; if r < c { return j; } }
    n - 1
}

/// first = team action at round start (NA if none); repick = first-contact decisions (the re-pick that sees the enemy setup), for distillation.
pub struct Round { pub winner: usize, pub hit: usize, pub how: usize, pub traj: Vec<([f32; F], u8)>, pub first: usize, pub repick: Vec<([f32; F], u8)> }

/// Plays one round. Records the trajectory for `learn` side (if any). hit: 0=A, 1=B, 2=mid (got >half way to a site), 3=none. how: 0=T win, 1=CT kill, 2=CT time-out, 3=CT defuse.
pub fn play(s: &mut Sim, t: &Ctrl, ct: &Ctrl, rng: &mut Rng, learn: Option<usize>) -> Round {
    let mut traj = vec![]; let mut repick = vec![]; let mut first = NA; let mut pres = [0f32; 2]; let (mut d0, mut dmin) = (f32::MAX, f32::MAX);
    let ctrl = [t, ct]; let mut team = [NA; 2]; let mut dec = [[false; 3]; 2];
    let inv = |s: &Sim, side: usize| (s.p[side * 5..side * 5 + 5].iter().map(|p| p.smokes as f32).sum::<f32>(), s.p[side * 5..side * 5 + 5].iter().map(|p| p.flashes as f32).sum::<f32>());
    let start = [inv(s, 0), inv(s, 1)];
    while !s.done {
        let mut acts = [Action::None; 10];
        let used = [0, 1].map(|sd| { let c = inv(s, sd); [(start[sd].0 - c.0).max(0.0), (start[sd].1 - c.1).max(0.0)] });
        for side in 0..2 {
            match ctrl[side] {
                Ctrl::Plan(pl) => if s.tick % 8 == 0 { for i in side * 5..side * 5 + 5 { acts[i] = act(s, *pl, i); } },
                Ctrl::Net(n) => {
                    // team-level decisions: round start, ~25 s, first contact. plan action => whole team follows that scripted plan; else free play
                    let due = if !dec[side][0] { Some(0) } else if !dec[side][1] && s.tick >= 400 { Some(1) } else if !dec[side][2] && s.mem[side].iter().any(|e| e.2 != 0) { Some(2) } else { None };
                    if let (Some(d), Some(i0)) = (due, (side * 5..side * 5 + 5).find(|&i| s.p[i].alive)) {
                        dec[side][d] = true;
                        let x = features(s, i0, &used); let (mut h, mut p) = ([0.0; H], [0.0; NA]); n.forward(&x, &mut h, &mut p);
                        let a = sample(&p, NA, rng);
                        if learn == Some(side) { traj.push((x, a as u8)); if d == 2 { repick.push((x, a as u8)); } }
                        if d == 0 && learn == Some(side) { first = a; }
                        team[side] = a;
                    }
                    if team[side] >= 11 {
                        if s.tick % 8 == 0 { let pl = if side == T { T_PLANS[(team[side] - 11).min(2)] } else { CT_PLANS[(team[side] - 11).min(3)] }; for i in side * 5..side * 5 + 5 { acts[i] = act(s, pl, i); } }
                    } else if s.tick % 16 == 0 {
                        for i in side * 5..side * 5 + 5 {
                            if !s.p[i].alive { continue; }
                            let x = features(s, i, &used); let (mut h, mut p) = ([0.0; H], [0.0; NA]); n.forward(&x, &mut h, &mut p);
                            let a = sample(&p, 11, rng); // shortcut: free play renormalizes over zone actions; gradient still uses the full softmax
                            let (ac, ov) = macro_action(s, i, a);
                            if learn == Some(side) && !ov { traj.push((x, a as u8)); }
                            acts[i] = ac;
                        }
                    }
                }
            }
        }
        if s.tick % 16 == 0 {
            for i in 0..5 { if s.p[i].alive {
                let z = s.cell_xy(i).map(|c| s.map.site[c] as usize).unwrap_or(0); if z > 0 { pres[(z - 1).min(1)] += 1.0; }
                let d = (0..2).map(|z| { let g = s.map.center(s.map.site_goal[z]); ((g.0 - s.p[i].x).powi(2) + (g.1 - s.p[i].y).powi(2)).sqrt() }).fold(f32::MAX, f32::min);
                if s.tick == 0 { d0 = d0.min(d); } dmin = dmin.min(d);
            } }
        }
        s.step(&acts, 1);
    }
    // furthest progress toward a site over the whole round, not just post-480 presence
    let hit = match s.bomb {
        Bomb::Planted { site, .. } => (site as usize).saturating_sub(1).min(1),
        _ => if pres[0] + pres[1] > 0.0 { (pres[1] > pres[0]) as usize } else if dmin < 0.5 * d0 { 2 } else { 3 },
    };
    let w = s.winner.unwrap_or(CT);
    let how = if w == T { 0 } else if matches!(s.bomb, Bomb::Planted { .. }) { 3 } else if s.alive_count(T) == 0 { 1 } else { 2 };
    Round { winner: w, hit, how, traj, first, repick }
}

pub struct Member { pub net: Net, opt: Opt, base: f64, pub hist: [f64; 4], pub name: String, wr: Vec<f64>, pl: [f64; 5] }
pub struct League { pub t: Vec<Member>, pub ct: Vec<Member>, pub gens: u32 }
pub const N_T_MAIN: usize = 4;

pub struct Cfg { pub seed: u64, pub minutes: f64, pub max_gens: u32, pub rounds: u32, pub eval_n: u32, pub print_every: u32, pub final_n: u32, pub ckpt: String }

pub struct Env { pub s: Sim, pub rng: Rng, pub how: [f64; 4] }
impl Env {
    pub fn new(map: Rc<Map>, cb: Rc<Combat>, seed: u64) -> Env { Env { s: Sim::new(map, cb, seed), rng: Rng::new(seed ^ 0xABCD), how: [0.0; 4] } }
    pub fn fresh(&mut self, seed: u64) { self.s.rng = Rng::new(seed); self.rng = Rng::new(seed ^ 0x5555); self.s.match_over = true; self.s.next_round(); }
    /// T win rate and hit distribution over n rounds; also sets self.how = fraction of rounds ending T win/CT kill/CT time-out/CT defuse
    pub fn eval(&mut self, t: &Ctrl, ct: &Ctrl, n: u32, seed: u64) -> (f64, [f64; 4]) {
        self.fresh(seed); let (mut w, mut h) = (0.0, [0.0; 4]); self.how = [0.0; 4];
        for r in 0..n {
            if r > 0 { self.s.next_round(); }
            let rd = play(&mut self.s, t, ct, &mut self.rng, None);
            if rd.winner == T { w += 1.0; } h[rd.hit] += 1.0; self.how[rd.how] += 1.0;
        }
        let n = n.max(1) as f64; self.how = self.how.map(|v| v / n); (w / n, h.map(|v| v / n))
    }
}

/// Fixed strategy per T main: target site mix over [A,B,mid,none] (A-heavy, B-heavy, mid-split, fake/late).
pub const TARGET: [[f64; 4]; N_T_MAIN] = [[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.2, 0.2, 0.5, 0.1], [0.1, 0.1, 0.1, 0.7]];
/// Per-round diversity reward: positive when the round's site is above the 0.25 baseline under the target.
/// Warm-start plan action per T strategy: rush_a, rush_b, default, default (fake/late).
const WARM_T: [usize; N_T_MAIN] = [11, 12, 13, 13];
pub fn div_reward(tgt: &[f64; 4], hit: usize) -> f64 { tgt[hit] - 0.25 }
fn tv(a: &[f64; 4], b: &[f64; 4]) -> f64 { (0..4).map(|i| (a[i] - b[i]).abs()).sum::<f64>() / 2.0 }
pub fn distinct(d: &[[f64; 4]]) -> usize {
    let mut kept: Vec<[f64; 4]> = vec![];
    for x in d { if kept.iter().all(|k| tv(k, x) > 0.3) { kept.push(*x); } }
    kept.len()
}

/// PFSP weight: harder opponents (lower win rate p) get quadratically more weight.
pub fn pfsp_weight(p: f64) -> f64 { (1.0 - p).powi(2) + 0.02 }
/// CT main sampling weights over [3 scripted T plans, learned T nets]: (1-p)^2, scripted plans x3 so the plans CT loses to dominate.
pub fn ct_weights(wr: &[f64], n_nets: usize) -> Vec<f64> { (0..3 + n_nets).map(|k| pfsp_weight(wr[k]) * if k < 3 { 3.0 } else { 1.0 }).collect() }
/// Diversity: slot = plan slot (0..4) of the round's first pick, pl = EMA of picks. Penalty if the main's plan distribution is within TV 0.1 of a scripted plan (one-hot), charged only to rounds that pick the copied plan.
pub fn plan_penalty(pl: &[f64; 5], slot: usize) -> f64 { if slot < 4 && 1.0 - pl[slot] < 0.1 { 0.5 } else { 0.0 } }
fn mem_wr(l: &League, side: usize, idx: usize, k: usize) -> f64 { if side == T { l.t[idx].wr[k] } else { l.ct[idx].wr[k] } }

impl League {
    /// Text checkpoint: one line per member, f64 in `{:?}` (round-trips exactly).
    pub fn save(&self, path: &str) {
        let mut o = format!("gens {}\n", self.gens);
        for m in self.t.iter().chain(self.ct.iter()) { o += &format!("{} {}\n", m.name, m.net.w.iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ")); }
        std::fs::write(path, o).expect("ckpt");
    }
    pub fn new(seed: u64, bias: f64) -> League {
        let mut rng = Rng::new(seed);
        let mk = |rng: &mut Rng, n: String, w: usize| Member { net: Net::new(rng).warm_bias(w, bias), opt: Opt::new(), base: 0.0, hist: [0.25; 4], name: n, wr: vec![0.5; 16], pl: [0.2; 5] };
        let mut t: Vec<Member> = (0..N_T_MAIN).map(|i| mk(&mut rng, format!("T{i}"), WARM_T[i])).collect();
        for e in 0..CT_PLANS.len() { let m = mk(&mut rng, format!("Texp{e}"), 13); t.push(m); }
        let mut ct = vec![mk(&mut rng, "CTmain".into(), 14)];
        for e in 0..T_PLANS.len() { let m = mk(&mut rng, format!("CTexp{e}"), 12); ct.push(m); }
        League { t, ct, gens: 0 }
    }
    pub fn checksum(&self) -> Vec<f64> { self.t.iter().chain(self.ct.iter()).map(|m| m.net.w.iter().sum::<f64>()).collect() }

    /// Train member `idx` of side `side` for `rounds` rounds against the snapshot opponents.
    fn train(&mut self, env: &mut Env, side: usize, idx: usize, rounds: u32, seed: u64) {
        let (st, sct): (Vec<Net>, Vec<Net>) = (self.t.iter().map(|m| m.net.clone()).collect(), self.ct.iter().map(|m| m.net.clone()).collect());
        env.fresh(seed);
        let mut g = vec![0.0; NW]; let mut cnt = 0usize;
        let mut me = if side == T { self.t[idx].net.clone() } else { self.ct[idx].net.clone() };
        for r in 0..rounds {
            if r > 0 { env.s.next_round(); }
            // PFSP: pool = 3 scripted plans then all learned nets; weight (1-wr)^2 + floor. Exploiters face only the mains.
            let nc = CT_PLANS.len(); let np = if side == T { nc + sct.len() } else { 3 + st.len() };
            // exploiters face only their one scripted plan
            let ok = |k: usize| if side == T { idx < N_T_MAIN || k == idx - N_T_MAIN } else { idx == 0 || k == idx - 1 };
            let w: Vec<f64> = if side == CT && idx == 0 { ct_weights(&self.ct[0].wr, st.len()) } else { (0..np).map(|k| if ok(k) { pfsp_weight(mem_wr(self, side, idx, k)) } else { 0.0 }).collect() };
            let mut u = env.rng.f() as f64 * w.iter().sum::<f64>(); let mut k = 0;
            while k + 1 < np && (u >= w[k] || w[k] == 0.0) { u -= w[k]; k += 1; }
            let rd = if side == T {
                let opp = if k < nc { Ctrl::Plan(CT_PLANS[k]) } else { Ctrl::Net(&sct[k - nc]) };
                play(&mut env.s, &Ctrl::Net(&me), &opp, &mut env.rng, Some(T))
            } else {
                let opp = if k < 3 { Ctrl::Plan(T_PLANS[k]) } else { Ctrl::Net(&st[k - 3]) };
                play(&mut env.s, &opp, &Ctrl::Net(&me), &mut env.rng, Some(CT))
            };
            let won = (rd.winner == side) as u8 as f64; let mut rew = if rd.winner == side { 1.0 } else { -1.0 };
            // strategy id = idx; PFSP uses this member's own wr row, so each strategy chases its own counters
            if side == T && idx < N_T_MAIN { rew += div_reward(&TARGET[idx], rd.hit); }
            if rd.first < NA {
                let mem = if side == T { &mut self.t[idx] } else { &mut self.ct[idx] };
                let slot = if rd.first >= 11 { (rd.first - 11).min(if side == T { 2 } else { 3 }) } else { 4 };
                if idx == 0 || (side == T && idx < N_T_MAIN) { rew -= plan_penalty(&mem.pl, slot); }
                for j in 0..5 { mem.pl[j] = 0.98 * mem.pl[j] + 0.02 * (j == slot) as u8 as f64; }
            }
            if side == T { for j in 0..4 { self.t[idx].hist[j] = 0.98 * self.t[idx].hist[j] + 0.02 * (j == rd.hit) as u8 as f64; } }
            let mem = if side == T { &mut self.t[idx] } else { &mut self.ct[idx] };
            mem.wr[k] = 0.95 * mem.wr[k] + 0.05 * won;
            let adv = rew - mem.base; mem.base += 0.02 * (rew - mem.base);
            for (x, a) in &rd.traj { me.backward(x, *a as usize, adv, 0.01, &mut g); cnt += 1; }
            if (r + 1) % 25 == 0 || r + 1 == rounds {
                for v in g.iter_mut() { *v /= cnt.max(1) as f64; }
                mem.opt.step(&mut me, &g, 0.01); mem.net = me.clone();
                g.iter_mut().for_each(|v| *v = 0.0); cnt = 0;
            }
        }
    }
}

impl League {
    /// Distill exploiter `e` into the main(s): its winning first-contact re-picks (which see the enemy setup in the features) become supervised targets.
    fn distill(&mut self, env: &mut Env, side: usize, e: usize, rounds: u32, seed: u64) {
        let (ex, opp) = if side == T { (self.t[N_T_MAIN + e].net.clone(), Ctrl::Plan(CT_PLANS[e])) } else { (self.ct[1 + e].net.clone(), Ctrl::Plan(T_PLANS[e])) };
        env.fresh(seed); let mut data = vec![];
        for r in 0..rounds {
            if r > 0 { env.s.next_round(); }
            let rd = if side == T { play(&mut env.s, &Ctrl::Net(&ex), &opp, &mut env.rng, Some(T)) } else { play(&mut env.s, &opp, &Ctrl::Net(&ex), &mut env.rng, Some(CT)) };
            if rd.winner == side { data.extend(rd.repick); }
        }
        if data.is_empty() { return; }
        let mains = if side == T { 0..N_T_MAIN } else { 0..1 };
        for j in mains {
            let m = if side == T { &mut self.t[j] } else { &mut self.ct[j] };
            let mut g = vec![0.0; NW];
            for (x, a) in &data { m.net.backward(x, *a as usize, 1.0, 0.0, &mut g); }
            for v in g.iter_mut() { *v /= data.len() as f64; }
            m.opt.step(&mut m.net, &g, 0.003);
        }
    }
}

const SCRIPT_T: [&str; 3] = ["rush_a", "rush_b", "default"];
const SCRIPT_CT: [&str; 4] = ["ct_hold", "ct_stack_a", "ct_stack_b", "ct_deep"];

pub fn run(map: Rc<Map>, cb: Rc<Combat>, cfg: &Cfg, quiet: bool) -> League { run_biased(map, cb, cfg, quiet, 8.0) }

pub fn run_biased(map: Rc<Map>, cb: Rc<Combat>, cfg: &Cfg, quiet: bool, bias: f64) -> League {
    let mut lg = League::new(cfg.seed, bias);
    let mut env = Env::new(map, cb, cfg.seed);
    let t0 = Instant::now();
    let mut gen = 0u32; let mut last_ck = 0.0;
    while gen < cfg.max_gens && (cfg.minutes <= 0.0 || t0.elapsed().as_secs_f64() < cfg.minutes * 60.0) {
        let gs = cfg.seed * 1000003 + gen as u64 * 101;
        for i in 0..N_T_MAIN { lg.train(&mut env, T, i, cfg.rounds, gs + i as u64); }
        lg.train(&mut env, CT, 0, cfg.rounds, gs + 50);
        // exploiters every 2nd gen (time budget): restart from the current main, train vs one plan, distill into the main(s)
        if gen % 2 == 0 {
            for e in 0..CT_PLANS.len() { let i = N_T_MAIN + e; lg.t[i].net = lg.t[e].net.clone(); lg.train(&mut env, T, i, cfg.rounds, gs + 10 + e as u64); lg.distill(&mut env, T, e, cfg.rounds / 2, gs + 20 + e as u64); }
            for e in 0..T_PLANS.len() { lg.ct[1 + e].net = lg.ct[0].net.clone(); lg.train(&mut env, CT, 1 + e, cfg.rounds, gs + 60 + e as u64); lg.distill(&mut env, CT, e, cfg.rounds / 2, gs + 70 + e as u64); }
        }
        gen += 1; lg.gens = gen;
        if !cfg.ckpt.is_empty() && t0.elapsed().as_secs_f64() - last_ck >= 120.0 { last_ck = t0.elapsed().as_secs_f64(); lg.save(&cfg.ckpt); }
        if !quiet && (gen % cfg.print_every == 0 || gen == 1) {
            let (tn, cn): (Vec<Net>, Vec<Net>) = (lg.t.iter().map(|m| m.net.clone()).collect(), lg.ct.iter().map(|m| m.net.clone()).collect());
            let es = gs + 77; let n = cfg.eval_n;
            let mut tm = [0.0; 4]; let mut hits = vec![];
            for (j, tnet) in tn.iter().take(N_T_MAIN + 1).enumerate() {
                for c in 0..3 { let (w, _) = env.eval(&Ctrl::Net(tnet), &Ctrl::Plan(CT_PLANS[c]), n, es); if j < N_T_MAIN { tm[c] += w / N_T_MAIN as f64; } }
                let (_, h) = env.eval(&Ctrl::Net(tnet), &Ctrl::Net(&cn[0]), n, es); hits.push(h);
                let (w2, _) = env.eval(&Ctrl::Net(tnet), &Ctrl::Net(&cn[1]), n, es); if j < N_T_MAIN { tm[3] += w2 / N_T_MAIN as f64; }
            }
            let mut cm = [0.0; 4];
            for c in 0..3 { cm[c] = 1.0 - env.eval(&Ctrl::Plan(T_PLANS[c]), &Ctrl::Net(&cn[0]), n, es).0; }
            cm[3] = 1.0 - env.eval(&Ctrl::Net(&tn[N_T_MAIN]), &Ctrl::Net(&cn[0]), n, es).0;
            println!("gen {gen} t={:.0}s | Tmain(avg 4) wr vs ct_hold/stackA/stackB/CTexp {:.2} {:.2} {:.2} {:.2} | CTmain wr vs rush_a/rush_b/default/Texp {:.2} {:.2} {:.2} {:.2}",
                t0.elapsed().as_secs_f64(), tm[0], tm[1], tm[2], tm[3], cm[0], cm[1], cm[2], cm[3]);
            let hs: Vec<String> = hits.iter().enumerate().map(|(j, h)| format!("{} A{:.0}/B{:.0}/mid{:.0}/none{:.0}", lg.t[j].name, h[0] * 100.0, h[1] * 100.0, h[2] * 100.0, h[3] * 100.0)).collect();
            println!("    site-hit% vs CTmain: {}", hs.join(" | "));
        }
    }
    if !cfg.ckpt.is_empty() { lg.save(&cfg.ckpt); }
    lg
}

/// Final table: learned vs best scripted, same opponent and seeds.
pub fn final_report(lg: &League, env: &mut Env, n: u32) {
    let seed = 987654321;
    let tn: Vec<&Net> = lg.t.iter().map(|m| &m.net).collect(); let cn: Vec<&Net> = lg.ct.iter().map(|m| &m.net).collect();
    println!("\n== FINAL (n={n} rounds per cell) T win rate vs scripted CT ==");
    println!("{:<14}{:>9}{:>11}{:>11}{:>9}", "", "ct_hold", "ct_stack_a", "ct_stack_b", "ct_deep");
    let mut sc = [[0.0; 4]; 3];
    for a in 0..3 { for c in 0..4 { sc[a][c] = env.eval(&Ctrl::Plan(T_PLANS[a]), &Ctrl::Plan(CT_PLANS[c]), n, seed).0; } println!("{:<14}{:>9.2}{:>11.2}{:>11.2}{:>9.2}", SCRIPT_T[a], sc[a][0], sc[a][1], sc[a][2], sc[a][3]); }
    let best: Vec<f64> = (0..4).map(|c| (0..3).map(|a| sc[a][c]).fold(0.0, f64::max)).collect();
    println!("{:<14}{:>9.2}{:>11.2}{:>11.2}{:>9.2}", "BEST scripted", best[0], best[1], best[2], best[3]);
    let mut dists = vec![];
    for (j, tnet) in tn.iter().enumerate() {
        let r: Vec<f64> = (0..4).map(|c| env.eval(&Ctrl::Net(tnet), &Ctrl::Plan(CT_PLANS[c]), n, seed).0).collect();
        println!("{:<14}{:>9.2}{:>11.2}{:>11.2}{:>9.2}", format!("learned {}", lg.t[j].name), r[0], r[1], r[2], r[3]);
        let (w, h) = env.eval(&Ctrl::Net(tnet), &Ctrl::Net(cn[0]), n, seed);
        println!("   vs CTmain wr {w:.2}; site-hit A{:.0}/B{:.0}/mid{:.0}/none{:.0}%", h[0] * 100.0, h[1] * 100.0, h[2] * 100.0, h[3] * 100.0);
        if j < N_T_MAIN { dists.push(h); }
    }
    println!("\n== CT win rate vs scripted T ==");
    println!("{:<14}{:>9}{:>9}{:>9}", "", "rush_a", "rush_b", "default");
    let mut cs = [[0.0; 3]; 4];
    for c in 0..4 { for a in 0..3 { cs[c][a] = 1.0 - env.eval(&Ctrl::Plan(T_PLANS[a]), &Ctrl::Plan(CT_PLANS[c]), n, seed).0; } println!("{:<14}{:>9.2}{:>9.2}{:>9.2}", SCRIPT_CT[c], cs[c][0], cs[c][1], cs[c][2]); }
    let bc: Vec<f64> = (0..3).map(|a| (0..3).map(|c| cs[c][a]).fold(0.0, f64::max)).collect();
    println!("{:<14}{:>9.2}{:>9.2}{:>9.2}", "BEST scripted", bc[0], bc[1], bc[2]);
    for (j, cnet) in cn.iter().enumerate() {
        let r: Vec<f64> = (0..3).map(|a| 1.0 - env.eval(&Ctrl::Plan(T_PLANS[a]), &Ctrl::Net(cnet), n, seed).0).collect();
        println!("{:<14}{:>9.2}{:>9.2}{:>9.2}", format!("learned {}", lg.ct[j].name), r[0], r[1], r[2]);
    }
    println!("CTmain win split (share of rounds) vs rush_a/rush_b/default: kill | time-out | defuse");
    for a in 0..3 { env.eval(&Ctrl::Plan(T_PLANS[a]), &Ctrl::Net(cn[0]), n, seed); let h = env.how; println!("  {:<10} kill {:.2} | timeout {:.2} | defuse {:.2}", SCRIPT_T[a], h[1], h[2], h[3]); }
    mask_ct_util(true);
    let ab: Vec<f64> = (0..3).map(|a| 1.0 - env.eval(&Ctrl::Plan(T_PLANS[a]), &Ctrl::Net(cn[0]), n, seed).0).collect();
    mask_ct_util(false);
    println!("ABLATION CTmain with smoke/flash masked: {:.2}/{:.2}/{:.2}", ab[0], ab[1], ab[2]);
    let nd = distinct(&dists);
    println!("\ndistinct T strategies among 4 mains (TV>0.3): {nd}");
    // criteria use per-column max over the 4 T mains; CT uses CTmain only
    let mut tok = true; let mut cok = true;
    for c in 0..4 {
        let bl = (0..N_T_MAIN).map(|j| env.eval(&Ctrl::Net(tn[j]), &Ctrl::Plan(CT_PLANS[c]), n, seed).0).fold(0.0, f64::max);
        let ok = bl >= best[c] + 0.03; println!("T vs {}: best learned main {bl:.2} vs best scripted {:.2} -> {}", SCRIPT_CT[c], best[c], if ok { "PASS" } else { "FAIL" });
    }
    // each strategy must beat best scripted T vs >=2 of the CT plans
    for j in 0..N_T_MAIN {
        let n_ok = (0..4).filter(|&c| env.eval(&Ctrl::Net(tn[j]), &Ctrl::Plan(CT_PLANS[c]), n, seed).0 >= best[c] + 0.03).count();
        let ok = n_ok >= 2; tok &= ok; println!("strategy T{j} beats best scripted vs {n_ok}/4 CT plans -> {}", if ok { "PASS" } else { "FAIL" });
    }
    for a in 0..3 {
        let l = 1.0 - env.eval(&Ctrl::Plan(T_PLANS[a]), &Ctrl::Net(cn[0]), n, seed).0;
        let ok = l > bc[a]; cok &= ok; println!("CT vs {}: CTmain {l:.2} vs best scripted {:.2} -> {}", SCRIPT_T[a], bc[a], if ok { "PASS" } else { "FAIL" });
    }
    println!("DONE-CRITERIA: T {} | CT {} | distinct>=3 {}", if tok { "PASS" } else { "FAIL" }, if cok { "PASS" } else { "FAIL" }, if nd >= 3 { "PASS" } else { "FAIL" });
}
