// Fight game v2: 0.125 s steps, simultaneous actions, per-player speed / crouch / burst / health / cover state.
// Solved by stationary Shapley value iteration (exact matrix game per state). Fixed opponents, an independent
// best-response / policy-evaluation value iteration, and a seeded arena with exact health live here too.
// Actions: act = move * 2 + fire; move 0 strafe, 1 to-cover, 2 stop, 3 crouch toggle.
use crate::json::{self, J};
use crate::sim::Rng;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
pub static SIMPLEX_RETRY: AtomicUsize = AtomicUsize::new(0);
pub static SIMPLEX_BAD: AtomicUsize = AtomicUsize::new(0);
pub static DIAG: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
pub static VI_CAP: AtomicUsize = AtomicUsize::new(0);

pub const CLS: [&str; 4] = ["rifle", "pistol", "sniper", "smg"];
pub const DIST: [f64; 3] = [300.0, 900.0, 2000.0]; // shortcut: three fixed distance pools for a whole fight (no closing/opening), upgrade when the sim feeds live distance
pub const SPD: [f64; 4] = [0.0, 72.0, 143.0, 215.0];
pub const FIX: [&str; 6] = ["crouch-spray", "stand-spray", "stand-burst", "strafe-burst", "run-and-gun", "hit-and-hide"];
pub const STEP_CAP: usize = 80;
const DP: [&str; 3] = ["0-500", "500-1500", "1500+"];
const DBIN: [&str; 3] = ["250-500", "500-1000", "1500-2500"];
const BINS: [&str; 6] = ["0-250", "250-500", "500-1000", "1000-1500", "1500-2500", "2500-99999"];
const B4: [&str; 4] = ["1-2", "3-5", "6-10", "11+"];
const BW: [f64; 3] = [2.0, 3.0, 5.0];
const CW: [f64; 3] = [64.0, 96.0, 160.0];
// shortcut: cover bins 0-64 / 64-160 / 160-320 (cv 0/1/2), 320+ dropped (progress only moves inward, no start beyond 320); with `ext` solve keeps only the cv pairs the bench starts reach ((<=1,<=1) and (0,2)), upgrade if another start pair is wanted
pub const HB: usize = 7; // health bins, each HW hp wide
pub const HW: f64 = 100.0 / HB as f64;
pub const NOWN: usize = 4 * 2 * 9 * 3 * HB;
pub const NJ: usize = NOWN * NOWN;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Own { pub sp: usize, pub cr: usize, pub bu: usize, pub cv: usize, pub h: usize } // bu: 0 fresh, 1..4 bin idle0, 5..8 bin idle1 (sniper 1 = cooling); h 1..=HB = HW * h health, cv 0..2 cover bin
pub fn pack(o: &Own) -> usize { ((((o.sp * 2 + o.cr) * 9 + o.bu) * 3 + o.cv) * HB) + o.h - 1 }
pub fn unpack(mut i: usize) -> Own { let h = i % HB + 1; i /= HB; let cv = i % 3; i /= 3; let bu = i % 9; i /= 9; let cr = i % 2; Own { sp: i / 2, cr, bu, cv, h } }
fn valid(o: &Own) -> bool { o.cr == 0 || o.sp <= 1 }
pub fn start_own() -> Own { Own { sp: 0, cr: 0, bu: 0, cv: 1, h: HB } }
pub fn gidx(a: &Own, b: &Own) -> usize { pack(a) * NOWN + pack(b) }
pub fn start_idx() -> usize { gidx(&start_own(), &start_own()) }

#[derive(Clone)]
pub struct Model { coef: [[f64; 10]; 4], scoped: [bool; 4], gap: [f64; 4], cool: f64, hs: [[[f64; 4]; 3]; 4], k1d: [Option<[f64; 8]>; 4], hd: [[f64; 3]; 4], od: [[f64; 3]; 4] }

fn pool(c: &J, k: &str) -> [f64; 6] {
    let get = |b: &str| -> (f64, f64, bool) { let a = c.get(b).get("armored").get(k); let n = a.get("n").f(); let m = a.get("mean"); (m.f() * n, n, n >= 30.0 && !m.f().is_nan()) };
    let (mut sn, mut sd) = (0.0, 0.0);
    for b in BINS { let (x, n, _) = get(b); if n > 0.0 && !x.is_nan() { sn += x; sd += n; } }
    let mut o = [sn / sd; 6];
    for (i, b) in BINS.iter().enumerate() { let (x, n, ok) = get(b); if ok { o[i] = x / n; } }
    o
}

#[derive(Clone, Copy)] pub struct Mv { pub sp2: usize, pub cr2: usize, pub vm: f64, pub cross: f64, pub fire: bool, pub cov: bool, pub mv: usize }
pub struct Oc { p: f64, bu: usize, cv: usize, hn: usize } // hn = opponent health after this side's shots, in HW units (0 dead); cv 3 = reached cover
pub enum Nx { T(f64), S(usize) }
fn push(o: &mut Vec<Oc>, p: f64, bu: usize, cv: usize, hn: usize) { for e in o.iter_mut() { if e.bu == bu && e.cv == cv && e.hn == hn { e.p += p; return; } } o.push(Oc { p, bu, cv, hn }); }
fn bbin(bu: usize) -> usize { if bu == 0 { 0 } else if bu <= 4 { bu - 1 } else { bu - 5 } }

impl Model {
    pub fn load(path: &str) -> Result<Model, String> { Self::parse(&std::fs::read_to_string(path).map_err(|e| e.to_string())?) }
    pub fn parse(s: &str) -> Result<Model, String> {
        let j = json::parse(s)?;
        let t = j.get("tables");
        let mut m = Model { coef: [[0.0; 10]; 4], scoped: [false; 4], gap: [0.0; 4], cool: 0.0, hs: [[[0.0; 4]; 3]; 4], k1d: [None; 4], hd: [[0.0; 3]; 4], od: [[0.0; 3]; 4] };
        for (ci, c) in CLS.iter().enumerate() {
            let t5c = t.get("T5c").get(c); let t5 = t.get("T5").get(c);
            if t5c.get("coef").arr().len() == 10 {
                for i in 0..10 { m.coef[ci][i] = t5c.get("coef").arr()[i].f(); }
                m.scoped[ci] = *c == "sniper" && m.coef[ci][9].abs() > 2.0 * t5c.get("se").arr()[9].f();
            } else { // fallback to T5: its burst term folded into the intercept
                if t5.get("coef").arr().len() != 8 { return Err(format!("no T5/T5c for {c}")); }
                let v: Vec<f64> = t5.get("coef").arr().iter().map(|x| x.f()).collect();
                m.coef[ci] = [v[0] + v[6], v[1], v[2], v[3], v[4], v[5], 0.0, 0.0, 0.0, v[7]];
                m.scoped[ci] = *c == "sniper" && v[7].abs() > 2.0 * t5.get("se").arr()[7].f();
            }
            m.gap[ci] = if *c == "sniper" { t.get("T6_shot_gap").get(c).get("median").f() } else { t.get("T6_burst_gap").get(c).get("median").f() };
            if !(m.gap[ci] > 4.0) { return Err(format!("shot gap for {c} is missing or under 4 ticks (more than 2 shots per step)")); }
            if *c == "sniper" { if !(m.gap[ci] >= 8.0) { return Err(format!("sniper shot gap under 8 ticks (cooldown chance above 1)")); } m.cool = 8.0 / m.gap[ci]; }
            let kd = t.get("K1d").get(c).get("coef").arr(); if kd.len() == 8 { let mut a = [0.0; 8]; for i in 0..8 { a[i] = kd[i].f(); } m.k1d[ci] = Some(a); } // shortcut: a class without K1d falls back to the K1c table (no crouch or cross terms), upgrade when the fit covers it
            let t6 = t.get("T6").get(c); let (hd, od) = (pool(t6, "head_dmg"), pool(t6, "other_dmg"));
            for d in 0..3 {
                let bi = BINS.iter().position(|b| *b == DBIN[d]).unwrap(); m.hd[ci][d] = hd[bi]; m.od[ci][d] = od[bi];
                for b in 0..4 { let mut u = t.get("K1c").get(c).get("cells").get(DP[d]).get(B4[b]).get("used").f(); if u.is_nan() && b > 0 { u = m.hs[ci][d][0]; } /* shortcut: a class with no burst data (sniper) reuses its 1-2 bin head share, upgrade if snipers get bursts */ if u.is_nan() { return Err("K1c missing".into()); } m.hs[ci][d][b] = u; }
            }
        }
        Ok(m)
    }
    pub fn default_path() -> String { format!("{}/../data/derived/shots.json", env!("CARGO_MANIFEST_DIR")) }
    /// T5c logistic hit chance of one shot; bin 0..3 = burst 1-2 (and fresh) / 3-5 / 6-10 / 11+.
    pub fn hit_p(&self, cls: usize, dist: f64, shooter_speed: f64, shooter_crouched: bool, target_cross: f64, target_crouched: bool, bin: usize) -> f64 {
        let c = &self.coef[cls];
        let z = c[0] + c[1] * crate::dmath::ln(dist) + c[2] * shooter_speed / 250.0 + c[3] * target_cross / 250.0 + c[4] * shooter_crouched as u8 as f64 + c[5] * target_crouched as u8 as f64
            + if bin >= 1 { c[5 + bin] } else { 0.0 } + c[9] * self.scoped[cls] as u8 as f64;
        1.0 / (1.0 + crate::dmath::exp(-z))
    }
    /// Head share of a hit: K1d logistic when the class has it, else the K1c table.
    pub fn head_p(&self, cls: usize, d: usize, target_cross: f64, target_crouched: bool, shooter_crouched: bool, bin: usize) -> f64 {
        match &self.k1d[cls] {
            Some(c) => { let z = c[0] + c[1] * crate::dmath::ln(DIST[d]) + c[2] * target_cross / 250.0 + c[3] * target_crouched as u8 as f64 + c[4] * shooter_crouched as u8 as f64 + if bin >= 1 { c[4 + bin] } else { 0.0 }; 1.0 / (1.0 + crate::dmath::exp(-z)) }
            None => self.hs[cls][d][bin],
        }
    }
    pub fn mvinfo(&self, cls: usize, o: &Own, act: usize) -> Option<Mv> {
        let (m, f) = (act / 2, act % 2 == 1);
        if f && cls == 2 && o.bu == 1 { return None; }
        let cap = if o.cr == 1 { 1 } else { 3 };
        let (sp2, cr2) = match m { 0 | 1 => ((o.sp + 1).min(cap), o.cr), 2 => (0, o.cr), _ => { if o.cr == 0 && o.sp > 1 { return None; } (o.sp, 1 - o.cr) } };
        let vm = (SPD[o.sp] + SPD[sp2]) / 2.0; // shortcut: speed during a step is the mean of start and end level, upgrade with a sub-step model
        let cross = if m == 1 { 0.7 * vm } else { vm }; // shortcut: a stopping or crouching player still moves at vm during this step, so it crosses like a strafer (stop: vm, crouch: strafe rule), upgrade with a heading state
        Some(Mv { sp2, cr2, vm, cross, fire: f, cov: m == 1, mv: m })
    }
    // shortcut: no reaction time, no aim-height model, no pre-aim advantage (a peeker gets nothing for being first), upgrade by adding a spotted-timer to the state
    fn side(&self, cls: usize, d: usize, x: &Own, mx: &Mv, yh: usize, ycross: f64, ycr: bool, out: &mut Vec<Oc>) {
        out.clear();
        let mut nd = [(0usize, 1.0f64), (0, 0.0)];
        if mx.fire { if cls == 2 { nd = [(1, 1.0), (0, 0.0)]; } else { let e = 8.0 / self.gap[cls]; let lo = e.floor(); nd = [(lo as usize, 1.0 - (e - lo)), (lo as usize + 1, e - lo)]; } } // shortcut: every shot in a step uses the step-start burst bin, upgrade with per-shot bins
        let bin = bbin(x.bu);
        let p = self.hit_p(cls, DIST[d], mx.vm, x.cr == 1, ycross, ycr, bin); // crouch flags are start-of-step: a toggle completes at step end
        let hs = self.head_p(cls, d, ycross, ycr, x.cr == 1, bin); let (hd, od) = (self.hd[cls][d], self.od[cls][d]);
        let q = if mx.cov { (mx.vm * 0.125 / CW[x.cv]).min(1.0) } else { 0.0 };
        let covs = if mx.cov { [(if x.cv == 0 { 3 } else { x.cv - 1 }, q), (x.cv, 1.0 - q)] } else { [(x.cv, 1.0), (x.cv, 0.0)] };
        for &(n, pn) in &nd {
            if pn <= 0.0 { continue; }
            let mut dm = [(0.0f64, 1.0f64); 9]; let mut k = 1;
            for _ in 0..n { let mut nx = [(0.0, 0.0); 9]; let mut z = 0; for &(dd, pp) in &dm[..k] { nx[z] = (dd, pp * (1.0 - p)); nx[z + 1] = (dd + od, pp * p * (1.0 - hs)); nx[z + 2] = (dd + hd, pp * p * hs); z += 3; } dm = nx; k = z; }
            let mut acc = [0.0f64; HB + 1];
            for &(dd, pp) in &dm[..k] { let hp = (HW * yh as f64 - dd).max(0.0); let l = (hp / HW).floor() as usize; let fr = (hp - HW * l as f64) / HW; acc[l] += pp * (1.0 - fr); if fr > 0.0 && l < HB { acc[l + 1] += pp * fr; } } // dithering keeps expected health exact
            let bd: [(usize, f64); 2] = if !mx.fire {
                if cls == 2 { if x.bu == 1 { [(0, self.cool), (1, 1.0 - self.cool)] } else { [(0, 1.0), (0, 0.0)] } }
                else { [(if x.bu == 0 || x.bu >= 5 { 0 } else { x.bu + 4 }, 1.0), (0, 0.0)] }
            } else if cls == 2 { [(1, 1.0), (0, 0.0)] }
            else if n == 0 { [(if x.bu >= 5 { x.bu - 4 } else { x.bu }, 1.0), (0, 0.0)] }
            else if x.bu == 0 { [(1, 1.0), (0, 0.0)] }
            else { let b = (x.bu - 1) % 4; if b < 3 { let e = (n as f64 / BW[b]).min(1.0); [(2 + b, e), (1 + b, 1.0 - e)] } else { [(4, 1.0), (0, 0.0)] } }; // shortcut: bin exit probability is shots / bin width and fresh enters 1-2, upgrade with an exact count state
            for &(bu, pb) in &bd { if pb <= 0.0 { continue; } for &(cv, pc) in &covs { if pc <= 0.0 { continue; } for hn in 0..=HB { if acc[hn] > 0.0 { push(out, pn * pb * pc * acc[hn], bu, cv, hn); } } } }
        }
    }
    /// Fixed opponent policies; depend on own state only.
    pub fn fixed_act(&self, k: usize, cls: usize, o: &Own) -> usize {
        let bf = o.bu <= 2;
        let a = match k { 0 => if o.cr == 1 { 5 } else if o.sp <= 1 { 6 } else { 4 }, 1 => 5, 2 => if bf { 5 } else { 4 }, 3 => if bf { 5 } else { 0 }, 4 => if o.cr == 1 { 7 } else { 1 }, _ => if o.h < HB { 2 } else { 5 } };
        if self.mvinfo(cls, o, a).is_some() { a } else if self.mvinfo(cls, o, a & !1).is_some() { a & !1 } else { 4 }
    }
    fn legal(&self, cls: usize, o: &Own) -> Vec<(usize, Mv)> { (0..8).filter_map(|a| self.mvinfo(cls, o, a).map(|m| (a, m))).collect() }
    /// Joint transition list for one action pair, assembled directly (used by the independent value iteration, not by the solver).
    pub fn trans(&self, ca: usize, cb: usize, d: usize, c: f64, sa: &Own, sb: &Own, a: usize, b: usize) -> Vec<(f64, Nx)> {
        let (ma, mb) = (self.mvinfo(ca, sa, a).unwrap(), self.mvinfo(cb, sb, b).unwrap());
        let (mut la, mut lb) = (vec![], vec![]);
        self.side(ca, d, sa, &ma, sb.h, mb.cross, sb.cr == 1, &mut la); self.side(cb, d, sb, &mb, sa.h, ma.cross, sa.cr == 1, &mut lb);
        let mut o = Vec::with_capacity(la.len() * lb.len());
        for x in &la { for y in &lb { o.push((x.p * y.p, joint(c, x, y, &ma, &mb, None))); } }
        o
    }
}
fn joint(c: f64, x: &Oc, y: &Oc, ma: &Mv, mb: &Mv, v: Option<&[f64]>) -> Nx {
    let (ah, bh) = (y.hn, x.hn);
    if ah == 0 || bh == 0 { return Nx::T((bh == 0) as u8 as f64 - (ah == 0) as u8 as f64); }
    if x.cv == 3 || y.cv == 3 { return Nx::T(c * ((y.cv == 3) as u8 as f64 - (x.cv == 3) as u8 as f64)); }
    let g = gidx(&Own { sp: ma.sp2, cr: ma.cr2, bu: x.bu, cv: x.cv, h: ah }, &Own { sp: mb.sp2, cr: mb.cr2, bu: y.bu, cv: y.cv, h: bh });
    match v { Some(v) => Nx::T(v[g]), None => Nx::S(g) }
}

/// Exact zero-sum matrix game: pure saddle check, then simplex on the shifted game (Dantzig pivots, Bland's rule if that result fails the duality check). Row player maximises.
pub fn solve_game(m: &[[f64; 8]; 8], r: usize, c: usize, x: &mut [f64; 8], y: &mut [f64; 8]) -> f64 {
    *x = [0.0; 8]; *y = [0.0; 8];
    // min/max skip NaN, so a non-finite payoff would pass the saddle check as solved
    if (0..r).any(|i| (0..c).any(|j| !m[i][j].is_finite())) { SIMPLEX_BAD.fetch_add(1, Ordering::Relaxed); DIAG.lock().unwrap().push(format!("simplex {r}x{c} duality gap NaN (non-finite payoff)")); return f64::NAN; }
    let (mut mm, mut ri) = (f64::NEG_INFINITY, 0); let (mut mx, mut cj) = (f64::INFINITY, 0);
    for i in 0..r { let l = (0..c).map(|j| m[i][j]).fold(f64::INFINITY, f64::min); if l > mm { mm = l; ri = i; } }
    for j in 0..c { let h = (0..r).map(|i| m[i][j]).fold(f64::NEG_INFINITY, f64::max); if h < mx { mx = h; cj = j; } }
    if mm >= mx - 1e-12 { x[ri] = 1.0; y[cj] = 1.0; return mm; }
    let (mut val, mut gap) = (0.0, 0.0);
    for bland in [false, true] {
        let v = simplex(m, r, c, bland, x, y);
        let lo = (0..c).map(|j| (0..r).map(|i| x[i] * m[i][j]).sum::<f64>()).fold(f64::INFINITY, f64::min);
        let hi = (0..r).map(|i| (0..c).map(|j| m[i][j] * y[j]).sum::<f64>()).fold(f64::NEG_INFINITY, f64::max);
        gap = (hi - lo).abs(); val = if gap < 1e-8 { v } else { (lo + hi) / 2.0 };
        if gap < 1e-8 { return val; }
        if !bland { SIMPLEX_RETRY.fetch_add(1, Ordering::Relaxed); }
    }
    if !(gap < 1e-8) { SIMPLEX_BAD.fetch_add(1, Ordering::Relaxed); DIAG.lock().unwrap().push(format!("simplex {r}x{c} duality gap {gap:.2e}")); }
    val
}
fn simplex(m: &[[f64; 8]; 8], r: usize, c: usize, bland: bool, x: &mut [f64; 8], y: &mut [f64; 8]) -> f64 {
    *x = [0.0; 8]; *y = [0.0; 8];
    let lo = m.iter().take(r).flat_map(|row| row[..c].iter().cloned()).fold(f64::INFINITY, f64::min); let sh = 1.0 - lo;
    let w = c + r + 1; let mut t = [[0.0f64; 17]; 9]; let mut basis = [0usize; 8];
    for i in 0..r { for j in 0..c { t[i][j] = m[i][j] + sh; } t[i][c + i] = 1.0; t[i][w - 1] = 1.0; basis[i] = c + i; }
    for j in 0..c { t[r][j] = -1.0; }
    for _ in 0..(if bland { 4000 } else { 400 }) {
        let (mut pc, mut best) = (usize::MAX, -1e-11); for j in 0..w - 1 { if t[r][j] < best { best = t[r][j]; pc = j; if bland { break; } } }
        if pc == usize::MAX { break; }
        let (mut pr, mut br) = (usize::MAX, f64::INFINITY); for i in 0..r { if t[i][pc] > 1e-11 { let q = t[i][w - 1] / t[i][pc]; if q < br - 1e-12 || (bland && pr != usize::MAX && (q - br).abs() <= 1e-12 && basis[i] < basis[pr]) { br = br.min(q); pr = i; } } }
        if pr == usize::MAX { break; }
        let pv = t[pr][pc]; for k in 0..w { t[pr][k] /= pv; }
        for i in 0..=r { if i != pr { let f = t[i][pc]; if f != 0.0 { for k in 0..w { t[i][k] -= f * t[pr][k]; } } } }
        basis[pr] = pc;
    }
    // rows are row-player strategies as constraints on column weights, so the basic columns give y and the slack costs give x
    let z = t[r][w - 1];
    for i in 0..r { if basis[i] < c { y[basis[i]] = t[i][w - 1] / z; } x[i] = t[r][c + i] / z; }
    let (sx, sy): (f64, f64) = (x.iter().sum(), y.iter().sum()); for i in 0..8 { x[i] /= sx; y[i] /= sy; }
    1.0 / z - sh
}

pub struct Solved { pub model: Model, pub ca: usize, pub cb: usize, pub d: usize, pub c: f64, pub v: Vec<f64>, pub x: Vec<[f32; 8]>, pub y: Vec<[f32; 8]>, pub sweeps: usize, pub delta: f64, pub secs: f64 }
struct Scratch { la: Vec<Vec<Oc>>, lb: Vec<Vec<Oc>> }

impl Solved {
    /// Stationary Shapley iteration (Jacobi sweeps over `threads` threads) to max change < 1e-5, sweep cap `cap`.
    pub fn solve(model: Model, ca: usize, cb: usize, d: usize, c: f64, threads: usize, cap: usize) -> Solved { Self::solve_cv(model, ca, cb, d, c, threads, cap, false) }
    pub fn solve_cv(model: Model, ca: usize, cb: usize, d: usize, c: f64, threads: usize, cap: usize, ext: bool) -> Solved { Self::solve_in(model, ca, cb, d, c, threads, cap, ext, false) }
    /// Every cover pair (cv 0..2 on both sides) is solved; only invalid crouch+fast states stay unsolved.
    pub fn solve_all(model: Model, ca: usize, cb: usize, d: usize, c: f64, threads: usize, cap: usize) -> Solved { Self::solve_in(model, ca, cb, d, c, threads, cap, false, true) }
    fn solve_in(model: Model, ca: usize, cb: usize, d: usize, c: f64, threads: usize, cap: usize, ext: bool, all: bool) -> Solved {
        let t0 = Instant::now();
        let mut v = vec![0.0f64; NJ]; let mut x = vec![[0f32; 8]; NJ]; let mut y = vec![[0f32; 8]; NJ];
        let (mut sweeps, mut delta) = (0, 0.0);
        let cs = (NJ + threads - 1) / threads;
        loop {
            let mut vn = vec![0.0f64; NJ];
            let ds: Vec<f64> = std::thread::scope(|sc| {
                let hs: Vec<_> = vn.chunks_mut(cs).zip(x.chunks_mut(cs)).zip(y.chunks_mut(cs)).enumerate().map(|(ti, ((vc, xc), yc))| {
                    let (model, v) = (&model, &v);
                    sc.spawn(move || {
                        let mut s = Scratch { la: (0..32).map(|_| vec![]).collect(), lb: (0..32).map(|_| vec![]).collect() };
                        let mut dl = 0.0f64;
                        for k in 0..vc.len() {
                            let gi = ti * cs + k; let (sa, sb) = (unpack(gi / NOWN), unpack(gi % NOWN));
                            if !valid(&sa) || !valid(&sb) || !(all || (sa.cv <= 1 && sb.cv <= 1) || (ext && sa.cv == 0 && sb.cv == 2)) { continue; }
                            let (val, xa, yb) = model.cell(ca, cb, d, c, v, &sa, &sb, &mut s);
                            dl = dl.max((val - v[gi]).abs()); vc[k] = val; xc[k] = xa; yc[k] = yb;
                        }
                        dl
                    })
                }).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            v = vn; sweeps += 1; delta = ds.iter().cloned().fold(0.0, f64::max);
            if delta < 1e-5 || sweeps >= cap { break; }
        }
        Solved { model, ca, cb, d, c, v, x, y, sweeps, delta, secs: t0.elapsed().as_secs_f64() }
    }
    /// Exploitability at one start: (gain of a best-responding A against solved B, gain of a best-responding B against solved A).
    pub fn exploit(&self, s: usize) -> (f64, f64) {
        let v0 = self.v[s];
        let va = self.model.vi(self.ca, self.cb, self.d, self.c, &Pol::Br, &Pol::Solved(self), &[s])[s];
        let vb = self.model.vi(self.ca, self.cb, self.d, self.c, &Pol::Solved(self), &Pol::Br, &[s])[s];
        (va - v0, v0 - vb)
    }
}

impl Model {
    fn cell(&self, ca: usize, cb: usize, d: usize, c: f64, v: &[f64], sa: &Own, sb: &Own, s: &mut Scratch) -> (f64, [f32; 8], [f32; 8]) {
        let (la, lb) = (self.legal(ca, sa), self.legal(cb, sb));
        let mut mvb: [Option<Mv>; 4] = [None; 4]; for (_, m) in &lb { mvb[m.mv].get_or_insert(*m); }
        let mut mva: [Option<Mv>; 4] = [None; 4]; for (_, m) in &la { mva[m.mv].get_or_insert(*m); }
        for (ai, (_, ma)) in la.iter().enumerate() { for k in 0..4 { if let Some(mb) = mvb[k] { self.side(ca, d, sa, ma, sb.h, mb.cross, sb.cr == 1, &mut s.la[ai * 4 + k]); } } }
        for (bi, (_, mb)) in lb.iter().enumerate() { for k in 0..4 { if let Some(ma) = mva[k] { self.side(cb, d, sb, mb, sa.h, ma.cross, sa.cr == 1, &mut s.lb[bi * 4 + k]); } } }
        let mut m = [[0.0f64; 8]; 8];
        for (i, (_, ma)) in la.iter().enumerate() { for (j, (_, mb)) in lb.iter().enumerate() {
            let (xa, yb) = (&s.la[i * 4 + mb.mv], &s.lb[j * 4 + ma.mv]); let mut e = 0.0;
            for x in xa { for y in yb { if let Nx::T(val) = joint(c, x, y, ma, mb, Some(v)) { e += x.p * y.p * val; } } }
            m[i][j] = e; } }
        let (mut xs, mut ys) = ([0.0; 8], [0.0; 8]); let val = solve_game(&m, la.len(), lb.len(), &mut xs, &mut ys);
        let (mut xa, mut yb) = ([0f32; 8], [0f32; 8]);
        for (i, (a, _)) in la.iter().enumerate() { xa[*a] = xs[i] as f32; } for (j, (b, _)) in lb.iter().enumerate() { yb[*b] = ys[j] as f32; }
        (val, xa, yb)
    }
}

pub enum Pol<'a> { Solved(&'a Solved), Fix(usize), Br }
impl Pol<'_> {
    pub fn name(&self) -> String { match self { Pol::Solved(_) => "solved".into(), Pol::Fix(k) => FIX[*k].into(), Pol::Br => "best-response".into() } }
    fn probs(&self, m: &Model, cls: usize, side: usize, sa: &Own, sb: &Own) -> [f64; 8] {
        let mut p = [0.0; 8];
        match self {
            Pol::Solved(s) => { let gi = gidx(sa, sb); for i in 0..8 { p[i] = if side == 0 { s.x[gi][i] } else { s.y[gi][i] } as f64; } }
            Pol::Fix(k) => p[m.fixed_act(*k, cls, if side == 0 { sa } else { sb })] = 1.0,
            Pol::Br => {}
        }
        p
    }
}

impl Model {
    /// Gauss-Seidel value iteration over states reachable from `starts` (value to A). A `Br` side optimises (A max, B min); a fixed side follows its policy.
    /// Written apart from the solver: it assembles transitions with `trans` and shares only the per-side shot model. Doubles as policy evaluation when neither side is `Br`.
    pub fn vi(&self, ca: usize, cb: usize, d: usize, c: f64, pa: &Pol, pb: &Pol, starts: &[usize]) -> Vec<f64> {
        let mut v = vec![0.0f64; NJ]; let mut seen = vec![false; NJ]; let mut order = vec![]; let mut st: Vec<usize> = starts.to_vec();
        let sup = |p: &Pol, side: usize, sa: &Own, sb: &Own, cls: usize| -> Vec<(usize, f64)> {
            if let Pol::Br = p { self.legal(cls, if side == 0 { sa } else { sb }).iter().map(|e| (e.0, 1.0)).collect() }
            else { p.probs(self, cls, side, sa, sb).iter().cloned().enumerate().filter(|e| e.1 > 1e-9).collect() } };
        while let Some(g) = st.pop() {
            if seen[g] { continue; } seen[g] = true; order.push(g);
            let (sa, sb) = (unpack(g / NOWN), unpack(g % NOWN));
            for (a, _) in sup(pa, 0, &sa, &sb, ca) { for (b, _) in sup(pb, 1, &sa, &sb, cb) { for (_, n) in self.trans(ca, cb, d, c, &sa, &sb, a, b) { if let Nx::S(i) = n { if !seen[i] { st.push(i); } } } } }
        }
        order.reverse(); let mut conv = false; let mut dl_last = 0.0;
        // Aitken-style extrapolation: when the sweep-to-sweep ratio r is stable and near 1 the tail is geometric, so jump v by d*r/(1-r).
        let (mut vp, mut dl_prev, mut r_prev, mut stable, mut ext, mut just_ext, mut r_last, mut used, mut r_slow) = (v.clone(), 0.0f64, 0.0f64, 0usize, 0usize, false, 0.0f64, 0usize, 0.0f64);
        // shortcut: 4000 plain sweeps (about 1 s each in the largest cells) is the safety net, raise it or drop extrapolation only if VI_CAP shows a non-geometric tail; hits are counted in VI_CAP
        for sw in 0..4000 {
            vp.copy_from_slice(&v); let mut dl = 0.0f64; used = sw + 1;
            for &g in &order {
                let (sa, sb) = (unpack(g / NOWN), unpack(g % NOWN));
                let (ra, rb) = (sup(pa, 0, &sa, &sb, ca), sup(pb, 1, &sa, &sb, cb));
                let q: Vec<Vec<f64>> = ra.iter().map(|(a, _)| rb.iter().map(|(b, _)| self.trans(ca, cb, d, c, &sa, &sb, *a, *b).iter().map(|(p, n)| p * match n { Nx::T(x) => *x, Nx::S(i) => v[*i] }).sum()).collect()).collect();
                let val = match (pa, pb) {
                    (Pol::Br, _) => (0..ra.len()).map(|i| rb.iter().enumerate().map(|(j, (_, w))| w * q[i][j]).sum::<f64>()).fold(f64::NEG_INFINITY, f64::max),
                    (_, Pol::Br) => (0..rb.len()).map(|j| ra.iter().enumerate().map(|(i, (_, w))| w * q[i][j]).sum::<f64>()).fold(f64::INFINITY, f64::min),
                    _ => ra.iter().enumerate().map(|(i, (_, w))| w * rb.iter().enumerate().map(|(j, (_, u))| u * q[i][j]).sum::<f64>()).sum(),
                };
                dl = dl.max((val - v[g]).abs()); v[g] = val;
            }
            dl_last = dl; if std::env::var("VIDBG").is_ok() { eprintln!("VIDBG {sw} {dl:.3e}"); } // per-sweep change, for diagnosing slow tails
            if dl < 1e-6 && !just_ext && (r_slow <= 0.0 || dl * r_slow / (1.0 - r_slow) < 1e-4) { conv = true; break; } // r_slow = largest ratio at which an extrapolation fired; its tail bound must also be small
            just_ext = false;
            let r = if dl_prev > 0.0 { dl / dl_prev } else { 0.0 }; r_last = r;
            stable = if r > 0.0 && r < 1.0 && (r - r_prev).abs() < 1e-4 { stable + 1 } else { 0 };
            r_prev = r; dl_prev = dl;
            // shortcut: assumes one dominant slow mode (ratio r), not a cycle or oscillation; upgrade to a direct solve of the recurrent block if the stability test never fires
            if stable >= 3 && r > 0.9 { for &g in &order { v[g] += (v[g] - vp[g]) * r / (1.0 - r); } ext += 1; r_slow = r_slow.max(r); just_ext = true; stable = 0; dl_prev = 0.0; }
        }
        DIAG.lock().unwrap().push(format!("vi {ca} v {cb} @{d} c={c}: sweeps {used}, extrapolations {ext}, final change {dl_last:.2e}, last r {r_last:.6}, bound {:.2e}, r_slow {r_slow:.6}, slow bound {:.2e}", if r_last < 1.0 { dl_last * r_last / (1.0 - r_last) } else { f64::INFINITY }, if r_slow > 0.0 { dl_last * r_slow / (1.0 - r_slow) } else { 0.0 }));
        if !conv { VI_CAP.fetch_add(1, Ordering::Relaxed); DIAG.lock().unwrap().push(format!("vi cap {ca} v {cb} @{d} c={c}: last change {dl_last:.2e}")); }
        v
    }
}

#[derive(Default, Clone)]
pub struct Arena { pub win: f64, pub loss: f64, pub neither: f64, pub mean: f64, pub lo: f64, pub hi: f64, pub nobody_dead: f64, pub spd_shots: [f64; 3], pub bin_shots: [f64; 3], pub bursts: Vec<f64>, pub pauses: [f64; 2], pub reach: [f64; 2], pub hit_to_death: Vec<f64> }
// bin_shots counts shots fired while crouched at burst bins 1-2 / 3-5 / 6+

/// `n` seeded duels from the given start states, exact health, step cap 80. Policies see health bin ceil(h / HW).
pub fn arena(m: &Model, ca: usize, cb: usize, d: usize, c: f64, pa: &Pol, pb: &Pol, n: usize, seed: u64, s0: (Own, Own)) -> Arena { arena_opt(m, ca, cb, d, c, pa, pb, n, seed, s0, false) }
/// `dither` re-rounds health to the model's bins after every step (the solver's own health law), for diagnosing the binning bias.
pub fn arena_opt(m: &Model, ca: usize, cb: usize, d: usize, c: f64, pa: &Pol, pb: &Pol, n: usize, seed: u64, s0: (Own, Own), dither: bool) -> Arena {
    let mut r = Rng::new(seed); let mut o = Arena::default(); let (mut sum, mut sq) = (0.0, 0.0);
    for _ in 0..n {
        let (mut sa, mut sb) = s0; let mut hp = [100.0f64; 2]; let mut first = [usize::MAX; 2]; let mut pay = 0.0; let mut dead = [false; 2];
        let mut run = [0.0f64; 2]; let mut pz = [(false, false, false); 2]; // (has fired, in pause, pause had movement)
        for step in 0..STEP_CAP {
            sa.h = ((hp[0] / HW).ceil() as usize).clamp(1, HB); sb.h = ((hp[1] / HW).ceil() as usize).clamp(1, HB);
            let pick = |p: &Pol, side: usize, r: &mut Rng, sa: &Own, sb: &Own| -> usize {
                let pr = p.probs(m, if side == 0 { ca } else { cb }, side, sa, sb); let u = r.f() as f64 * pr.iter().sum::<f64>(); let mut acc = 0.0;
                for (i, x) in pr.iter().enumerate() { acc += x; if u < acc && *x > 0.0 { return i; } } pr.iter().rposition(|x| *x > 0.0).expect("policy has no action") };
            let (a, b) = (pick(pa, 0, &mut r, &sa, &sb), pick(pb, 1, &mut r, &sa, &sb));
            let (ma, mb) = (m.mvinfo(ca, &sa, a).unwrap(), m.mvinfo(cb, &sb, b).unwrap());
            let mut dmg = [0.0f64; 2]; let mut nsa = [sa, sb]; let mut reached = [false; 2];
            for side in 0..2 {
                let (cl, x, mx, y, my) = if side == 0 { (ca, &sa, &ma, &sb, &mb) } else { (cb, &sb, &mb, &sa, &ma) };
                let mut nshot = 0;
                if mx.fire { if cl == 2 { nshot = 1; } else { let e = 8.0 / m.gap[cl]; nshot = e.floor() as usize + ((r.f() as f64) < e - e.floor()) as usize; } }
                let bin = bbin(x.bu);
                if nshot > 0 && side == 0 { o.spd_shots[x.sp.min(2)] += nshot as f64; if x.cr == 1 { o.bin_shots[bin.min(2)] += nshot as f64; } }
                let p = m.hit_p(cl, DIST[d], mx.vm, x.cr == 1, my.cross, y.cr == 1, bin);
                let (hs, hd, od) = (m.head_p(cl, d, my.cross, y.cr == 1, x.cr == 1, bin), m.hd[cl][d], m.od[cl][d]);
                for _ in 0..nshot { if (r.f() as f64) < p { dmg[1 - side] += if (r.f() as f64) < hs { hd } else { od }; } }
                let mut bu = x.bu;
                if !mx.fire { bu = if cl == 2 { if x.bu == 1 && (r.f() as f64) < m.cool { 0 } else { x.bu } } else if x.bu == 0 || x.bu >= 5 { 0 } else { x.bu + 4 }; }
                else if cl == 2 { bu = 1; } else if nshot == 0 { if bu >= 5 { bu -= 4; } } else if x.bu == 0 { bu = 1; }
                else { let bi = (x.bu - 1) % 4; bu = if bi < 3 && (r.f() as f64) < (nshot as f64 / BW[bi]).min(1.0) { 2 + bi } else { 1 + bi }; }
                let mut cv = x.cv; if mx.cov && (r.f() as f64) < (mx.vm * 0.125 / CW[x.cv]).min(1.0) { if cv == 0 { reached[side] = true; } else { cv -= 1; } }
                nsa[side] = Own { sp: mx.sp2, cr: mx.cr2, bu, cv, h: x.h };
                if side == 0 { // burst / pause bookkeeping for the pro comparison, A side only
                    if mx.fire && nshot > 0 { if pz[0].1 { o.pauses[0] += 1.0; if pz[0].2 { o.pauses[1] += 1.0; } } pz[0] = (true, false, false); run[0] += nshot as f64; }
                    else if !mx.fire { if run[0] > 0.0 { o.bursts.push(run[0]); run[0] = 0.0; } if pz[0].0 { pz[0].1 = true; if mx.mv <= 1 { pz[0].2 = true; } } }
                }
            }
            for s in 0..2 { if dmg[s] > 0.0 && first[s] == usize::MAX { first[s] = step; } hp[s] -= dmg[s]; if dither && hp[s] > 0.0 { let l = (hp[s] / HW).floor(); let fr = hp[s] / HW - l; hp[s] = HW * (l + ((r.f() as f64) < fr) as u8 as f64); } if hp[s] <= 0.0 { dead[s] = true; } }
            if dead[0] || dead[1] { pay = dead[1] as u8 as f64 - dead[0] as u8 as f64; for s in 0..2 { if dead[s] && s == 0 { o.hit_to_death.push((step - first[s]) as f64 * 0.125 + 0.125); } } break; }
            if reached[0] || reached[1] { o.reach[0] += reached[0] as u8 as f64; o.reach[1] += reached[1] as u8 as f64; pay = c * (reached[1] as u8 as f64 - reached[0] as u8 as f64); break; }
            sa = nsa[0]; sb = nsa[1];
        }
        if run[0] > 0.0 { o.bursts.push(run[0]); }
        if dead[1] && !dead[0] { o.win += 1.0; } else if dead[0] && !dead[1] { o.loss += 1.0; } else { o.neither += 1.0; }
        if !dead[0] && !dead[1] { o.nobody_dead += 1.0; }
        sum += pay; sq += pay * pay;
    }
    let nf = n as f64; let mu = sum / nf; let sd = ((sq / nf - mu * mu).max(0.0) / nf).sqrt();
    o.reach[0] /= nf; o.reach[1] /= nf; o.win /= nf; o.loss /= nf; o.neither /= nf; o.nobody_dead /= nf; o.mean = mu; o.lo = mu - 1.96 * sd; o.hi = mu + 1.96 * sd; o
}
