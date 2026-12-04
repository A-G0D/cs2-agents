//! Source-style ground/air movement, 8-unit walkable grid, and a coordinate-descent fitter. std only.
use std::collections::HashMap;
pub const DT: f64 = 1.0 / 64.0;

#[derive(Clone, Copy, Debug)]
pub struct Params { pub accel: f64, pub airaccel: f64, pub friction: f64, pub stopspeed: f64, pub walk: f64,
    pub duck: f64, pub scoped: f64, pub jump: f64, pub gravity: f64, pub aircap: f64 }
pub const NAMES: [&str; 10] = ["accel", "airaccel", "friction", "stopspeed", "walk", "duck", "scoped", "jump", "gravity", "aircap"];
impl Default for Params {
    fn default() -> Self { Params { accel: 5.5, airaccel: 12.0, friction: 5.2, stopspeed: 80.0, walk: 0.52, duck: 0.34,
        scoped: 0.6, jump: 301.99, gravity: 800.0, aircap: 30.0 } }
}
impl Params {
    pub fn to_vec(&self) -> [f64; 10] { [self.accel, self.airaccel, self.friction, self.stopspeed, self.walk, self.duck, self.scoped, self.jump, self.gravity, self.aircap] }
    pub fn from_vec(v: &[f64; 10]) -> Params { Params { accel: v[0], airaccel: v[1], friction: v[2], stopspeed: v[3], walk: v[4], duck: v[5], scoped: v[6], jump: v[7], gravity: v[8], aircap: v[9] } }
}

/// One tick of control. `maxspeed` is the per-weapon base value.
#[derive(Clone, Copy, Debug, Default)]
pub struct Input { pub fm: f64, pub sm: f64, pub yaw_deg: f64, pub jump: bool, pub walk: bool, pub duck_amt: f64, pub scoped: bool, pub maxspeed: f64 }
#[derive(Clone, Copy, Debug)]
pub struct St { pub pos: [f64; 3], pub vel: [f64; 3], pub grounded: bool }

fn accelerate(v: &mut [f64; 3], wd: [f64; 2], ws: f64, accel: f64) {
    let add = ws - (v[0] * wd[0] + v[1] * wd[1]);
    if add <= 0.0 { return; }
    let a = (accel * DT * ws).min(add);
    v[0] += a * wd[0]; v[1] += a * wd[1];
}

/// Velocity update only (no collision). Returns the new velocity and whether the player is airborne after it.
pub fn step_vel(p: &Params, s: &St, i: &Input) -> ([f64; 3], bool) {
    let y = i.yaw_deg.to_radians();
    let (cy, sy) = (y.cos(), y.sin());
    let (wx, wy) = (cy * i.fm + sy * i.sm, sy * i.fm - cy * i.sm);
    let n = (wx * wx + wy * wy).sqrt();
    let wd = if n > 0.0 { [wx / n, wy / n] } else { [0.0, 0.0] };
    let mut ws = if n > 0.0 { i.maxspeed } else { 0.0 };
    if i.walk { ws *= p.walk; }
    ws *= 1.0 + i.duck_amt * (p.duck - 1.0);
    if i.scoped { ws *= p.scoped; }
    let mut v = s.vel;
    if s.grounded && !i.jump {
        let sp = (v[0] * v[0] + v[1] * v[1]).sqrt();
        if sp > 0.1 {
            let k = ((sp - sp.max(p.stopspeed) * p.friction * DT).max(0.0)) / sp;
            v[0] *= k; v[1] *= k;
        } else { v[0] = 0.0; v[1] = 0.0; }
        accelerate(&mut v, wd, ws, p.accel);
        v[2] = 0.0;
        (v, false)
    } else {
        if s.grounded { v[2] = p.jump; }
        accelerate(&mut v, wd, ws.min(p.aircap), p.airaccel);
        v[2] -= p.gravity * DT;
        (v, true)
    }
}

/// Walkable grid: 8-unit cells, 32-unit z layers. Value = (grounded count, sum z of grounded samples).
#[derive(Clone)]
pub struct Grid { pub cells: HashMap<(i32, i32, i32), (u32, f64)>, pub ztol: f64, pub block: bool }
impl Default for Grid { fn default() -> Self { Grid { cells: HashMap::new(), ztol: 20.0, block: true } } }
impl Grid {
    /// Fill single-cell holes: an empty cell with grounded neighbours on both sides (x or y) within one z step.
    pub fn fill_holes(&mut self) -> usize {
        let get = |c: &HashMap<(i32, i32, i32), (u32, f64)>, x: i32, y: i32, l: i32| c.get(&(x, y, l)).filter(|c| c.0 > 0).map(|c| c.1 / c.0 as f64);
        let mut add = vec![];
        for &(x, y, l) in self.cells.keys() { for (dx, dy) in [(1, 0), (0, 1)] {
            let (hx, hy) = (x + dx, y + dy);
            if self.cells.contains_key(&(hx, hy, l)) { continue; }
            if let (Some(a), Some(b)) = (get(&self.cells, x, y, l), get(&self.cells, x + 2 * dx, y + 2 * dy, l)) { if (a - b).abs() <= 20.0 { add.push((hx, hy, l, (a + b) / 2.0)); } }
        } }
        let n = add.len();
        for (x, y, l, z) in add { self.add(x, y, l, 1, z); }
        n
    }
    pub fn add(&mut self, cx: i32, cy: i32, l: i32, ng: u32, sz: f64) { let e = self.cells.entry((cx, cy, l)).or_insert((0, 0.0)); e.0 += ng; e.1 += sz; }
    fn key(x: f64, y: f64, z: f64) -> (i32, i32, i32) { ((x / 8.0).floor() as i32, (y / 8.0).floor() as i32, (z / 32.0).floor() as i32) }
    /// A cell with grounded samples at this xy whose floor is reachable from z: within a step when `grounded`,
    /// anywhere below z+20 when airborne. Upper/lower floors of the same xy do not merge.
    pub fn occupied(&self, x: f64, y: f64, z: f64, grounded: bool) -> bool {
        let (cx, cy, l) = Self::key(x, y, z);
        (l - 3..=l + 1).filter_map(|l| self.cells.get(&(cx, cy, l))).filter(|c| c.0 > 0).any(|c| {
            let f = c.1 / c.0 as f64; if grounded { (f - z).abs() <= self.ztol } else { f <= z + 20.0 } })
    }
    /// Mean grounded z of the nearest layer at this xy.
    pub fn floor(&self, x: f64, y: f64, z: f64) -> Option<f64> {
        let (cx, cy, l) = Self::key(x, y, z);
        (l - 1..=l + 1).filter_map(|l| self.cells.get(&(cx, cy, l))).filter(|c| c.0 > 0).map(|c| c.1 / c.0 as f64)
            .min_by(|a, b| (a - z).abs().partial_cmp(&(b - z).abs()).unwrap())
    }
}

/// Full tick: velocity, move, clamp into occupied cells (axis slide), floor following / landing.
pub fn advance(p: &Params, g: Option<&Grid>, s: &St, i: &Input) -> St {
    let (mut v, air) = step_vel(p, s, i);
    let mut pos = [s.pos[0] + v[0] * DT, s.pos[1] + v[1] * DT, s.pos[2] + v[2] * DT];
    if let Some(g) = g {
        let gr = s.grounded;
        if g.block && !g.occupied(pos[0], pos[1], s.pos[2], gr) {
            if g.occupied(pos[0], s.pos[1], s.pos[2], gr) { pos[1] = s.pos[1]; v[1] = 0.0; }
            else if g.occupied(s.pos[0], pos[1], s.pos[2], gr) { pos[0] = s.pos[0]; v[0] = 0.0; }
            else { pos[0] = s.pos[0]; pos[1] = s.pos[1]; v[0] = 0.0; v[1] = 0.0; }
        }
        if let Some(f) = g.floor(pos[0], pos[1], pos[2]) {
            if air { if v[2] <= 0.0 && pos[2] <= f { return St { pos: [pos[0], pos[1], f], vel: [v[0], v[1], 0.0], grounded: true }; } }
            else if f < s.pos[2] - 18.0 { return St { pos, vel: v, grounded: false }; } // walked off a ledge
            else { pos[2] = f; }
        }
    }
    St { pos, vel: v, grounded: !air }
}

/// Coordinate descent on `loss`: per-parameter multiplicative steps, halved when no move helps.
pub fn fit(loss: &dyn Fn(&Params) -> f64, p0: Params) -> (Params, f64) { fit_idx(loss, p0, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]) }
/// Same, moving only the parameters listed in `which` (indices into NAMES).
pub fn fit_idx(loss: &dyn Fn(&Params) -> f64, p0: Params, which: &[usize]) -> (Params, f64) {
    let mut x = p0.to_vec();
    let mut best = loss(&p0);
    let mut step = 0.1;
    while step > 1e-4 {
        let mut improved = false;
        for &k in which {
            for sgn in [1.0, -1.0] {
                let mut t = x;
                t[k] += sgn * step * x[k].abs().max(1e-3);
                let l = loss(&Params::from_vec(&t));
                if l < best { best = l; x = t; improved = true; break; }
            }
        }
        if !improved { step *= 0.5; }
    }
    (Params::from_vec(&x), best)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn straight_run_converges_to_maxspeed() {
        let (p, i) = (Params::default(), Input { fm: 1.0, yaw_deg: 30.0, maxspeed: 240.0, ..Default::default() });
        let mut s = St { pos: [0.0; 3], vel: [0.0; 3], grounded: true };
        for _ in 0..128 { s = advance(&p, None, &s, &i); }
        assert!((s.vel[0].hypot(s.vel[1]) - 240.0).abs() < 0.01, "{:?}", s.vel);
    }
}

// ---- Plan layer: segmenter (track -> waypoints) and follower (waypoints -> Input per tick). ----
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode { Run, Walk, Crouch }
/// Waypoint: arrive/dwell in ticks since plan start; yaw is the aim while dwelling.
#[derive(Clone, Copy, Debug)]
pub struct Wp { pub p: [f64; 3], pub arrive: u32, pub dwell: u32, pub mode: Mode, pub yaw: f64 }
/// One real tick of a track (index = tick since plan start).
#[derive(Clone, Copy, Debug)]
pub struct Pt { pub p: [f64; 3], pub speed: f64, pub yaw: f64, pub walk: bool, pub duck: f64 }

/// Segment a->b is walkable: sampled every 8u, centre and +-16u (player radius) sideways, on the sim's own grid.
fn visible(g: &Grid, a: [f64; 3], b: [f64; 3]) -> bool {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l = dx.hypot(dy);
    if l < 1e-9 { return true; }
    (0..=(l / 8.0).ceil() as usize).all(|i| {
        let f = (i as f64 * 8.0 / l).min(1.0);
        let (x, y, z) = (a[0] + dx * f, a[1] + dy * f, a[2] + (b[2] - a[2]) * f);
        g.occupied(x, y, z, true) // clearance 0: grid has only visited cells, side offsets over-blocked real paths
    })
}
fn dp(t: &[Pt], a: usize, b: usize, eps: f64, keep: &mut [bool], g: Option<&Grid>) {
    if b <= a + 1 { return; }
    let (ax, ay, dx, dy) = (t[a].p[0], t[a].p[1], t[b].p[0] - t[a].p[0], t[b].p[1] - t[a].p[1]);
    let l = dx.hypot(dy);
    let (mut m, mut mi) = (0.0, a);
    for i in a + 1..b {
        let (px, py) = (t[i].p[0] - ax, t[i].p[1] - ay);
        let d = if l < 1e-9 { px.hypot(py) } else { (px * dy - py * dx).abs() / l };
        if d > m { m = d; mi = i; }
    }
    let blocked = g.map_or(false, |g| !visible(g, t[a].p, t[b].p));
    if m > eps || blocked {
        if mi == a { mi = (a + b) / 2; } // shortcut: blocked straight track, split at midpoint; fine for eps sized gaps
        keep[mi] = true; dp(t, a, mi, eps, keep, g); dp(t, mi, b, eps, keep, g);
    }
}
fn mode_of(t: &[Pt], a: usize, b: usize) -> Mode {
    let n = (b - a + 1) as f64;
    if t[a..=b].iter().filter(|x| x.duck > 0.5).count() as f64 > n / 2.0 { Mode::Crouch }
    else if t[a..=b].iter().filter(|x| x.walk).count() as f64 > n / 2.0 { Mode::Walk } else { Mode::Run }
}
/// Douglas-Peucker on xy (eps units) plus a waypoint at the start of every hold (speed < 30 for >= 32 ticks).
pub fn segment(t: &[Pt], eps: f64) -> Vec<Wp> { segment_g(t, eps, None) }
/// Visibility-constrained segmenter: a simplification is kept only if the straight segment is walkable on `g`.
pub fn segment_g(t: &[Pt], eps: f64, g: Option<&Grid>) -> Vec<Wp> {
    if t.is_empty() { return vec![]; }
    let n = t.len();
    let mut keep = vec![false; n];
    keep[0] = true; keep[n - 1] = true;
    dp(t, 0, n - 1, eps, &mut keep, g);
    let mut dwell = vec![0u32; n];
    let mut i = 0;
    while i < n {
        if t[i].speed >= 30.0 { i += 1; continue; }
        let s = i;
        while i < n && t[i].speed < 30.0 { i += 1; }
        if i - s >= 32 {
            for k in s + 1..i { keep[k] = false; }
            keep[s] = true; dwell[s] = (i - s) as u32;
        }
    }
    let (mut out, mut prev) = (vec![], 0usize);
    for i in 0..n {
        if !keep[i] { continue; }
        let hold = dwell[i] > 0;
        let (m, yaw) = if hold { let e = i + dwell[i] as usize - 1; (mode_of(t, i, e), t[(i + e) / 2].yaw) }
                       else { (mode_of(t, prev.min(i), i), t[i].yaw) };
        out.push(Wp { p: t[i].p, arrive: i as u32, dwell: dwell[i], mode: m, yaw });
        prev = i;
    }
    out
}

/// Steers through a plan: heading to the next waypoint, paced so it arrives on time, braking into holds/the end.
pub struct Follower { pub plan: Vec<Wp>, pub k: usize }
impl Follower {
    pub fn new(plan: Vec<Wp>) -> Self { Follower { plan, k: 0 } }
    pub fn input(&mut self, t: u32, s: &St, p: &Params, maxspeed: f64) -> Input {
        let mut inp = Input { maxspeed, ..Default::default() };
        loop {
            let Some(w) = self.plan.get(self.k).copied() else { return inp };
            let (dx, dy) = (w.p[0] - s.pos[0], w.p[1] - s.pos[1]);
            let d = dx.hypot(dy);
            let last = self.k + 1 == self.plan.len();
            inp.walk = w.mode == Mode::Walk;
            inp.duck_amt = if w.mode == Mode::Crouch { 1.0 } else { 0.0 };
            if w.dwell > 0 && d < 8.0 {
                inp.yaw_deg = w.yaw;
                if t < w.arrive + w.dwell { return inp; }
                self.k += 1; continue;
            }
            if d < if last { 8.0 } else { 16.0 } && w.dwell == 0 { if last { inp.yaw_deg = w.yaw; return inp; } self.k += 1; continue; }
            inp.yaw_deg = dy.atan2(dx).to_degrees();
            let sp = s.vel[0].hypot(s.vel[1]);
            let mut cap = if w.arrive > t { d / ((w.arrive - t) as f64 * DT) } else { f64::INFINITY };
            if w.dwell > 0 || last { cap = cap.min(p.friction * d); }
            if sp < cap { inp.fm = 1.0; }
            return inp;
        }
    }
}

/// A* on the walkable grid (8u cells, 8-neighbour) from a to b; returns cell-centre xy points ending at b. Falls back to [b].
pub fn astar(g: &Grid, a: [f64; 3], b: [f64; 3]) -> Vec<[f64; 2]> {
    use std::collections::BinaryHeap;
    use std::cmp::Reverse;
    let c = |x: f64| (x / 8.0).floor() as i32;
    let (s, goal) = ((c(a[0]), c(a[1])), (c(b[0]), c(b[1])));
    let h = |n: (i32, i32)| { let (dx, dy) = ((n.0 - goal.0).abs() as f64, (n.1 - goal.1).abs() as f64); 8.0 * (dx + dy + (std::f64::consts::SQRT_2 - 2.0) * dx.min(dy)) };
    let mut best: HashMap<(i32, i32), (f64, f64, (i32, i32))> = HashMap::new(); // g, z, parent
    let mut heap = BinaryHeap::new();
    best.insert(s, (0.0, a[2], s));
    heap.push(Reverse(((h(s) * 10.0) as i64, s)));
    let mut n = 0;
    while let Some(Reverse((_, u))) = heap.pop() {
        n += 1; if n > 40000 { break; }
        let (gu, zu, _) = best[&u];
        if (u.0 - goal.0).abs() <= 1 && (u.1 - goal.1).abs() <= 1 {
            let mut p = vec![[b[0], b[1]]]; let mut v = u;
            while v != s { p.push([v.0 as f64 * 8.0 + 4.0, v.1 as f64 * 8.0 + 4.0]); v = best[&v].2; }
            p.reverse(); return p;
        }
        for dx in -1..=1 { for dy in -1..=1 {
            if dx == 0 && dy == 0 { continue; }
            let v = (u.0 + dx, u.1 + dy);
            let (x, y) = (v.0 as f64 * 8.0 + 4.0, v.1 as f64 * 8.0 + 4.0);
            if !g.occupied(x, y, zu, true) { continue; }
            let gv = gu + if dx != 0 && dy != 0 { 8.0 * std::f64::consts::SQRT_2 } else { 8.0 };
            if best.get(&v).map_or(true, |e| gv < e.0) {
                best.insert(v, (gv, g.floor(x, y, zu).unwrap_or(zu), u));
                heap.push(Reverse((((gv + h(v)) * 10.0) as i64, v)));
            }
        } }
    }
    vec![[b[0], b[1]]]
}

/// Follower v2: A* path between waypoints, pure pursuit (48u lookahead), run when behind schedule, wait when ahead.
pub struct Follower2 { pub plan: Vec<Wp>, pub k: usize, pub path: Vec<[f64; 2]>, pub pi: usize, pk: usize, slow: u32, rec: u32, rt: [f64; 2] }
impl Follower2 {
    pub fn new(plan: Vec<Wp>) -> Self { Follower2 { plan, k: 0, path: vec![], pi: 0, pk: usize::MAX, slow: 0, rec: 0, rt: [0.0; 2] } }
    /// Time-indexed pursuit: aim at the plan position LEAD ticks ahead; throttle only if that point is farther than one tick of travel.
    pub fn input(&mut self, t: u32, s: &St, _p: &Params, maxspeed: f64, _g: Option<&Grid>) -> Input {
        const LEAD: u32 = 5;
        let mut inp = Input { maxspeed, ..Default::default() };
        let n = self.plan.len();
        if n == 0 { return inp; }
        let pos_at = |tau: u32| -> [f64; 2] {
            let i = self.plan.partition_point(|w| w.arrive <= tau);
            if i == 0 { return [self.plan[0].p[0], self.plan[0].p[1]]; }
            let a = &self.plan[i - 1];
            if i == n || tau <= a.arrive + a.dwell { return [a.p[0], a.p[1]]; }
            let b = &self.plan[i];
            let f = (tau - a.arrive - a.dwell) as f64 / (b.arrive - a.arrive - a.dwell).max(1) as f64;
            [a.p[0] + (b.p[0] - a.p[0]) * f, a.p[1] + (b.p[1] - a.p[1]) * f]
        };
        let i = self.plan.partition_point(|w| w.arrive <= t).saturating_sub(1);
        self.k = i;
        let (cur, nxt) = (self.plan[i], self.plan[(i + 1).min(n - 1)]);
        let m = if i + 1 < n && t >= cur.arrive + cur.dwell { nxt.mode } else { cur.mode };
        inp.walk = m == Mode::Walk;
        inp.duck_amt = if m == Mode::Crouch { 1.0 } else { 0.0 };
        let tgt = pos_at(t + LEAD);
        let (dx, dy) = (tgt[0] - s.pos[0], tgt[1] - s.pos[1]);
        let d = dx.hypot(dy);
        let holding = t < cur.arrive + cur.dwell || i + 1 == n;
        if holding && (cur.p[0] - s.pos[0]).hypot(cur.p[1] - s.pos[1]) < 8.0 { inp.yaw_deg = cur.yaw; return inp; }
        // steer the velocity, not the position: wish = 2*v_desired - v (lead-compensated)
        let k = 1.0 / (LEAD as f64 * DT);
        let (wx, wy) = (2.0 * dx * k - s.vel[0], 2.0 * dy * k - s.vel[1]);
        inp.yaw_deg = if wx.hypot(wy) > 1e-6 { wy.atan2(wx).to_degrees() } else { dy.atan2(dx).to_degrees() };
        if d > s.vel[0].hypot(s.vel[1]) * DT { inp.fm = 1.0; }
        inp
    }
}

/// Shared rollout pieces (moverr and segment must drive the engine identically).
/// Start state from a recorded row; a >400u/s xy velocity is round-start garbage, so zero it.
pub fn start_state(pos: [f64; 3], vel: [f64; 3], grounded: bool) -> St {
    St { pos, vel: if vel[0].hypot(vel[1]) > 400.0 { [0.0; 3] } else { vel }, grounded }
}
/// Recorded flags to engine input. `k` = flags row supplying keys, `d` = flags row supplying scoped; yaw already lag-selected.
pub fn input_from(k: u16, d: u16, yaw_deg: f64, duck_amt: f64, maxspeed: f64) -> Input {
    let b = |f: u16, i: u16| (f >> i & 1) as i32 as f64;
    Input { fm: b(k, 2) - b(k, 3), sm: b(k, 5) - b(k, 4), yaw_deg, jump: k >> 6 & 1 == 1, walk: k >> 8 & 1 == 1, duck_amt, scoped: d >> 1 & 1 == 1, maxspeed }
}
/// One rollout tick: engine advance, freeze (keys held, no movement), then block moves into another alive player.
pub fn roll_step(p: &Params, g: Option<&Grid>, s: &St, inp: &Input, frozen: bool, pid: u8, others: Option<&Vec<(u8, [f64; 3])>>) -> St {
    let prev = s.pos;
    let mut n = advance(p, g, s, inp);
    if frozen { n.pos = prev; n.vel = [0.0; 3]; }
    if let Some(os) = others {
        for &(o, op) in os { if o == pid { continue; }
            let (dn, dp) = ((n.pos[0] - op[0]).hypot(n.pos[1] - op[1]), (prev[0] - op[0]).hypot(prev[1] - op[1]));
            if dn < 32.0 && dn < dp && (n.pos[2] - op[2]).abs() < 72.0 { n.pos[0] = prev[0]; n.pos[1] = prev[1]; n.vel[0] = 0.0; n.vel[1] = 0.0; break; } }
    }
    n
}

#[cfg(test)]
mod plan_tests {
    use super::*;
    /// L-shaped track at 150 u/s with a 40-tick hold at the corner: segment, then follow, stays within 16u.
    #[test]
    fn l_path_segment_follow_within_16u() {
        let (mut tr, v) = (vec![], 150.0 * DT);
        let pt = |x: f64, y: f64, sp: f64, yaw: f64| Pt { p: [x, y, 0.0], speed: sp, yaw, walk: false, duck: 0.0 };
        for i in 0..=((400.0 / v) as usize) { tr.push(pt(i as f64 * v, 0.0, 150.0, 0.0)); }
        for _ in 0..40 { tr.push(pt(400.0, 0.0, 0.0, 90.0)); }
        for i in 1..=((400.0 / v) as usize) { tr.push(pt(400.0, i as f64 * v, 150.0, 90.0)); }
        let plan = segment(&tr, 24.0);
        assert_eq!(plan.len(), 3, "{:?}", plan);
        assert_eq!(plan[1].dwell, 40);
        let (p, mut f) = (Params::from_vec(&[2.2736, 29.2435, 1.9381, 58.6085, 0.5199, 0.3398, 0.5, 264.0352, 767.9955, 30.0]), Follower::new(plan));
        let mut s = St { pos: [0.0; 3], vel: [0.0; 3], grounded: true };
        let mut worst: f64 = 0.0;
        for t in 0..tr.len() as u32 + 128 {
            let i = f.input(t, &s, &p, 250.0);
            s = advance(&p, None, &s, &i);
            worst = worst.max(if s.pos[1] > 0.0 { (s.pos[0] - 400.0).abs() } else { s.pos[1].abs() }.min(if s.pos[0] < 400.0 { s.pos[1].abs() } else { (s.pos[0] - 400.0).abs() }));
        }
        assert!(worst < 16.0, "path dev {worst}");
        assert!(((s.pos[0] - 400.0).hypot(s.pos[1] - 400.0)) < 16.0, "end {:?}", s.pos);
    }

    /// Engine-generated track (run, turn, run, walk) followed from a dense plan, then from segment_g(24).
    fn synth() -> (Vec<Pt>, Params) {
        let p = Params::from_vec(&[2.2736, 29.2435, 1.9381, 58.6085, 0.5199, 0.3398, 0.5, 264.0352, 767.9955, 30.0]);
        let mut s = St { pos: [0.0; 3], vel: [0.0; 3], grounded: true };
        let mut tr = vec![Pt { p: s.pos, speed: 0.0, yaw: 0.0, walk: false, duck: 0.0 }];
        for i in 0..120 {
            let (yaw, walk) = (if i < 40 { 0.0 } else if i < 50 { 9.0 * (i - 39) as f64 } else { 90.0 }, i >= 90);
            s = advance(&p, None, &s, &Input { fm: 1.0, yaw_deg: yaw, walk, maxspeed: 250.0, ..Default::default() });
            tr.push(Pt { p: s.pos, speed: s.vel[0].hypot(s.vel[1]), yaw, walk, duck: 0.0 });
        }
        (tr, p)
    }
    fn follow_err(tr: &[Pt], plan: Vec<Wp>, p: &Params) -> f64 {
        let (mut f, mut s, mut worst) = (Follower2::new(plan), St { pos: [0.0; 3], vel: [0.0; 3], grounded: true }, 0.0f64);
        for t in 0..tr.len() - 1 {
            let i = f.input(t as u32, &s, p, 250.0, None);
            s = advance(p, None, &s, &i);
            worst = worst.max((s.pos[0] - tr[t + 1].p[0]).hypot(s.pos[1] - tr[t + 1].p[1]));
        }
        worst
    }
    #[test]
    fn follower2_dense_plan_within_16u() {
        let (tr, p) = synth();
        let plan: Vec<Wp> = tr.iter().enumerate().map(|(i, x)| Wp { p: x.p, arrive: i as u32, dwell: 0, mode: if x.walk { Mode::Walk } else { Mode::Run }, yaw: x.yaw }).collect();
        let w = follow_err(&tr, plan, &p);
        assert!(w <= 16.0, "dense max err {w}");
    }
    #[test]
    fn follower2_segment_g_eps24_within_32u() {
        let (tr, p) = synth();
        let plan = segment_g(&tr, 24.0, None);
        let w = follow_err(&tr, plan.clone(), &p);
        assert!(w <= 32.0, "eps24 max err {w} plan {}", plan.len());
    }
}
