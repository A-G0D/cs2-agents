// Counterslap game core: world, physics, shots, rounds. Native-testable; lib.rs holds the raw ABI.
use crate::bot::Bot;
use sim::duel::{Model, DIST, HB, NJ, NOWN};
use sim::json::{self, J};
use sim::sim::Rng;

// f32 wrappers over the deterministic sim::dmath maths (f32 -> f64 -> f32 at each call).
pub fn hypot32(a: f32, b: f32) -> f32 { sim::dmath::hypot(a as f64, b as f64) as f32 }
pub fn atan2_32(y: f32, x: f32) -> f32 { sim::dmath::atan2(y as f64, x as f64) as f32 }
pub fn sin32(a: f32) -> f32 { sim::dmath::sin(a as f64) as f32 }
pub fn cos32(a: f32) -> f32 { sim::dmath::cos(a as f64) as f32 }
pub fn powi32(a: f32, n: i32) -> f32 { sim::dmath::powi(a as f64, n) as f32 }
// Same draws and formula as sim::sim::Rng::norm, computed through sim::dmath.
pub fn norm_dm(rng: &mut Rng) -> f32 { let u = rng.f().max(1e-7); let v = rng.f(); ((-2.0 * sim::dmath::ln(u as f64)).sqrt() * sim::dmath::cos(6.2831853 * v as f64)) as f32 }

pub const W: f32 = 2400.0;
pub const H: f32 = 1350.0;
pub const R: f32 = 16.0;
pub const DT: f32 = 1.0 / 64.0;
pub const TOP_RUN: f32 = 215.0;
pub const TOP_WALK: f32 = 143.0; // shortcut: walk top speed = the solver's speed level 2, upgrade with a measured walk speed
pub const TOP_CROUCH: f32 = 72.0; // solver's crouch level (shots.json K2 crouched p95 is 76)
pub const MAG: u32 = 30; // shortcut: magazine and 2 s reload are guessed, the solver has no ammo
pub const RELOAD: u32 = 128;
pub const SPAWN: [(f32, f32); 2] = [(150.0, 675.0), (2250.0, 675.0)];
pub const SIGHT_DELAY: u32 = 13; // shortcut: 0.20 s first-shot and aim-settle delay after sight onset, shots.json has no measured sight-to-first-shot delay, upgrade when one is measured
pub const ROUND_CAP: u32 = 64 * 45; // shortcut: a fight with no kill after 45 s is a draw, upgrade when the page wants sudden death
const BINS: [&str; 6] = ["0-250", "250-500", "500-1000", "1000-1500", "1500-2500", "2500-99999"];
const DBIN: [&str; 3] = ["250-500", "500-1000", "1500-2500"];

fn pool(c: &J, k: &str) -> [f64; 6] { // same pooling as the solver's Model::load, which keeps it private
    let get = |b: &str| -> (f64, f64, bool) { let a = c.get(b).get("armored").get(k); let n = a.get("n").f(); let m = a.get("mean"); (m.f() * n, n, n >= 30.0 && !m.f().is_nan()) };
    let (mut sn, mut sd) = (0.0, 0.0);
    for b in BINS { let (x, n, _) = get(b); if n > 0.0 && !x.is_nan() { sn += x; sd += n; } }
    let mut o = [sn / sd; 6];
    for (i, b) in BINS.iter().enumerate() { let (x, n, ok) = get(b); if ok { o[i] = x / n; } }
    o
}

pub struct Params { pub m: Model, pub gap: f32, pub hd: [f32; 3], pub od: [f32; 3], pub accel: f32, pub decel: f32 }
impl Params {
    pub fn load() -> Result<Params, String> {
        let s = include_str!("../shots.json");
        let m = Model::parse(s)?; let j = json::parse(s)?; let t = j.get("tables");
        let gap = t.get("T6_burst_gap").get("rifle").get("median").f() as f32;
        let t6 = t.get("T6").get("rifle"); let (hd, od) = (pool(t6, "head_dmg"), pool(t6, "other_dmg"));
        let (mut h3, mut o3) = ([0f32; 3], [0f32; 3]);
        for d in 0..3 { let bi = BINS.iter().position(|b| *b == DBIN[d]).unwrap(); h3[d] = hd[bi] as f32; o3[d] = od[bi] as f32; }
        let k2 = t.get("K2");
        let decel = (160.0 / k2.get("stop_200_to_40").get("median").f()) as f32; // linear friction: 200 -> 40 in the table's median time
        let accel = (180.0 / k2.get("start_20_to_200").get("median").f()) as f32;
        if !(gap >= 1.0) || !decel.is_finite() || !accel.is_finite() || !h3[0].is_finite() { return Err("bad shots.json".into()); }
        Ok(Params { m, gap, hd: h3, od: o3, accel, decel })
    }
}

pub struct Policy { pub data: Vec<u8>, pub looks: std::cell::Cell<u32>, pub misses: std::cell::Cell<u32>, pub first: std::cell::RefCell<Vec<String>> } // misses = sentinel (0xFF) lookups
const HDR: usize = 24;
impl Policy {
    /// 0 ok, -1 bad header, version or length, -2 HB mismatch. Version 2: 4-byte rows (top-3 actions at 3 bits, two probability bytes, 0xFF 0xFF = unsolved).
    pub fn new(data: Vec<u8>) -> Result<Policy, i32> {
        let tl = HDR + 4 * NJ;
        if data.len() != 3 * tl { return Err(-1); }
        let u = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as usize;
        for t in 0..3 {
            let o = t * tl;
            if &data[o..o + 4] != b"CSLP" || u(o + 4) != 2 { return Err(-1); }
            if u(o + 8) != HB { return Err(-2); }
            if u(o + 12) != NOWN || u(o + 16) != t || u(o + 20) != NJ { return Err(-1); }
        }
        Ok(Policy { data, looks: Default::default(), misses: Default::default(), first: Default::default() })
    }
    pub fn get(&self, d: usize, gi: usize) -> [u8; 4] { let o = d * (HDR + 4 * NJ) + HDR + 4 * gi; [self.data[o], self.data[o + 1], self.data[o + 2], self.data[o + 3]] }
}

pub fn dpool(d: f32) -> usize { if d < 520.0 { 0 } else if d < 1342.0 { 1 } else { 2 } } // log midpoints of 300 / 900 / 2000
pub fn erf(x: f64) -> f64 { let s = x.signum(); let x = x.abs(); let t = 1.0 / (1.0 + 0.3275911 * x); s * (1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * sim::dmath::exp((-x * x))) }
pub fn erfinv(p: f64) -> f64 { let (mut lo, mut hi) = (0.0, 6.0); for _ in 0..50 { let m = 0.5 * (lo + hi); if erf(m) < p { lo = m } else { hi = m } } 0.5 * (lo + hi) }
pub fn bin_of(n: u32) -> usize { if n <= 2 { 0 } else if n <= 5 { 1 } else if n <= 10 { 2 } else { 3 } } // shot ordinal -> K1c/T5c burst bin

pub struct Map { pub blocks: Vec<[f32; 4]>, pub pass: Vec<bool> }
// shortcut: a chosen value, not measured; footsteps are heard inside this range, upgrade with a measured audibility curve
pub const HEAR_STEP: f32 = 1100.0;
pub const GC: f32 = 40.0; // shortcut: 40-unit navigation grid, upgrade for tighter corridors
pub const GX: usize = 60;
pub const GY: usize = 34;
fn seg_hit(b: &[f32; 4], ox: f32, oy: f32, dx: f32, dy: f32, tmax: f32) -> Option<f32> {
    let (mut t0, mut t1) = (0.0f32, tmax);
    for (o, d, lo, hi) in [(ox, dx, b[0], b[2]), (oy, dy, b[1], b[3])] {
        if d.abs() < 1e-9 { if o < lo || o > hi { return None; } } else {
            let (mut a, mut c) = ((lo - o) / d, (hi - o) / d); if a > c { std::mem::swap(&mut a, &mut c); }
            t0 = t0.max(a); t1 = t1.min(c); if t0 > t1 { return None; }
        }
    }
    Some(t0)
}
impl Map {
    pub fn new() -> Map {
        // original layout, point-symmetric about (1200, 675): six blocks and their mirrors
        let base: [[f32; 4]; 6] = [[500.0, 150.0, 560.0, 550.0], [300.0, 800.0, 700.0, 860.0], [900.0, 400.0, 1000.0, 700.0], [1000.0, 900.0, 1350.0, 950.0], [700.0, 1100.0, 800.0, 1300.0], [1150.0, 150.0, 1250.0, 350.0]];
        let mut blocks = base.to_vec();
        for b in base { blocks.push([W - b[2], H - b[3], W - b[0], H - b[1]]); }
        let mut m = Map { blocks, pass: vec![] };
        m.pass = (0..GX * GY).map(|i| { let (x, y) = ((i % GX) as f32 * GC + GC / 2.0, (i / GX) as f32 * GC + GC / 2.0); m.clear(x, y, R + 4.0) }).collect();
        m
    }
    pub fn clear(&self, x: f32, y: f32, r: f32) -> bool {
        x >= r && x <= W - r && y >= r && y <= H - r && self.blocks.iter().all(|b| { let (cx, cy) = (x.clamp(b[0], b[2]), y.clamp(b[1], b[3])); powi32((x - cx), 2) + powi32((y - cy), 2) >= r * r })
    }
    pub fn ray_wall(&self, ox: f32, oy: f32, dx: f32, dy: f32) -> f32 {
        let mut t = f32::INFINITY;
        if dx > 1e-9 { t = t.min((W - ox) / dx) } else if dx < -1e-9 { t = t.min(-ox / dx) }
        if dy > 1e-9 { t = t.min((H - oy) / dy) } else if dy < -1e-9 { t = t.min(-oy / dy) }
        for b in &self.blocks { if let Some(h) = seg_hit(b, ox, oy, dx, dy, t) { t = t.min(h); } }
        t
    }
    pub fn los(&self, a: (f32, f32), b: (f32, f32)) -> bool {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1); let l = hypot32(dx, dy); if l < 1e-6 { return true; }
        self.blocks.iter().all(|k| seg_hit(k, a.0, a.1, dx / l, dy / l, l).is_none())
    }
    /// Push a circle out of blocks and the arena edge, removing the velocity component into the surface (slide).
    pub fn slide(&self, p: &mut (f32, f32), v: &mut (f32, f32)) {
        for _ in 0..3 {
            for b in &self.blocks {
                let (cx, cy) = (p.0.clamp(b[0], b[2]), p.1.clamp(b[1], b[3])); let (dx, dy) = (p.0 - cx, p.1 - cy); let d2 = dx * dx + dy * dy;
                if d2 >= R * R { continue; }
                let (nx, ny, pen) = if d2 > 1e-12 { let d = d2.sqrt(); (dx / d, dy / d, R - d) } else {
                    let c = [(p.0 - b[0], -1.0, 0.0), (b[2] - p.0, 1.0, 0.0), (p.1 - b[1], 0.0, -1.0), (b[3] - p.1, 0.0, 1.0)];
                    let m = c.iter().fold(c[0], |a, k| if k.0 < a.0 { *k } else { a }); (m.1, m.2, m.0 + R) };
                p.0 += nx * pen; p.1 += ny * pen;
                let vn = v.0 * nx + v.1 * ny; if vn < 0.0 { v.0 -= vn * nx; v.1 -= vn * ny; }
            }
            for (c, lo, hi, n) in [(0usize, R, W - R, 0), (1, R, H - R, 1)] {
                let q = if n == 0 { &mut p.0 } else { &mut p.1 }; let w = if c == 0 { &mut v.0 } else { &mut v.1 };
                if *q < lo { *q = lo; if *w < 0.0 { *w = 0.0 } } else if *q > hi { *q = hi; if *w > 0.0 { *w = 0.0 } }
            }
        }
    }
}

#[derive(Clone, Copy, Default)] pub struct Input { pub mx: f32, pub my: f32, pub aim: f32, pub btn: u32 }
#[derive(Clone, Copy, Default)] pub struct Cmd { pub vx: f32, pub vy: f32, pub aim: f32, pub crouch: bool, pub fire: bool, pub reload: bool }
impl Cmd {
    pub fn from_input(i: &Input) -> Cmd {
        let crouch = i.btn & 2 != 0; let top = if crouch { TOP_CROUCH } else if i.btn & 4 != 0 { TOP_WALK } else { TOP_RUN };
        let (mx, my) = (if i.mx.is_finite() { i.mx } else { 0.0 }, if i.my.is_finite() { i.my } else { 0.0 }); let m = hypot32(mx, my).max(1.0);
        Cmd { vx: mx / m * top, vy: my / m * top, aim: if i.aim.is_finite() { i.aim } else { 0.0 }, crouch, fire: i.btn & 1 != 0, reload: i.btn & 8 != 0 }
    }
}

#[derive(Clone, Default)]
pub struct Ent { pub x: f32, pub y: f32, pub yaw: f32, pub vx: f32, pub vy: f32, pub hp: f32, pub crouch: bool, pub ammo: u32, pub reload: u32, pub alive: bool, pub sees: bool, pub bc: u32, pub idle: u32, pub cd: f32, pub seen: u32, pub want: bool, pub rq: u32, pub heard: bool }
impl Ent { pub fn speed(&self) -> f32 { hypot32(self.vx, self.vy) } }

pub struct Game {
    pub p: Params, pub map: Map, pub pol: Option<Policy>, pub e: [Ent; 2], pub bots: [Option<Bot>; 2], pub rng: Rng,
    pub tk: u32, pub phase: u8, pub left: u32, pub live_ticks: u32, pub score: [u32; 2], pub winner: i32, pub round: u32, pub rounds_done: u32, pub draws: u32,
    pub freeze: u32, pub pause: u32, pub ev: Vec<[f32; 8]>, pub seed: u32,
}
impl Game {
    pub fn new(seed: u32, pol: Option<Policy>) -> Game {
        let mut g = Game { p: Params::load().unwrap(), map: Map::new(), pol, e: [Ent::default(), Ent::default()], bots: [None, Some(Bot::new(seed * 2 + 1))], rng: Rng::new(seed as u64),
            tk: 0, phase: 0, left: 0, live_ticks: 0, score: [0; 2], winner: -1, round: 0, rounds_done: 0, draws: 0, freeze: 64 * 3, pause: 64 * 2, ev: vec![], seed };
        g.new_round(); g
    }
    pub fn new_round(&mut self) {
        for s in 0..2 {
            let sp = SPAWN[(self.round as usize + s) % 2]; let o = SPAWN[(self.round as usize + s + 1) % 2];
            self.e[s] = Ent { x: sp.0, y: sp.1, yaw: atan2_32((o.1 - sp.1), o.0 - sp.0), hp: 100.0, ammo: MAG, alive: true, cd: self.p.gap, idle: 99, ..Ent::default() };
            if let Some(b) = &mut self.bots[s] { b.reset((o.0, o.1)); }
        }
        self.round += 1; self.live_ticks = 0;
        if self.freeze == 0 { self.phase = 1; } else { self.phase = 0; self.left = self.freeze; }
    }
    fn push_ev(&mut self, t: f32, s: usize, a: (f32, f32), b: (f32, f32), flag: f32) { self.ev.push([t, self.tk as f32, s as f32, a.0, a.1, b.0, b.1, flag]); }
    pub fn tick(&mut self, inp: Input) {
        self.tk += 1; let tk = self.tk; self.ev.retain(|e| tk.saturating_sub(e[1] as u32) < 16);
        let mut cmd = [Cmd::default(); 2];
        for s in 0..2 { if let Some(mut b) = self.bots[s].take() { cmd[s] = b.think(self, s); self.bots[s] = Some(b); } else { cmd[s] = Cmd::from_input(&inp); } }
        let frozen = self.phase != 1;
        let (acc, dec) = (self.p.accel, self.p.decel);
        for s in 0..2 {
            let c = cmd[s]; let e = &mut self.e[s]; if !e.alive { continue; }
            e.yaw = c.aim;
            if frozen { e.vx = 0.0; e.vy = 0.0; continue; }
            e.want = c.crouch; if e.want == e.crouch { e.rq = 0; } else { if e.rq == 0 { e.rq = tk; } if tk - e.rq >= 8 { e.crouch = e.want; e.rq = 0; } } // a toggle completes 8 ticks after the request
            let (mut dx, mut dy) = (c.vx, c.vy); let m = hypot32(dx, dy); let cap = if e.crouch || e.want { TOP_CROUCH } else { TOP_RUN };
            if m > cap { dx *= cap / m; dy *= cap / m; }
            let (ex, ey) = (dx - e.vx, dy - e.vy); let el = hypot32(ex, ey); let lim = (if hypot32(dx, dy) > e.speed() { acc } else { dec }) * DT;
            if el <= lim { e.vx = dx; e.vy = dy; } else { e.vx += ex / el * lim; e.vy += ey / el * lim; }
            let mut p = (e.x + e.vx * DT, e.y + e.vy * DT); let mut v = (e.vx, e.vy);
            self.map.slide(&mut p, &mut v); e.x = p.0; e.y = p.1; e.vx = v.0; e.vy = v.1;
        }
        if self.phase == 1 {
            self.live_ticks += 1;
            let mut hits: Vec<(usize, f32)> = vec![];
            for s in 0..2 {
                { let e = &mut self.e[s]; e.cd = (e.cd + 1.0).min(self.p.gap + 1.0); e.idle = (e.idle + 1).min(255); if e.reload > 0 { e.reload -= 1; if e.reload == 0 { e.ammo = MAG; } } }
                if !self.e[s].alive { continue; }
                if (cmd[s].reload || self.e[s].ammo == 0) && self.e[s].reload == 0 && self.e[s].ammo < MAG { self.e[s].reload = RELOAD; }
                if cmd[s].fire && self.e[s].reload == 0 && self.e[s].ammo > 0 && self.e[s].cd >= self.p.gap { if let Some(h) = self.shoot(s) { hits.push(h); } }
                if self.e[s].idle >= 16 { self.e[s].bc = 0; } // burst decays after two idle solver steps
            }
            for s in 0..2 { let (a, b) = (&self.e[s], &self.e[1 - s]); let h = a.alive && ((a.speed() > TOP_WALK + 1.0 && hypot32((a.x - b.x), a.y - b.y) <= HEAR_STEP) || a.idle == 0); self.e[s].heard = h; } // idle 0 = fired this tick
            for (v, dmg) in hits { self.e[v].hp = (self.e[v].hp - dmg).max(0.0); }
            let dead: Vec<usize> = (0..2).filter(|&s| self.e[s].alive && self.e[s].hp <= 0.0).collect();
            for &s in &dead { self.e[s].alive = false; let (a, b) = ((self.e[1 - s].x, self.e[1 - s].y), (self.e[s].x, self.e[s].y)); self.push_ev(3.0, 1 - s, a, b, 0.0); }
            if !self.e[0].alive || !self.e[1].alive || self.live_ticks >= ROUND_CAP { self.end_round(); }
        } else {
            for e in &mut self.e { e.heard = false; }
            if self.left > 0 { self.left -= 1; if self.left == 0 { if self.phase == 0 { self.phase = 1; } else { self.new_round(); } } }
        }
        self.refresh_sight();
    }
    fn end_round(&mut self) {
        self.winner = match (self.e[0].alive, self.e[1].alive) { (true, false) => 0, (false, true) => 1, _ => -1 };
        if self.winner >= 0 { self.score[self.winner as usize] += 1; } else { self.draws += 1; }
        self.rounds_done += 1; self.phase = 2; self.left = self.pause; if self.pause == 0 { self.new_round(); }
    }
    pub fn refresh_sight(&mut self) {
        let s = self.e[0].alive && self.e[1].alive && self.map.los((self.e[0].x, self.e[0].y), (self.e[1].x, self.e[1].y));
        for e in &mut self.e { e.sees = s; e.seen = if s { e.seen + 1 } else { 0 }; }
    }
    /// Angular error sigma (radians) of a shot by `a` at `t` from `dist` units.
    fn sigma(&self, a: &Ent, t: &Ent, dist: f32) -> f64 {
        let (dx, dy) = (t.x - a.x, t.y - a.y); let l = hypot32(dx, dy).max(1e-3);
        let cross = (t.vx * dy / l - t.vy * dx / l).abs() as f64; let bin = bin_of(a.bc + 1);
        let p = self.p.m.hit_p(0, dist as f64, a.speed() as f64, a.crouch, cross, t.crouch, bin).clamp(1e-6, 1.0 - 1e-9);
        let theta = sim::dmath::asin(((R / dist).min(1.0) as f64)); // exact half-angle of the circle (atan(16/d) is the angle to the centre-to-edge point, not the tangent, and understates it by < 0.1% at 300)
        theta / (std::f64::consts::SQRT_2 * erfinv(p))
    }
    /// One shot, identical for every shooter: gaussian angular error whose sigma makes a centre-aimed shot hit the 16-unit circle with exactly Model::hit_p.
    fn shoot(&mut self, s: usize) -> Option<(usize, f32)> {
        let (a, t) = (self.e[s].clone(), self.e[1 - s].clone());
        let (dx, dy) = (t.x - a.x, t.y - a.y); let dist = hypot32(dx, dy).max(1e-3); let (ux, uy) = (dx / dist, dy / dist);
        let cross = (t.vx * uy - t.vy * ux).abs() as f64; let bin = bin_of(a.bc + 1);
        let sigma = self.sigma(&a, &t, dist);
        let yaw = a.yaw + (norm_dm(&mut self.rng) as f64 * sigma) as f32; let (rx, ry) = (cos32(yaw), sin32(yaw));
        let tw = self.map.ray_wall(a.x, a.y, rx, ry);
        let (fx, fy) = (t.x - a.x, t.y - a.y); let b = fx * rx + fy * ry; let perp2 = fx * fx + fy * fy - b * b;
        let tc = if t.alive && b > 0.0 && perp2 <= R * R { b - (R * R - perp2).sqrt() } else { f32::INFINITY };
        { let e = &mut self.e[s]; e.cd -= self.p.gap; e.idle = 0; e.bc += 1; e.ammo -= 1; }
        let o = (a.x, a.y);
        if tc < tw {
            let d = dpool(dist);
            let head = (self.rng.f() as f64) < self.p.m.head_p(0, d, cross, t.crouch, a.crouch, bin);
            let end = (a.x + rx * tc, a.y + ry * tc);
            self.push_ev(1.0, s, o, end, 0.0); self.push_ev(2.0, s, o, end, if head { 1.0 } else { 0.0 });
            Some((1 - s, if head { self.p.hd[d] } else { self.p.od[d] }))
        } else { self.push_ev(1.0, s, o, (a.x + rx * tw, a.y + ry * tw), 2.0); None }
    }
    pub fn write_state(&self, o: &mut [f32]) {
        o.fill(0.0);
        o[0] = self.tk as f32; o[1] = self.phase as f32; o[2] = (if self.phase == 1 { self.live_ticks } else { self.left }) as f32 / 64.0; o[3] = self.score[0] as f32; o[4] = self.score[1] as f32; o[5] = self.winner as f32;
        for s in 0..2 {
            let (e, b) = (&self.e[s], 8 + 16 * s);
            o[b..b + 12].copy_from_slice(&[e.x, e.y, e.yaw, e.vx, e.vy, e.hp.max(0.0), e.crouch as u8 as f32, e.ammo as f32, e.reload as f32 / 64.0, e.alive as u8 as f32, e.sees as u8 as f32, e.bc as f32]);
            o[b + 12] = self.sigma(e, &self.e[1 - s], if e.sees { hypot32((self.e[1 - s].x - e.x), self.e[1 - s].y - e.y) } else { 900.0 }) as f32;
            o[b + 13] = e.heard as u8 as f32;
        }
        let ev = &self.ev[self.ev.len().saturating_sub(32)..]; o[40] = ev.len() as f32;
        for (i, e) in ev.iter().enumerate() { o[41 + 8 * i..49 + 8 * i].copy_from_slice(e); }
    }
}
pub const STATE_LEN: usize = 8 + 32 + 1 + 256;
