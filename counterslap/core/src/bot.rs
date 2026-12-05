// Bot: reads the solved duel policy every 8 ticks (one solver step) and turns the action into movement and fire.
use crate::game::*;
use sim::duel::{gidx, Own, HB};
use sim::duel::DIST;
use sim::sim::Rng;

const SPDL: [f32; 4] = [0.0, 72.0, 143.0, 215.0];
pub struct Bot { rng: Rng, last: (f32, f32), act: usize, flip: f32, hold: u32, goal: Option<(f32, f32)>, dir: (f32, f32), crouch: bool, sp: usize, arrived: bool, start: u32, wp: Vec<(f32, f32)>, ord: Vec<usize>, wi: usize }

fn own(g: &Game, s: usize, other: usize) -> Own {
    let e = &g.e[s];
    let mut sp = (0..4).min_by_key(|&i| ((SPDL[i] - e.speed()).abs() * 10.0) as i32).unwrap();
    if e.crouch { sp = sp.min(1); } // crouched speed is capped at 72, the largest valid bin
    let bin = bin_of(e.bc.max(1)); // burst bin of the last shot
    let bu = if e.bc == 0 { 0 } else if e.idle < 8 { 1 + bin } else if e.idle < 16 { 5 + bin } else { 0 };
    let cv = cover_bin(g, (e.x, e.y), (g.e[other].x, g.e[other].y));
    Own { sp, cr: e.crouch as usize, bu, cv, h: ((e.hp / (100.0 / HB as f32)).ceil() as usize).clamp(1, HB) }
}

/// Cover bin 0-64 / 64-160 / 160+ from the distance to the nearest passable nav cell centre with no line of sight to `foe`.
pub fn cover_bin(g: &Game, p: (f32, f32), foe: (f32, f32)) -> usize {
    let mut best = f32::INFINITY;
    for i in 0..GX * GY {
        if !g.map.pass[i] { continue; }
        let c = ((i % GX) as f32 * GC + GC / 2.0, (i / GX) as f32 * GC + GC / 2.0);
        let d = hypot32((c.0 - p.0), c.1 - p.1);
        if d < best && !g.map.los(c, foe) { best = d; }
    }
    if best < 64.0 { 0 } else if best < 160.0 { 1 } else { 2 }
}

/// Nearest grid point (60-unit pitch, within 330) that is free and has no line of sight to `foe`.
pub fn nearest_hidden(g: &Game, p: (f32, f32), foe: (f32, f32)) -> Option<(f32, f32)> {
    let mut best: Option<((f32, f32), f32)> = None;
    for i in -5..=5 { for j in -5..=5 {
        let q = ((p.0 / 60.0).round() * 60.0 + i as f32 * 60.0, (p.1 / 60.0).round() * 60.0 + j as f32 * 60.0);
        let d = hypot32((q.0 - p.0), q.1 - p.1);
        if d > 330.0 || !g.map.clear(q.0, q.1, R + 4.0) || g.map.los(q, foe) { continue; }
        if best.map_or(true, |b| d < b.1) { best = Some((q, d)); }
    } }
    best.map(|b| b.0)
}

/// Direction of the first step along a shortest grid path (8-neighbour BFS) from `p` to `goal`.
pub fn nav(g: &Game, p: (f32, f32), goal: (f32, f32)) -> (f32, f32) {
    let cell = |x: f32, y: f32| ((x / GC) as usize).min(GX - 1) + ((y / GC) as usize).min(GY - 1) * GX;
    let (gc, pc) = (cell(goal.0, goal.1), cell(p.0, p.1));
    let mut dist = vec![u16::MAX; GX * GY]; let mut q = std::collections::VecDeque::new();
    dist[gc] = 0; q.push_back(gc);
    while let Some(c) = q.pop_front() {
        if c == pc { break; }
        let (cx, cy) = ((c % GX) as i32, (c / GX) as i32);
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
            let (nx, ny) = (cx + dx, cy + dy); if nx < 0 || ny < 0 || nx >= GX as i32 || ny >= GY as i32 { continue; }
            let n = nx as usize + ny as usize * GX; if dist[n] != u16::MAX { continue; }
            if !g.map.pass[n] && n != pc { continue; }
            if dx != 0 && dy != 0 && (!g.map.pass[(cx + dx) as usize + cy as usize * GX] || !g.map.pass[cx as usize + (cy + dy) as usize * GX]) { continue; }
            dist[n] = dist[c] + 1; q.push_back(n);
        }
    }
    let (cx, cy) = ((pc % GX) as i32, (pc / GX) as i32); let mut best = (dist[pc], goal);
    for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let (nx, ny) = (cx + dx, cy + dy); if nx < 0 || ny < 0 || nx >= GX as i32 || ny >= GY as i32 { continue; }
        let n = nx as usize + ny as usize * GX;
        if dist[n] < best.0 { best = (dist[n], ((nx as f32 + 0.5) * GC, (ny as f32 + 0.5) * GC)); }
    }
    let (dx, dy) = (best.1 .0 - p.0, best.1 .1 - p.1); let l = hypot32(dx, dy).max(1e-3); (dx / l, dy / l)
}

/// Search waypoints: a 3x3 spread (1/6, 1/2, 5/6 of the arena) each snapped to the nearest walkable nav cell centre.
pub fn waypoints(g: &Game) -> Vec<(f32, f32)> {
    let mut v = vec![];
    for fy in [1.0 / 6.0, 0.5, 5.0 / 6.0] { for fx in [1.0 / 6.0, 0.5, 5.0 / 6.0] {
        let (x, y) = (W * fx, H * fy);
        let q = (0..GX * GY).filter(|&i| g.map.pass[i]).map(|i| ((i % GX) as f32 * GC + GC / 2.0, (i / GX) as f32 * GC + GC / 2.0)).min_by(|a, b| hypot32((a.0 - x), a.1 - y).total_cmp(&hypot32((b.0 - x), b.1 - y))).unwrap();
        v.push(q);
    } }
    v
}

/// Action sampled from a 4-byte policy row with uniform `u` in [0, 1): weights row[2], row[3], and 255 - both.
pub fn pick(row: [u8; 4], u: f32) -> usize {
    let w = row[0] as usize | (row[1] as usize) << 8; let acts = [w & 7, (w >> 3) & 7, (w >> 6) & 7];
    let r = u * 255.0;
    if r < row[2] as f32 { acts[0] } else if r < row[2] as f32 + row[3] as f32 { acts[1] } else { acts[2] }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pick_weights() {
        let w = 1 | 2 << 3 | 3 << 6; let (lo, hi) = ((w & 255) as u8, (w >> 8) as u8);
        let mut rng = Rng::new(5);
        for _ in 0..100_000 { assert_eq!(pick([lo, hi, 255, 0], rng.f()), 1); }
        let mut c = [0u32; 8]; for _ in 0..100_000 { c[pick([lo, hi, 128, 127], rng.f())] += 1; }
        println!("pick 128/127: {:?}", c);
        assert!((c[1] as f64 / 1e5 - 128.0 / 255.0).abs() < 0.01 && (c[2] as f64 / 1e5 - 127.0 / 255.0).abs() < 0.01 && c[3] == 0);
    }
}

impl Bot {
    pub fn new(seed: u32) -> Bot { Bot { rng: Rng::new(seed as u64 + 77), last: (0.0, 0.0), act: 5, flip: 1.0, hold: 0, goal: None, dir: (0.0, 0.0), crouch: false, sp: 0, arrived: false, start: 0, wp: vec![], ord: vec![], wi: 0 } }
    pub fn reset(&mut self, foe_spawn: (f32, f32)) { self.last = foe_spawn; self.hold = 0; self.goal = None; self.arrived = false; self.ord.clear(); self.dir = (0.0, 0.0); self.crouch = false; self.sp = 0; self.act = 5; self.start = self.rng.next() as u32 % 8; }

    fn decide(&mut self, g: &Game, s: usize) {
        let o = 1 - s; let (me, foe) = (&g.e[s], &g.e[o]);
        let dist = hypot32((foe.x - me.x), foe.y - me.y); let d = dpool(dist);
        let (a, b) = (own(g, s, o), own(g, o, s));
        let row = match &g.pol { Some(p) => {
            p.looks.set(p.looks.get() + 1);
            let r = p.get(d, gidx(&a, &b));
            if !(r[2] == 0xFF && r[3] == 0xFF) { r } else { // unsolved row: same state with burst bin 0, else stand and fire
                p.misses.set(p.misses.get() + 1);
                let mut f = p.first.borrow_mut(); if f.len() < 5 { f.push(format!("d{} a={:?} b={:?}", d, a, b)); }
                let r = p.get(d, gidx(&Own { bu: 0, ..a }, &b));
                if !(r[2] == 0xFF && r[3] == 0xFF) { r } else { [109, 1, 255, 0] }
            } }, None => [109, 1, 255, 0] };
        self.act = pick(row, self.rng.f());
        let _ = DIST;
        let mv = g.p.m.mvinfo(0, &a, self.act).or_else(|| g.p.m.mvinfo(0, &a, 5)).unwrap();
        self.sp = mv.sp2; self.crouch = mv.cr2 == 1;
        let (ux, uy) = ((foe.x - me.x) / dist.max(1.0), (foe.y - me.y) / dist.max(1.0));
        match mv.mv {
            0 => { if self.rng.f() < 0.5 { self.flip = -self.flip; } self.dir = (-uy * self.flip, ux * self.flip); }
            1 => { match nearest_hidden(g, (me.x, me.y), (foe.x, foe.y)) { Some(h) => { self.goal = Some(h); self.dir = nav(g, (me.x, me.y), h); } None => { self.dir = (0.0, 0.0); self.sp = 0; } } }
            2 => { self.sp = 0; }
            _ => {} // crouch toggle keeps the previous heading
        }
        if mv.mv == 0 { // do not strafe into a wall: flip if the next 60 units are blocked
            let np = (me.x + self.dir.0 * 60.0, me.y + self.dir.1 * 60.0);
            if !g.map.clear(np.0, np.1, R + 2.0) { self.flip = -self.flip; self.dir = (-self.dir.0, -self.dir.1); }
        }
    }

    pub fn think(&mut self, g: &Game, s: usize) -> Cmd {
        let o = 1 - s; let (me, foe) = (&g.e[s], &g.e[o]);
        let mut c = Cmd::default();
        if !me.alive || g.phase != 1 { c.aim = me.yaw; return c; }
        if me.sees || foe.heard { self.last = (foe.x, foe.y); self.arrived = false; self.ord.clear(); } // the only foe position read outside sight: seen, or its step/shot was heard
        let far = hypot32((self.last.0 - me.x), self.last.1 - me.y) >= 60.0; let to_last = atan2_32((self.last.1 - me.y), self.last.0 - me.x);
        c.aim = me.yaw;
        if me.sees {
            if (g.tk + self.start) % 8 == 0 { self.decide(g, s); }
            c.aim = atan2_32((foe.y - me.y), foe.x - me.x); // sees: foe fields below are read only in this branch
            let v = SPDL[self.sp]; c.vx = self.dir.0 * v; c.vy = self.dir.1 * v; c.crouch = self.crouch; c.fire = self.act & 1 == 1;
            if self.act / 2 == 1 { // moving to cover: stop when hidden, then hold the angle
                if let Some(h) = self.goal { if hypot32((h.0 - me.x), h.1 - me.y) < 24.0 { c.vx = 0.0; c.vy = 0.0; } }
            }
            self.hold = 38 + (self.rng.f() * 40.0) as u32; // shortcut: hold 0.6-1.2 s after losing sight, a guess, upgrade with a measured peek-timing table
            if me.reload > 0 || me.seen < SIGHT_DELAY { c.fire = false; }
        } else {
            self.crouch = false; c.crouch = false;
            if far { c.aim = to_last; }
            if self.hold > 0 { self.hold -= 1; return c; }
            let mut target = self.last;
            if !far { self.arrived = true; }
            if self.arrived { // search: fixed waypoints, farthest first, then a rng-shuffled cycle
                if self.ord.is_empty() {
                    self.wp = waypoints(g); let n = self.wp.len(); let dd = |i: usize| hypot32((self.wp[i].0 - me.x), self.wp[i].1 - me.y);
                    let f = (0..n).max_by(|&a, &b| dd(a).total_cmp(&dd(b))).unwrap(); let mut r: Vec<usize> = (0..n).filter(|&i| i != f).collect();
                    for i in (1..r.len()).rev() { let k = (self.rng.f() * (i + 1) as f32) as usize % (i + 1); r.swap(i, k); }
                    self.ord = std::iter::once(f).chain(r).collect(); self.wi = 0;
                }
                if hypot32((self.wp[self.ord[self.wi]].0 - me.x), self.wp[self.ord[self.wi]].1 - me.y) < 60.0 { self.wi = (self.wi + 1) % self.ord.len(); }
                target = self.wp[self.ord[self.wi]];
            }
            let d = nav(g, (me.x, me.y), target);
            let v = if hypot32((self.last.0 - me.x), self.last.1 - me.y) > HEAR_STEP { TOP_RUN } else { TOP_WALK }; // shortcut: run when far from the last known spot, walk (silent) near it; a rule, not solved
            c.vx = d.0 * v; c.vy = d.1 * v;
            if !far { c.aim = if d == (0.0, 0.0) { me.yaw } else { atan2_32(d.1, d.0) }; }
            if me.ammo < MAG && me.reload == 0 { c.reload = true; }
        }
        c
    }
}
