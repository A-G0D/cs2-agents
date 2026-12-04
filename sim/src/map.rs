use crate::json::{self, J};
use std::collections::BinaryHeap;
use std::cmp::Reverse;

pub struct Map {
    pub w: usize, pub h: usize, pub cell: f32, pub ox: f32, pub oy: f32,
    pub walk: Vec<bool>,
    /// 0 none, 1 = A, 2 = B
    pub site: Vec<u8>,
    pub site_cells: [Vec<usize>; 2],
    /// site cells sorted nearest-to-T-spawn first
    pub site_front: [Vec<usize>; 2],
    pub site_goal: [usize; 2],
    pub spawn_t: Vec<(f32, f32)>, pub spawn_ct: Vec<(f32, f32)>,
    pub t_center: (f32, f32), pub ct_center: (f32, f32),
    pub waypoint: [usize; 2],
}
fn cen(v: &[(f32, f32)]) -> (f32, f32) {
    let n = v.len().max(1) as f32;
    (v.iter().map(|p| p.0).sum::<f32>() / n, v.iter().map(|p| p.1).sum::<f32>() / n)
}
impl Map {
    pub fn load(path: &str) -> Result<Map, String> {
        Map::from_json(&json::parse(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)?)
    }
    pub fn from_json(j: &J) -> Result<Map, String> {
        let cell = j.get("cell").f() as f32;
        let o = j.get("origin").arr();
        let (w, h) = (j.get("w").f() as usize, j.get("h").f() as usize);
        if !(cell > 0.0) || o.len() < 2 || w == 0 || h == 0 { return Err("bad grid header".into()); }
        let mut walk = vec![false; w * h];
        for (y, r) in j.get("z").arr().iter().enumerate().take(h) {
            for (x, c) in r.arr().iter().enumerate().take(w) { walk[y * w + x] = matches!(c, J::Num(_)); }
        }
        let pts = |k: &str| -> Vec<(f32, f32)> { j.get(k).arr().iter().map(|p| (p.arr()[0].f() as f32, p.arr()[1].f() as f32)).collect() };
        let mut m = Map { w, h, cell, ox: o[0].f() as f32, oy: o[1].f() as f32, walk, site: vec![0; w * h],
            site_cells: [vec![], vec![]], site_front: [vec![], vec![]], site_goal: [0; 2],
            spawn_t: pts("spawn_t"), spawn_ct: pts("spawn_ct"), t_center: (0., 0.), ct_center: (0., 0.), waypoint: [0; 2] };
        if m.spawn_t.is_empty() || m.spawn_ct.is_empty() { return Err("missing spawns".into()); }
        m.t_center = cen(&m.spawn_t); m.ct_center = cen(&m.spawn_ct);
        for (s, k) in ["site_a", "site_b"].iter().enumerate() {
            for (a, b) in pts(k) {
                let c = m.cell_of(a, b);
                if let Some((x, y)) = c { let i = y * w + x; if m.walk[i] && m.site[i] == 0 { m.site[i] = s as u8 + 1; m.site_cells[s].push(i); } }
            }
            if m.site_cells[s].is_empty() { return Err(format!("{k} has no walkable cells")); }
            let ctr = cen(&m.site_cells[s].iter().map(|&i| m.center(i)).collect::<Vec<_>>());
            let tc = m.t_center;
            let d = |m: &Map, i: usize, p: (f32, f32)| { let c = m.center(i); (c.0 - p.0).powi(2) + (c.1 - p.1).powi(2) };
            m.site_goal[s] = *m.site_cells[s].iter().min_by(|&&a, &&b| d(&m, a, ctr).total_cmp(&d(&m, b, ctr))).unwrap();
            let mut f = m.site_cells[s].clone();
            f.sort_by(|&a, &b| d(&m, a, tc).total_cmp(&d(&m, b, tc)));
            m.site_front[s] = f;
            let mid = ((tc.0 + ctr.0) / 2.0, (tc.1 + ctr.1) / 2.0);
            m.waypoint[s] = m.nearest_walkable(mid);
        }
        Ok(m)
    }
    pub fn cell_of(&self, x: f32, y: f32) -> Option<(usize, usize)> {
        let (fx, fy) = ((x - self.ox) / self.cell, (y - self.oy) / self.cell);
        if fx < 0.0 || fy < 0.0 { return None; }
        let (ix, iy) = (fx as usize, fy as usize);
        if ix < self.w && iy < self.h { Some((ix, iy)) } else { None }
    }
    pub fn idx_of(&self, x: f32, y: f32) -> Option<usize> { self.cell_of(x, y).map(|(a, b)| b * self.w + a) }
    pub fn center(&self, i: usize) -> (f32, f32) {
        (self.ox + ((i % self.w) as f32 + 0.5) * self.cell, self.oy + ((i / self.w) as f32 + 0.5) * self.cell)
    }
    pub fn nearest_walkable(&self, p: (f32, f32)) -> usize {
        let mut best = (f32::MAX, 0);
        for i in 0..self.walk.len() { if self.walk[i] { let c = self.center(i); let d = (c.0 - p.0).powi(2) + (c.1 - p.1).powi(2); if d < best.0 { best = (d, i); } } }
        best.1
    }
    /// Terrain-only line of sight: every cell on the Bresenham line must be walkable.
    pub fn los(&self, a: (f32, f32), b: (f32, f32)) -> bool {
        let (Some((x0, y0)), Some((x1, y1))) = (self.cell_of(a.0, a.1), self.cell_of(b.0, b.1)) else { return false };
        self.los_cells(x0 as i32, y0 as i32, x1 as i32, y1 as i32)
    }
    pub fn los_cells(&self, mut x: i32, mut y: i32, x1: i32, y1: i32) -> bool {
        let (dx, dy) = ((x1 - x).abs(), -(y1 - y).abs());
        let (sx, sy) = (if x < x1 { 1 } else { -1 }, if y < y1 { 1 } else { -1 });
        let mut e = dx + dy;
        loop {
            if !self.walk[y as usize * self.w + x as usize] { return false; }
            if x == x1 && y == y1 { return true; }
            let e2 = 2 * e;
            if e2 >= dy { e += dy; x += sx; }
            if e2 <= dx { e += dx; y += sy; }
        }
    }
}

/// A* scratch space, reused across calls (no per-call allocation except the result).
pub struct Pather { g: Vec<f32>, from: Vec<u32>, seen: Vec<u32>, closed: Vec<u32>, cur: u32, heap: BinaryHeap<Reverse<(u32, u32)>> }
impl Pather {
    pub fn new(m: &Map) -> Pather {
        let n = m.w * m.h;
        Pather { g: vec![0.0; n], from: vec![0; n], seen: vec![0; n], closed: vec![0; n], cur: 0, heap: BinaryHeap::new() }
    }
    /// 8-connected A*; returns cells from goal back to (excluding) start, so `pop()` yields the next step.
    pub fn path(&mut self, m: &Map, s: usize, t: usize) -> Option<Vec<u32>> {
        if !m.walk[s] || !m.walk[t] { return None; }
        self.cur += 1; self.heap.clear();
        let cur = self.cur; let w = m.w as i32;
        let hf = |i: usize| { let dx = ((i % m.w) as i32 - (t % m.w) as i32).abs() as f32; let dy = ((i / m.w) as i32 - (t / m.w) as i32).abs() as f32; dx.max(dy) + 0.4143 * dx.min(dy) };
        self.g[s] = 0.0; self.seen[s] = cur; self.from[s] = s as u32;
        self.heap.push(Reverse(((hf(s) * 16.0) as u32, s as u32)));
        while let Some(Reverse((_, u))) = self.heap.pop() {
            let u = u as usize;
            if self.closed[u] == cur { continue; }
            self.closed[u] = cur;
            if u == t {
                let mut p = vec![]; let mut c = t;
                while c != s { p.push(c as u32); c = self.from[c] as usize; }
                return Some(p);
            }
            let (ux, uy) = ((u % m.w) as i32, (u / m.w) as i32);
            for dy in -1i32..=1 { for dx in -1i32..=1 {
                if dx == 0 && dy == 0 { continue; }
                let (nx, ny) = (ux + dx, uy + dy);
                if nx < 0 || ny < 0 || nx >= w || ny >= m.h as i32 { continue; }
                let n = (ny * w + nx) as usize;
                if !m.walk[n] { continue; }
                let diag = dx != 0 && dy != 0;
                if diag && !(m.walk[(uy * w + nx) as usize] && m.walk[(ny * w + ux) as usize]) { continue; }
                let ng = self.g[u] + if diag { 1.4143 } else { 1.0 };
                if self.seen[n] != cur || ng < self.g[n] {
                    self.seen[n] = cur; self.g[n] = ng; self.from[n] = u as u32;
                    self.heap.push(Reverse((((ng + hf(n)) * 16.0) as u32, n as u32)));
                }
            }}
        }
        None
    }
}
