//! Real-CS world: nav-mesh A*, triangle-BVH LOS, real weapon stats. Shared read-only via Arc (never cloned per agent).
use crate::nav::Nav;
use std::collections::{BinaryHeap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum World { Grid, Real }

#[derive(Clone, Debug)]
pub struct Wpn { pub name: String, pub dmg: f32, pub ar: f32, pub rm: f32, pub cycle: f32, pub speed: f32, pub spread: f32, pub inst: f32, pub hm: f32, pub inst_move: f32, pub inst_crouch: f32 }

pub fn parse_weapons(txt: &str) -> Vec<Wpn> {
    let mut l = txt.lines();
    let h: Vec<&str> = l.next().unwrap_or("").split(',').collect();
    let c = |n: &str| h.iter().position(|x| *x == n).unwrap_or(usize::MAX);
    let (cd, ca, cr, cc, cs, csp, ci, ch, cm, ck) = (c("damage"), c("armor ratio"), c("range modifier"), c("cycletime"), c("max player speed"), c("spread"), c("inaccuracy stand"), c("headshot multiplier"), c("inaccuracy move"), c("inaccuracy crouch"));
    l.filter(|s| !s.trim().is_empty()).map(|s| {
        let f: Vec<&str> = s.split(',').collect();
        let g = |i: usize| f.get(i).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        Wpn { name: f[0].to_string(), dmg: g(cd), ar: g(ca), rm: g(cr), cycle: g(cc), speed: g(cs), spread: g(csp), inst: g(ci), hm: g(ch), inst_move: g(cm), inst_crouch: g(ck) }
    }).collect()
}

struct Node { lo: [f32; 3], hi: [f32; 3], l: u32, r: u32, s: u32, n: u32 } // leaf when n>0 (tris s..s+n); else children l, r
pub struct Bvh { tris: Vec<[f32; 9]>, nodes: Vec<Node> }
impl Bvh {
    pub fn from_bytes(d: &[u8]) -> Result<Bvh, String> {
        if d.len() < 4 { return Err("short tris".into()); }
        let n = u32::from_le_bytes([d[0], d[1], d[2], d[3]]) as usize;
        if d.len() < 4 + n * 36 { return Err("truncated tris".into()); }
        let mut tris = Vec::with_capacity(n);
        for k in 0..n { let mut t = [0f32; 9]; for q in 0..9 { let o = 4 + (k * 9 + q) * 4; t[q] = f32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]); } tris.push(t); }
        let mut idx: Vec<u32> = (0..n as u32).collect();
        let mut nodes = Vec::new();
        if n > 0 { Self::build(&mut tris.clone(), &mut idx, 0, n, &mut nodes); }
        let tris2: Vec<[f32; 9]> = idx.iter().map(|&i| tris[i as usize]).collect();
        Ok(Bvh { tris: tris2, nodes })
    }
    fn build(t: &mut Vec<[f32; 9]>, idx: &mut Vec<u32>, s: usize, e: usize, nodes: &mut Vec<Node>) -> u32 {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for &i in &idx[s..e] { let tr = &t[i as usize]; for v in 0..3 { for a in 0..3 { lo[a] = lo[a].min(tr[v * 3 + a]); hi[a] = hi[a].max(tr[v * 3 + a]); } } }
        let me = nodes.len() as u32;
        nodes.push(Node { lo, hi, l: 0, r: 0, s: s as u32, n: (e - s) as u32 });
        if e - s <= 4 { return me; }
        let ax = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).partial_cmp(&(hi[b] - lo[b])).unwrap()).unwrap();
        let cen = |i: &u32| { let tr = &t[*i as usize]; tr[ax] + tr[3 + ax] + tr[6 + ax] };
        let m = (s + e) / 2;
        idx[s..e].select_nth_unstable_by(m - s, |a, b| cen(a).partial_cmp(&cen(b)).unwrap());
        let l = Self::build(t, idx, s, m, nodes); let r = Self::build(t, idx, m, e, nodes);
        let nd = &mut nodes[me as usize]; nd.l = l; nd.r = r; nd.n = 0; me
    }
    /// true if segment a->b hits any triangle.
    pub fn blocked(&self, a: [f32; 3], b: [f32; 3]) -> bool {
        if self.nodes.is_empty() { return false; }
        let dir = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let mut st = vec![0u32];
        while let Some(k) = st.pop() {
            let nd = &self.nodes[k as usize];
            let (mut t0, mut t1) = (0f32, 1f32);
            let mut ok = true;
            for ax in 0..3 {
                if dir[ax].abs() < 1e-9 { if a[ax] < nd.lo[ax] || a[ax] > nd.hi[ax] { ok = false; break; } }
                else { let (u, v) = ((nd.lo[ax] - a[ax]) / dir[ax], (nd.hi[ax] - a[ax]) / dir[ax]); t0 = t0.max(u.min(v)); t1 = t1.min(u.max(v)); if t0 > t1 { ok = false; break; } }
            }
            if !ok { continue; }
            if nd.n > 0 { for t in &self.tris[nd.s as usize..(nd.s + nd.n) as usize] { if seg_tri(a, dir, t) { return true; } } }
            else { st.push(nd.l); st.push(nd.r); }
        }
        false
    }
    pub fn bytes(&self) -> usize { self.tris.len() * 36 + self.nodes.len() * std::mem::size_of::<Node>() }
}

// Moller-Trumbore on segment (t in 0..1)
fn seg_tri(o: [f32; 3], d: [f32; 3], t: &[f32; 9]) -> bool {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cr = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dt = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (v0, v1, v2) = ([t[0], t[1], t[2]], [t[3], t[4], t[5]], [t[6], t[7], t[8]]);
    let (e1, e2) = (sub(v1, v0), sub(v2, v0));
    let p = cr(d, e2); let det = dt(e1, p);
    if det.abs() < 1e-9 { return false; }
    let inv = 1.0 / det; let s = sub(o, v0);
    let u = dt(s, p) * inv; if !(0.0..=1.0).contains(&u) { return false; }
    let q = cr(s, e1); let v = dt(d, q) * inv; if v < 0.0 || u + v > 1.0 { return false; }
    let tt = dt(e2, q) * inv; tt > 1e-4 && tt < 1.0 - 1e-4
}

const BK: f32 = 128.0;
pub struct RealWorld {
    pub nav: Nav, pub bvh: Bvh, pub wpns: Vec<Wpn>,
    pub cen: Vec<[f32; 3]>, nb: Vec<Vec<u32>>, zr: Vec<(f32, f32)>,
    bucket: HashMap<(i32, i32), Vec<u32>>,
    vis: Mutex<Vec<u8>>, // n*n trits: 0 unknown, 1 blocked, 2 clear
    pub place_names: Vec<String>, pub place_of: Vec<u8>, // 1-based into place_names, 0 none; indexed by area idx
    pub spawn_t: (f32, f32), pub spawn_ct: (f32, f32),
    pub place_tgt: Vec<(f32, f32)>, // per place_names idx: centre of the area nearest the place centroid
}
static G: OnceLock<Arc<RealWorld>> = OnceLock::new();
pub fn global() -> Arc<RealWorld> { G.get_or_init(|| Arc::new(RealWorld::load().expect("real world"))).clone() }

impl RealWorld {
    pub fn load() -> Result<RealWorld, String> {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
        let rd = |p: String| std::fs::read(&p).map_err(|e| format!("{p}: {e}"));
        let nav = Nav::from_bytes(&rd(format!("{root}/data/valve/de_dust2.nav"))?)?;
        let hp = format!("{root}/data/valve/de_dust2_tris_hull.bin"); // hull file preferred when present
        let bvh = Bvh::from_bytes(&rd(if std::path::Path::new(&hp).exists() { hp } else { format!("{root}/data/valve/de_dust2_tris.bin") })?)?;
        let wpns = parse_weapons(&String::from_utf8_lossy(&rd(format!("{root}/data/derived/weapons_real.csv"))?));
        let n = nav.areas.len();
        let cen: Vec<[f32; 3]> = nav.areas.iter().map(|a| { let k = a.poly.len().max(1) as f32; let mut c = [0f32; 3]; for p in &a.poly { for i in 0..3 { c[i] += p[i] / k; } } c }).collect();
        let nb: Vec<Vec<u32>> = nav.areas.iter().map(|a| { let mut v: Vec<u32> = a.conn.iter().filter_map(|id| nav.index.get(id).map(|&i| i as u32)).collect(); v.sort(); v.dedup(); v }).collect();
        let mut zr = Vec::with_capacity(n);
        let mut bucket: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (k, a) in nav.areas.iter().enumerate() {
            let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]); let (mut zl, mut zh) = (f32::MAX, f32::MIN);
            for p in &a.poly { for i in 0..2 { lo[i] = lo[i].min(p[i]); hi[i] = hi[i].max(p[i]); } zl = zl.min(p[2]); zh = zh.max(p[2]); }
            zr.push((zl, zh));
            for bx in (lo[0] / BK).floor() as i32..=(hi[0] / BK).floor() as i32 { for by in (lo[1] / BK).floor() as i32..=(hi[1] / BK).floor() as i32 { bucket.entry((bx, by)).or_default().push(k as u32); } }
        }
        let pt = std::fs::read_to_string(format!("{root}/sim/stubs/navplace_dust2.txt")).map_err(|e| e.to_string())?;
        let mut place_names: Vec<String> = vec![]; let mut place_of = vec![0u8; n];
        for l in pt.lines() {
            let mut w = l.split_whitespace();
            let (Some(id), Some(nm)) = (w.next().and_then(|s| s.parse::<u32>().ok()), w.next()) else { continue };
            let Some(&ai) = nav.index.get(&id) else { continue };
            let pi = place_names.iter().position(|x| x == nm).unwrap_or_else(|| { place_names.push(nm.to_string()); place_names.len() - 1 });
            place_of[ai] = pi as u8 + 1;
        }
        let sp = std::fs::read_to_string(format!("{root}/sim/stubs/navspawn_dust2.txt")).map_err(|e| e.to_string())?;
        let (mut st, mut sc) = ((0., 0.), (0., 0.));
        for l in sp.lines() { let w: Vec<&str> = l.split_whitespace().collect(); if w.len() >= 3 { let p = (w[1].parse().unwrap_or(0.), w[2].parse().unwrap_or(0.)); if w[0] == "T" { st = p } else if w[0] == "CT" { sc = p } } }
        let place_tgt = (0..place_names.len()).map(|p| {
            let ks: Vec<usize> = (0..n).filter(|&k| place_of[k] as usize == p + 1).collect(); let m = ks.len().max(1) as f32;
            let (mx, my) = ks.iter().fold((0f32, 0f32), |a, &k| (a.0 + cen[k][0], a.1 + cen[k][1])); let (mx, my) = (mx / m, my / m);
            ks.iter().map(|&k| (cen[k][0], cen[k][1])).min_by(|a, b| ((a.0 - mx).powi(2) + (a.1 - my).powi(2)).partial_cmp(&((b.0 - mx).powi(2) + (b.1 - my).powi(2))).unwrap()).unwrap_or((mx, my)) }).collect();
        Ok(RealWorld { nav, bvh, wpns, cen, nb, zr, bucket, vis: Mutex::new(vec![0; n * n]), place_names, place_of, spawn_t: st, spawn_ct: sc, place_tgt })
    }
    pub fn n(&self) -> usize { self.nav.areas.len() }
    /// area index at (x,y); z unknown so pick the area whose centre is nearest in the xy-containing set (ties by lowest z span).
    pub fn area_of(&self, x: f32, y: f32) -> Option<usize> { self.area_at(x, y, None) }
    pub fn area_at(&self, x: f32, y: f32, z: Option<f32>) -> Option<usize> {
        let mut best: Option<(f32, usize)> = None;
        if let Some(v) = self.bucket.get(&((x / BK).floor() as i32, (y / BK).floor() as i32)) {
            for &k in v { let k = k as usize; let a = &self.nav.areas[k];
                if !inside(&a.poly, x, y) { continue; }
                let d = z.map_or(self.zr[k].0, |z| (z - (self.zr[k].0 + self.zr[k].1) / 2.0).abs());
                if best.map_or(true, |b| d < b.0) { best = Some((d, k)); } }
        }
        if best.is_none() { // off-mesh: snap to nearest centre within 200u
            let mut bd = 200f32 * 200.0;
            for (k, c) in self.cen.iter().enumerate() { let d = (c[0] - x).powi(2) + (c[1] - y).powi(2); if d < bd { bd = d; best = Some((0.0, k)); } }
        }
        best.map(|b| b.1)
    }
    pub fn place_at(&self, x: f32, y: f32) -> usize { self.area_of(x, y).map_or(0, |k| self.place_of[k] as usize) }
    pub fn astar_areas(&self, s: usize, g: usize) -> Option<Vec<usize>> {
        let n = self.n(); let mut gs = vec![f32::MAX; n]; let mut from = vec![u32::MAX; n];
        let mut h = BinaryHeap::new(); gs[s] = 0.0; h.push((std::cmp::Reverse(0u32), s as u32));
        let hd = |k: usize| { let (a, b) = (self.cen[k], self.cen[g]); ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt() };
        while let Some((_, k)) = h.pop() {
            let k = k as usize; if k == g { break; }
            for &m in &self.nb[k] { let m = m as usize; let (a, b) = (self.cen[k], self.cen[m]);
                let c = gs[k] + ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                if c < gs[m] { gs[m] = c; from[m] = k as u32; h.push((std::cmp::Reverse(((c + hd(m)) * 16.0) as u32), m as u32)); } }
        }
        if gs[g] == f32::MAX { return None; }
        let mut p = vec![g]; let mut k = g; while k != s { k = from[k] as usize; p.push(k); } p.reverse(); Some(p)
    }
    /// Waypoints goal-LAST, then thinned by LOS-free skipping (cheap smoothing: drop a centre if the ray from the previous kept point to the next is clear and flat).
    pub fn path(&self, from: (f32, f32), to: (f32, f32)) -> Option<Vec<(f32, f32)>> {
        let (s, g) = (self.area_of(from.0, from.1)?, self.area_of(to.0, to.1)?);
        let ar = self.astar_areas(s, g)?;
        let mut w: Vec<(f32, f32)> = Vec::with_capacity(ar.len() + 1);
        let mut last = ar[0];
        for (q, &k) in ar.iter().enumerate().skip(1) {
            if q + 1 < ar.len() && self.los_areas(last, ar[q + 1]) && (self.cen[last][2] - self.cen[ar[q + 1]][2]).abs() < 18.0 { continue; }
            w.push((self.cen[k][0], self.cen[k][1])); last = k;
        }
        if let Some(l) = w.last_mut() { *l = to; } else { w.push(to); }
        Some(w)
    }
    pub fn los_areas(&self, i: usize, j: usize) -> bool {
        if i == j { return true; }
        let n = self.n(); let (a, b) = if i < j { (i, j) } else { (j, i) };
        { let v = self.vis.lock().unwrap(); match v[a * n + b] { 1 => return false, 2 => return true, _ => {} } }
        let (ca, cb) = (self.cen[a], self.cen[b]);
        let r = !self.bvh.blocked([ca[0], ca[1], ca[2] + 64.0], [cb[0], cb[1], cb[2] + 64.0]);
        self.vis.lock().unwrap()[a * n + b] = if r { 2 } else { 1 }; r
    }
    pub fn los_xy(&self, a: (f32, f32), b: (f32, f32)) -> bool { match (self.area_of(a.0, a.1), self.area_of(b.0, b.1)) { (Some(i), Some(j)) => self.los_areas(i, j), _ => false } }
    pub fn wpn(&self, name: &str) -> &Wpn { self.wpns.iter().find(|w| w.name == name).unwrap_or(&self.wpns[0]) }
    /// Time-to-kill (s) for shooter `w` on target at distance d with hp/armor; z in N(0,1)-free: u in [0,1) draws the shot-count luck.
    pub fn ttk(&self, w: &Wpn, d: f32, hp: i32, armor: bool, moving: bool, u: f32) -> f32 {
        let hs = 0.2;
        let mut dm = w.dmg * w.rm.powf(d / 500.0) * (1.0 + hs * (w.hm - 1.0));
        if armor { dm *= w.ar * 0.5; }
        let shots = (hp.max(1) as f32 / dm.max(1.0)).ceil();
        let inacc = w.spread + if moving { w.inst_move } else { w.inst };
        let p = (14.0 / (d.max(50.0) * inacc.max(1e-4) * 6.0 + 14.0)).clamp(0.05, 1.0); // hit prob: body radius ~14u vs cone radius d*inacc*6
        w.cycle * shots / p * (0.6 + 0.8 * u)
    }
    pub fn mem_bytes(&self) -> usize { self.bvh.bytes() + self.n() * self.n() + self.n() * 200 }
}

fn inside(poly: &[[f32; 3]], x: f32, y: f32) -> bool {
    let mut c = false; let n = poly.len(); let mut j = n.wrapping_sub(1);
    for i in 0..n { let (a, b) = (poly[i], poly[j]); if (a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] { c = !c; } j = i; }
    c
}
