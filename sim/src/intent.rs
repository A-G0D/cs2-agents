//! Intent layer: intent vocabulary + place map, executor (intent,place)->Action, MLP intent policy, obs features.
use crate::sim::*;
use std::collections::HashMap;

pub const NI: usize = 13;
pub const INTENTS: [&str; NI] = ["hold", "advA", "advB", "rotate", "lurk", "trade", "entry", "retreat", "plant", "retake", "save", "utility", "roam"];
pub const DT: usize = 12; // model theta dim

/// grid cell -> place id (0 = none; ids 1..=names.len()), plus a centroid cell per place.
pub struct PlaceMap { pub names: Vec<String>, pub of: Vec<u8>, pub cen: Vec<usize>, pub w: usize }
impl PlaceMap {
    pub fn parse(txt: &str, m: &crate::map::Map) -> PlaceMap {
        let mut l = txt.lines();
        let hd: Vec<f32> = l.next().unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        assert!(hd[0] as usize == m.w && hd[1] as usize == m.h, "grid_places header mismatch");
        let n: usize = l.next().unwrap().trim().parse().unwrap();
        let names: Vec<String> = (0..n).map(|_| l.next().unwrap().trim().to_string()).collect();
        let mut of = vec![0u8; m.w * m.h];
        for r in l { let mut t = r.split_whitespace(); if let (Some(a), Some(b)) = (t.next(), t.next()) { of[a.parse::<usize>().unwrap()] = b.parse().unwrap(); } }
        let mut cen = vec![0usize; n + 1];
        for p in 1..=n {
            let cs: Vec<usize> = (0..of.len()).filter(|&c| of[c] as usize == p).collect();
            if cs.is_empty() { continue; }
            let (mx, my) = (cs.iter().map(|&c| m.center(c).0).sum::<f32>() / cs.len() as f32, cs.iter().map(|&c| m.center(c).1).sum::<f32>() / cs.len() as f32);
            cen[p] = *cs.iter().min_by(|&&a, &&b| { let d = |c: usize| (m.center(c).0 - mx).powi(2) + (m.center(c).1 - my).powi(2); d(a).partial_cmp(&d(b)).unwrap() }).unwrap();
        }
        PlaceMap { names, of, cen, w: m.w }
    }
    pub fn load(path: &str, m: &crate::map::Map) -> PlaceMap { Self::parse(&std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}")), m) }
    /// place id of a grid cell (0 = none)
    pub fn place_of(&self, c: usize) -> usize { self.of.get(c).copied().unwrap_or(0) as usize }
    /// Real-mode place id (nav area -> navplace name -> this map's place ids).
    pub fn place_real(&self, rw: &crate::realworld::RealWorld, x: f32, y: f32) -> usize { match rw.place_at(x, y) { 0 => 0, k => self.id(&rw.place_names[k - 1]) } }
    pub fn id(&self, name: &str) -> usize { self.names.iter().position(|n| n == name).map(|i| i + 1).unwrap_or(0) }
    pub fn name(&self, id: usize) -> &str { if id == 0 { "-" } else { &self.names[id - 1] } }
}

fn go(s: &Sim, c: usize, walk: bool) -> Action { Action::Move { x: (c % s.map.w) as u16, y: (c / s.map.w) as u16, walk } }
fn d2(a: (f32, f32), b: (f32, f32)) -> f32 { (a.0 - b.0).powi(2) + (a.1 - b.1).powi(2) }

/// Default target place for an intent, used when the policy gives intent only.
pub fn default_place(s: &Sim, pm: &PlaceMap, i: usize, it: usize) -> usize {
    let t = i < 5; let site = if let Bomb::Planted { site, .. } = s.bomb { site.saturating_sub(1) as usize } else { s.t_site as usize };
    let sn = if site == 0 { "BombsiteA" } else { "BombsiteB" };
    pm.id(match (INTENTS[it], t) {
        ("advA", _) => "BombsiteA", ("advB", _) => "BombsiteB",
        ("hold", true) => "Middle", ("hold", false) => if i % 2 == 0 { "BombsiteA" } else { "BombsiteB" },
        ("rotate", _) => "Middle", ("lurk", _) => "LowerTunnel", ("entry", _) | ("plant", _) | ("retake", _) => sn,
        ("retreat", true) => "TSpawn", ("retreat", false) => "CTSpawn", ("save", true) => "TSpawn", ("save", false) => "CTSpawn",
        ("utility", _) => if site == 0 { "LongA" } else { "BombsiteB" }, _ => "Middle" })
}

/// One action for bot `i` executing `intent` at place id `place`. Call every few ticks.
pub fn exec(s: &Sim, pm: &PlaceMap, i: usize, it: usize, place: usize) -> Action {
    let p = &s.p[i]; if !p.alive { return Action::None; }
    let m = &s.map; let me = s.cell_xy(i).unwrap_or(0);
    let mut tgt = pm.cen.get(place).copied().unwrap_or(0);
    // real mode: aim at the place's nav target area (A* then runs area to area), not the grid centroid cell
    if let Some(rw) = &s.real { if let Some(pi) = pm.names.get(place.wrapping_sub(1)).and_then(|n| rw.place_names.iter().position(|x| x == n)) { if let Some(c) = m.idx_of(rw.place_tgt[pi].0, rw.place_tgt[pi].1) { tgt = c; } } }
    let near = |c: usize| d2(m.center(c), (p.x, p.y)) < 24.0 * 24.0;
    let enemy = if i < 5 { m.ct_center } else { m.t_center };
    let face = |q: (f32, f32)| Action::Hold((q.1 - p.y).atan2(q.0 - p.x));
    let site_goal = |s: &Sim| m.site_goal[(s.t_site as usize).min(1)];
    match INTENTS[it] {
        "hold" | "retreat" => if near(tgt) { face(enemy) } else { go(s, tgt, it == 0) },
        "lurk" => if near(tgt) { face(enemy) } else { go(s, tgt, true) },
        "trade" => match (0..10).filter(|&j| j != i && j / 5 == i / 5 && s.p[j].alive).min_by(|&a, &b| d2((s.p[a].x, s.p[a].y), (p.x, p.y)).partial_cmp(&d2((s.p[b].x, s.p[b].y), (p.x, p.y))).unwrap()) {
            // real trade (scripts/intent.py:156) = within 600 of a mate who advances; near a mate keep moving to the target place, not huddle
            Some(j) => if d2((s.p[j].x, s.p[j].y), (p.x, p.y)) < 600.0 * 600.0 { if near(tgt) { face(enemy) } else { go(s, tgt, false) } } else { go(s, s.cell_xy(j).unwrap_or(me), false) }, None => face(enemy) },
        "plant" => { if matches!(s.bomb, Bomb::Carried(b) if b == i) { if m.site[me] != 0 { Action::Plant } else { go(s, site_goal(s), false) } } else if near(tgt) { face(enemy) } else { go(s, tgt, false) } }
        "retake" => match s.bomb {
            Bomb::Planted { x, y, .. } if i >= 5 => if d2((x, y), (p.x, p.y)) <= 64.0 * 64.0 { Action::Defuse } else { go(s, m.idx_of(x, y).unwrap_or(tgt), false) },
            _ => if near(tgt) { face(enemy) } else { go(s, tgt, false) } },
        "save" => go(s, tgt, false),
        "utility" => { let q = m.center(tgt); let (cx, cy) = ((tgt % m.w) as u16, (tgt / m.w) as u16);
            if d2(q, (p.x, p.y)) < 1200.0 * 1200.0 && s.los((p.x, p.y), q) { if p.smokes > 0 { return Action::Smoke(cx, cy); } if p.flashes > 0 { return Action::Flash(cx, cy); } }
            if near(tgt) { face(enemy) } else { go(s, tgt, false) } }
        _ => if near(tgt) { face(enemy) } else { go(s, tgt, false) }, // adv*, rotate, entry, roam
    }
}

/// CS item id (the ids `wclass` expects) of the sim weapon slot `w`, which indexes combat.json `weapons`, not game item ids.
pub fn weapon_item_id(s: &Sim, w: usize) -> usize {
    match s.cb.names.get(w).map(|n| n.as_str()) { Some("ak47") => 7, Some("m4a4") | Some("m4a1") => 16, Some("m4a1_s") | Some("m4a1_silencer") => 60, Some("glock") => 4, Some("usp") | Some("usp_s") | Some("usp_silencer") => 61, Some("hkp2000") => 32, Some("awp") => 9, _ => 0 }
}
fn wclass(w: usize) -> usize { match w { 1 | 2 | 3 | 4 | 30 | 32 | 36 | 61 | 63 => 0, 17 | 19 | 23 | 24 | 26 | 33 | 34 => 1, 7 | 8 | 10 | 13 | 16 | 39 | 60 => 2, 9 | 11 | 38 | 40 => 3, 14 | 25 | 27 | 28 | 29 | 35 => 4, 42 | 59 | 500 => 5, 43..=48 => 6, 49 => 7, _ => 8 } }
pub const NF: usize = 150;
pub const NPL: usize = 26;

#[derive(Clone, Copy, Default)]
pub struct Snap { pub x: f32, pub y: f32, pub al: bool, pub hp: f32, pub money: f32, pub wc: usize, pub hb: bool, pub pl: usize }
/// Time grid of the feature builder: ticks per step, ticks per second, steps per second, long/short position look-back in steps.
pub struct Cfg { pub step: u32, pub tps: f32, pub sps: f32, pub bl: usize, pub bs: usize }
/// Pure port of scripts/intent.py `feats`. `snaps` = steps 0..=i; events are (tick, attacker, victim) in the same tick base as `cfg.step`.
pub fn feats_py(sn: &[[Snap; 10]], team: &[u8; 10], slot: usize, hurt: &[(u32, usize, usize)], kill: &[(u32, usize, usize)], plant: Option<(u32, u8)>, trig: usize, prev: usize, psite: &[i8], cfg: &Cfg) -> Vec<f32> {
    let i = sn.len() - 1; let lim = cfg.step * i as u32; let tm = team[slot]; let c = &sn[i]; let t = i as f32 / cfg.sps;
    let mates: Vec<usize> = (0..10).filter(|&q| team[q] == tm && q != slot).collect();
    let n_en_all = (0..10).filter(|&q| team[q] != 0 && team[q] != tm).count();
    let mut f = vec![0.0f32; NF];
    f[46 + c[slot].pl] = 1.0;
    for &q in &mates { if c[q].al { f[72 + c[q].pl] += 0.25; } }
    let n_own = 1 + mates.iter().filter(|&&q| c[q].al).count();
    let n_en = n_en_all as i32 - kill.iter().filter(|k| k.0 <= lim && team[k.2] != tm).count() as i32;
    let (mut sage, mut sinfo) = (1e9f32, [0.0f32; 2]);
    for &(r, a, v) in hurt.iter().chain(kill.iter()) {
        if r > lim || team[a] == team[v] { continue; }
        let o = if team[a] == tm { v } else if team[v] == tm { a } else { continue };
        if team[o] == tm { continue; }
        let p = sn[(r / cfg.step) as usize].get(o).map_or(0, |s| s.pl); let age = (lim - r) as f32 / cfg.tps; let dc = (-age / 30.0).exp();
        f[98 + p] = f[98 + p].max(dc); sage = sage.min(age);
        if psite[p] >= 0 { let k = psite[p] as usize; sinfo[k] = sinfo[k].max(dc); }
    }
    let mut mdage = 1e9f32;
    for &(r, _, v) in kill { if r <= lim && team[v] == tm && v != slot { let age = (lim - r) as f32 / cfg.tps; let p = sn[(r / cfg.step) as usize][v].pl; f[124 + p] = f[124 + p].max((-age / 30.0).exp()); mdage = mdage.min(age); } }
    let pl = plant.filter(|p| p.0 <= lim); let planted = pl.is_some() as u8 as f32; let ps = pl.map_or(-1, |p| p.1 as i32);
    let me = &c[slot]; let (x0, y0) = (me.x, me.y);
    let back = |n: usize| { let o = &sn[i.saturating_sub(n)][slot]; let (ox, oy) = (if o.x.is_nan() { x0 } else { o.x }, if o.y.is_nan() { y0 } else { o.y }); (x0 - ox).hypot(y0 - oy) };
    let mnear = mates.iter().filter(|&&q| c[q].al).map(|&q| (c[q].x - x0).hypot(c[q].y - y0)).fold(3000.0f32, f32::min);
    let sc = [t / 100.0, (t / 100.0).powi(2), (tm == 2) as u8 as f32, n_own as f32 / 5.0, n_en as f32 / 5.0, me.hp / 100.0, me.money / 16000.0, planted, (ps == 0) as u8 as f32, (ps == 1) as u8 as f32,
        me.hb as u8 as f32, mates.iter().any(|&q| c[q].al && c[q].hb) as u8 as f32, back(cfg.bl) / 500.0, back(cfg.bs) / 150.0, mnear.min(3000.0) / 1000.0,
        if sage < 1e8 { (-sage / 30.0).exp() } else { 0.0 }, if mdage < 1e8 { (-mdage / 30.0).exp() } else { 0.0 }, sinfo[0], sinfo[1]];
    f[..19].copy_from_slice(&sc); f[19 + me.wc] = 1.0; f[28 + trig] = 1.0; f[32 + prev] = 1.0;
    f
}

/// Per-round observation state (call `update` every 8 ticks, then `obs`). Matches data/derived/intent_features.txt (150 features) via `feats_py`.
pub struct Feat { mp: Vec<usize>, names: Vec<String>, ps: Vec<i8>, snaps: Vec<[Snap; 10]>, hp: [f32; 10], al: [bool; 10],
    plant: Option<(u32, u8)>, first: [bool; 10], pub pend: [Option<usize>; 10], hist: Vec<Vec<(u32, usize)>> }
impl Feat {
    /// `places` = model place names (26); pm place id -> model index (by name), unknown -> last (<none>).
    pub fn new(pm: &PlaceMap, places: &[String]) -> Feat {
        let mut mp = vec![NPL - 1; pm.names.len() + 1];
        for (k, n) in pm.names.iter().enumerate() { if let Some(j) = places.iter().position(|p| p == n) { mp[k + 1] = j; } }
        Feat { mp, names: places.to_vec(), ps: vec![], snaps: vec![], hp: [100.0; 10], al: [true; 10], plant: None, first: [false; 10], pend: [None; 10], hist: vec![vec![]; 10] }
    }
    /// Python psite per model place: 1 if nearer BombsiteB than BombsiteA (grid-place centroids), 24 -> 1, none -> -1.
    fn psite(&self, s: &Sim, pm: &PlaceMap) -> Vec<i8> {
        let c = |n: &str| s.map.center(pm.cen[pm.id(n)]);
        let (sa, sb) = (c("BombsiteA"), c("BombsiteB"));
        (0..NPL).map(|k| if k == NPL - 1 { -1 } else { match self.names.get(k).map(|n| pm.id(n)) { Some(id) if id > 0 => (d2(s.map.center(pm.cen[id]), sb) < d2(s.map.center(pm.cen[id]), sa)) as i8, _ => 1 } }).collect()
    }
    fn mpl(&self, s: &Sim, pm: &PlaceMap, i: usize) -> usize { self.mp[s.cell_xy(i).map(|c| pm.place_of(c)).unwrap_or(0)] }
    pub fn update(&mut self, s: &Sim, pm: &PlaceMap) {
        if self.ps.is_empty() { self.ps = self.psite(s, pm); }
        let tk = s.tick as u32; let mut sn = [Snap::default(); 10];
        for i in 0..10 {
            let p = &s.p[i]; let hp = p.hp as f32;
            let mut pl = self.mpl(s, pm, i); if pl == NPL - 1 { if let Some(l) = self.snaps.last() { pl = l[i].pl; } }
            sn[i] = Snap { x: if p.alive { p.x } else { f32::NAN }, y: if p.alive { p.y } else { f32::NAN }, al: p.alive, hp, money: p.money as f32, wc: wclass(weapon_item_id(s, p.weapon)), hb: s.bomb == Bomb::Carried(i), pl };
            if hp < self.hp[i] - 0.5 || (self.al[i] && !p.alive) { if !self.first[i] { self.first[i] = true; self.pend[i] = Some(1); } }
            if self.al[i] && !p.alive { let sd = i / 5; for j in sd * 5..sd * 5 + 5 { if s.p[j].alive { self.pend[j] = Some(2); } } }
            self.hp[i] = hp; self.al[i] = p.alive;
        }
        self.snaps.push(sn);
        if self.plant.is_none() { if let Bomb::Planted { site, .. } = s.bomb { self.plant = Some((tk, site.saturating_sub(1))); for i in 0..10 { if s.p[i].alive { self.pend[i] = Some(3); } } } }
    }
    /// Record a periodic (2 s grid) decision for prev_* features.
    pub fn note(&mut self, s: &Sim, i: usize, label: usize) { self.hist[i].push((s.tick as u32, label)); }
    pub fn obs(&self, s: &Sim, _pm: &PlaceMap, i: usize, trig: usize) -> Vec<f32> {
        let now = s.tick as u32; let team: [u8; 10] = std::array::from_fn(|q| if q < 5 { 2 } else { 3 });
        let prev = self.hist[i].iter().rev().find(|h| h.0 + 96 <= now).map(|h| h.1).unwrap_or(13);
        let ev: Vec<(u32, usize, usize)> = s.kev.clone();
        feats_py(&self.snaps, &team, i, &ev, &ev, self.plant, trig, prev, &self.ps, &Cfg { step: 8, tps: 16.0, sps: 2.0, bl: 8, bs: 2 })
    }
}

pub fn softv(z: &[f32]) -> Vec<f32> { let mx = z.iter().cloned().fold(f32::MIN, f32::max); let mut o: Vec<f32> = z.iter().map(|v| (v - mx).exp()).collect(); let t: f32 = o.iter().sum(); for v in o.iter_mut() { *v /= t; } o }
pub fn softmax(z: &[f32]) -> [f32; NI] { let v = softv(z); let mut o = [0.0; NI]; o.copy_from_slice(&v[..NI]); o }
pub fn sample(p: &[f32], u: f32) -> usize { let mut a = 0.0; for (k, v) in p.iter().enumerate() { a += v; if u < a { return k; } } p.len() - 1 }

pub trait IntentPolicy { fn probs(&self, obs: &[f32], theta: &[f32]) -> [f32; NI]; }
/// Hand-written stub on the 150-feature obs (o[0]=t/100 s, o[2]=is_T, o[7]=planted); theta adds to logits.
pub struct Stub;
impl IntentPolicy for Stub {
    fn probs(&self, o: &[f32], th: &[f32]) -> [f32; NI] {
        let (t, is_t, bomb) = (o[0] * 100.0 / 115.0, o[2], o[7]); let mut z = [0.0f32; NI];
        if is_t > 0.5 { z[1] = 1.0; z[2] = 1.0; z[6] = 0.5; z[5] = 0.5; z[4] = 0.2; if bomb > 0.9 { z[10] = 1.0; z[9] = -3.0; } if t > 0.4 { z[8] = 1.5; } }
        else { z[0] = 2.0; z[3] = 0.5 + t; z[5] = 0.5; if bomb > 0.9 { z[9] = 4.0; z[0] = -2.0; } }
        for k in 0..NI { z[k] += th.get(k).copied().unwrap_or(0.0); }
        softmax(&z)
    }
}

/// Exported intent model (data/derived/intent_model.txt): shared trunk, intent head, target-place head, per-entity theta.
#[derive(Clone)]
pub struct Real { pub nf: usize, pub h: usize, pub places: Vec<String>, w1: Vec<f32>, b1: Vec<f32>, w2: Vec<f32>, b2: Vec<f32>, w3: Vec<f32>, b3: Vec<f32>, ui: Vec<f32>, ut: Vec<f32>, pub th: Vec<f32>, pub ths: Vec<f32>, ab: Option<(Vec<f32>, Vec<f32>)> }
impl Real {
    pub fn parse(txt: &str) -> Result<Real, String> {
        let first = txt.lines().next().ok_or("empty")?;
        let places: Vec<String> = first.split(" | ").find(|s| s.starts_with("PLACES ")).ok_or("no PLACES")?["PLACES ".len()..].split(',').map(|s| s.to_string()).collect();
        let mut m: HashMap<String, (usize, usize, Vec<f32>)> = HashMap::new();
        let mut it = txt.lines().skip(1).filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
        while let Some(l) = it.next() {
            let t: Vec<&str> = l.split_whitespace().collect();
            if t.len() == 3 { if let (Ok(r), Ok(c)) = (t[1].parse::<usize>(), t[2].parse::<usize>()) {
                let mut v = Vec::with_capacity(r * c);
                while v.len() < r * c { let l = it.next().ok_or("short matrix")?; for x in l.split_whitespace() { v.push(x.parse::<f32>().map_err(|e| e.to_string())?); } }
                if v.len() != r * c { return Err(format!("{} size", t[0])); }
                m.insert(t[0].into(), (r, c, v)); } }
        }
        let h = m.get("b1").map(|x| x.1).ok_or("missing b1")?;
        let mut g = |k: &str, r: usize, c: usize| -> Result<Vec<f32>, String> { let (a, b, v) = m.remove(k).ok_or(format!("missing {k}"))?; if (r != 0 && a != r) || (c != 0 && b != c) { return Err(format!("{k} shape {a}x{b}")); } Ok(v) };
        let w1 = g("W1", 0, 0)?; let nf = w1.len() / h;
        let (np, ni) = (places.len(), NI);
        let (w1, b1, w2, b2, w3, b3) = (w1, g("b1", 1, h)?, g("W2", h, ni)?, g("b2", 1, ni)?, g("W3", h, np)?, g("b3", 1, np)?);
        let (ui, ut, th, ths) = (g("Ui", ni, DT)?, g("Ut", np, DT)?, g("th", 0, DT)?, g("ths", 0, DT)?);
        let ab = match (g("A", DT, h), g("Bm", DT, h)) { (Ok(a), Ok(b)) => Some((a, b)), _ => None };
        Ok(Real { nf, h, places, w1, b1, w2, b2, w3, b3, ui, ut, th, ths, ab })
    }
    pub fn load(p: &str) -> Result<Real, String> { Real::parse(&std::fs::read_to_string(p).map_err(|e| e.to_string())?) }
    /// ES parameter count: W2 | b2 | Ui.
    pub fn nparam(&self) -> usize { self.w2.len() + self.b2.len() + self.ui.len() }
    /// Copy with d (layout W2|b2|Ui) added to the decision head.
    pub fn perturbed(&self, d: &[f32]) -> Real {
        let mut r = self.clone(); let (a, b) = (r.w2.len(), r.w2.len() + r.b2.len());
        for (v, x) in r.w2.iter_mut().zip(&d[..a]) { *v += x; } for (v, x) in r.b2.iter_mut().zip(&d[a..b]) { *v += x; } for (v, x) in r.ui.iter_mut().zip(&d[b..]) { *v += x; }
        r
    }
    pub fn theta_eff(&self, u: usize, is_t: bool) -> Vec<f32> { let s = 2 * u + is_t as usize; (0..DT).map(|d| self.th[u * DT + d] + self.ths[s * DT + d]).collect() }
    /// (intent probs, target-place probs) for features x and effective theta.
    pub fn probs(&self, x: &[f32], th: &[f32]) -> ([f32; NI], Vec<f32>) {
        let mut h: Vec<f32> = (0..self.h).map(|j| (self.b1[j] + (0..self.nf).map(|k| x[k] * self.w1[k * self.h + j]).sum::<f32>()).max(0.0)).collect();
        if let Some((a, b)) = &self.ab { for j in 0..self.h { let (ta, tb) = (0..DT).fold((0.0, 0.0), |c, d| (c.0 + th[d] * a[d * self.h + j], c.1 + th[d] * b[d * self.h + j])); h[j] = h[j] * (1.0 + ta) + tb; } }
        let head = |w: &[f32], b: &[f32], u: &[f32], n: usize| -> Vec<f32> { (0..n).map(|k| b[k] + (0..self.h).map(|j| h[j] * w[j * n + k]).sum::<f32>() + (0..DT).map(|d| u[k * DT + d] * th[d]).sum::<f32>()).collect() };
        (softmax(&head(&self.w2, &self.b2, &self.ui, NI)), softv(&head(&self.w3, &self.b3, &self.ut, self.places.len())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{combat::Combat, map::Map};
    use std::rc::Rc;
    fn env() -> (Rc<Map>, Rc<Combat>, PlaceMap) {
        let m = Rc::new(Map::load("stubs/dust2_grid_full.json").unwrap()); let c = Rc::new(Combat::load("stubs/combat.json").unwrap());
        let pm = PlaceMap::load("stubs/grid_places.txt", &m); (m, c, pm)
    }
    #[test] fn place_map_known_cell() {
        let (m, _, pm) = env(); let b = pm.id("BombsiteB"); assert!(b > 0);
        assert_eq!(pm.place_of(pm.cen[b]), b); let sg = m.site_goal[1]; assert_eq!(pm.name(pm.place_of(sg)), "BombsiteB");
    }
    #[test] fn trade_near_mate_still_reaches_target_place() {
        let (m, c, pm) = env(); let mut s = Sim::new(m, c, 1); s.rng = Rng::new(3); s.match_over = true; s.next_round();
        s.p[1].hp = 1_000_000; let mut a = [Action::None; 10]; let b = pm.id("BombsiteB"); let mut ok = false;
        for _ in 0..2400 { if s.done { break; } if s.tick % 8 == 0 { for k in 0..5 { a[k] = exec(&s, &pm, k, 5, b); } } s.step(&a, 1);
            if s.cell_xy(1).map(|c| pm.place_of(c)) == Some(b) { ok = true; break; } }
        assert!(ok, "trade intent huddled and never reached BombsiteB");
    }
    #[test] fn advance_b_reaches_site() {
        let (m, c, pm) = env(); let mut s = Sim::new(m, c, 1); s.rng = Rng::new(3); s.match_over = true; s.next_round();
        s.p[1].hp = 1_000_000; let mut a = [Action::None; 10]; let b = pm.id("BombsiteB"); let mut ok = false;
        for _ in 0..2400 { if s.done { break; } if s.tick % 8 == 0 { a[1] = exec(&s, &pm, 1, 2, b); } else { a[1] = Action::None; } s.step(&a, 1);
            if s.cell_xy(1).map(|c| pm.place_of(c)) == Some(b) { ok = true; break; } }
        assert!(ok, "never reached BombsiteB");
    }
    #[test] fn weapon_class_maps_sim_slots_to_item_ids() {
        let (m, c, pm) = env(); let mut s = Sim::new(m, c, 1); s.rng = Rng::new(3); s.match_over = true; s.next_round();
        let (tr, ctr, tp) = (s.cb.t_rifle, s.cb.ct_rifle, s.cb.t_pistol);
        assert_eq!(wclass(weapon_item_id(&s, tr)), 2); assert_eq!(wclass(weapon_item_id(&s, ctr)), 2); assert_eq!(wclass(weapon_item_id(&s, tp)), 0);
        s.p[0].weapon = tr; let mut f = Feat::new(&pm, &Real::load("stubs/intent_model.txt").unwrap().places); f.update(&s, &pm);
        assert_eq!(f.obs(&s, &pm, 0, 0)[19 + 2], 1.0);
    }
    #[test] fn real_model_and_features() {
        let r = Real::load("stubs/intent_model.txt").unwrap(); assert_eq!(r.nf, NF); assert_eq!(r.places.len(), NPL);
        let (m, c, pm) = env(); let mut s = Sim::new(m, c, 1); s.rng = Rng::new(3); s.match_over = true; s.next_round();
        let mut f = Feat::new(&pm, &r.places); for _ in 0..64 { s.step(&[Action::None; 10], 1); if s.tick % 8 == 0 { f.update(&s, &pm); } }
        for i in [0, 7] { let x = f.obs(&s, &pm, i, 0); assert_eq!(x.len(), r.nf);
            let (pi, pt) = r.probs(&x, &r.theta_eff(3, i < 5)); assert!((pi.iter().sum::<f32>() - 1.0).abs() < 1e-4 && (pt.iter().sum::<f32>() - 1.0).abs() < 1e-4); }
    }
    /// Rebuild Python features from the raw state in tests/parity20.txt (scripts/parity.py); every feature must be within 1e-4.
    #[test] fn parity20() {
        let txt = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/parity20.txt")).unwrap();
        let names: Vec<String> = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/derived/intent_features.txt")).map(|t| t.lines().map(|l| l.to_string()).collect()).unwrap_or_default();
        let ev = |l: &str| -> Vec<(u32, usize, usize)> { l.split_whitespace().skip(1).map(|w| { let v: Vec<usize> = w.split(',').map(|a| a.parse().unwrap()).collect(); (v[0] as u32, v[1], v[2]) }).collect() };
        let (mut bad, mut n) = (std::collections::BTreeMap::<usize, f32>::new(), 0);
        let (mut slot, mut i, mut trig, mut prev, mut team, mut ps, mut h, mut k, mut pl, mut sn, mut x) = (0, 0, 0, 0, [0u8; 10], vec![], vec![], vec![], None, vec![], vec![]);
        for l in txt.lines() {
            let (tag, rest) = l.split_once(' ').unwrap_or((l, ""));
            match tag {
                "P" => { let v: Vec<usize> = rest.split(' ').map(|a| a.parse().unwrap()).collect(); slot = v[0]; i = v[1]; trig = v[2]; prev = v[3]; sn.clear(); }
                "T" => for (q, w) in rest.split(' ').enumerate() { team[q] = w.parse().unwrap(); },
                "PS" => ps = rest.split(' ').map(|a| a.parse::<i8>().unwrap()).collect::<Vec<_>>(),
                "H" => h = ev(l), "K" => k = ev(l),
                "PL" => pl = rest.split_whitespace().next().map(|w| { let (a, b) = w.split_once(',').unwrap(); (a.parse().unwrap(), b.parse().unwrap()) }),
                "S" => { let w: Vec<&str> = rest.split(' ').collect(); let mut a = [Snap::default(); 10];
                    for q in 0..10 { let c = &w[q * 8..q * 8 + 8]; a[q] = Snap { x: c[0].parse().unwrap(), y: c[1].parse().unwrap(), al: c[2] == "1", hp: c[3].parse().unwrap(), money: c[4].parse().unwrap(), wc: c[5].parse().unwrap(), hb: c[6] == "1", pl: c[7].parse().unwrap() }; }
                    sn.push(a); }
                "X" => { x = rest.split(' ').map(|a| a.parse::<f32>().unwrap()).collect::<Vec<_>>();
                    assert_eq!(sn.len(), i + 1);
                    let f = feats_py(&sn, &team, slot, &h, &k, pl, trig, prev, &ps, &Cfg { step: 16, tps: 64.0, sps: 4.0, bl: 16, bs: 4 });
                    for j in 0..NF { let d = (f[j] - x[j]).abs(); if d > 1e-4 { let e = bad.entry(j).or_insert(0.0); *e = e.max(d); } } n += 1; }
                _ => {}
            }
        }
        assert_eq!(n, 20);
        let rep: Vec<String> = bad.iter().map(|(j, d)| format!("{}:{}:{:.4}", j, names.get(*j).map(|s| s.as_str()).unwrap_or("?"), d)).collect();
        assert!(bad.is_empty(), "mismatching features: {}", rep.join(" "));
    }
}
