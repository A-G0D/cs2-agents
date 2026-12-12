use crate::combat::Combat;
use crate::map::{Map, Pather};
use std::rc::Rc;

pub const ROUND_TICKS: u32 = 115 * 16;
pub const PLANT_TICKS: u16 = 52; // 3.2 s
pub const FUSE_TICKS: u32 = 40 * 16;
pub const SMOKE_TICKS: u32 = 18 * 16;
pub const SMOKE_R: f32 = 144.0;
pub const FLASH_R: f32 = 600.0;
const RUN: f32 = 250.0 / 16.0;
const WALK: f32 = 130.0 / 16.0;
const COMBAT_EVERY: u32 = 4;
const MAX_VIEW: f32 = 2500.0;
const REACT_SIG: f32 = 1.3;
const POST_PLANT_EDGE: f32 = 0.3;
const COS45: f32 = 0.70710678;
pub const T: usize = 0;
pub const CT: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Item { Rifle, Armor, Kit, Smoke, Flash }
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action { None, Move { x: u16, y: u16, walk: bool }, Hold(f32), Smoke(u16, u16), Flash(u16, u16), Plant, Defuse, Buy(Item) }
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act { Idle, Move, Hold, Plant, Defuse }
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bomb { Carried(usize), Dropped(f32, f32), Planted { x: f32, y: f32, site: u8, at: u32 } }

#[derive(Clone)]
pub struct Player {
    pub alive: bool, pub x: f32, pub y: f32, pub hp: i32, pub armor: bool, pub kit: bool,
    pub weapon: usize, pub money: i32, pub smokes: u8, pub flashes: u8, pub face: f32,
    pub path: Vec<u32>, pub goal: u32, pub walk: bool, pub act: Act, pub prog: u16, pub blind_until: u32,
}
pub struct Smoke { pub x: f32, pub y: f32, pub end: u32 }
struct Nade { land: u32, x: f32, y: f32, flash: bool }

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng { let mut z = seed.wrapping_add(0x9E3779B97F4A7C15); z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); Rng((z ^ (z >> 31)) | 1) }
    pub fn next(&mut self) -> u64 { let mut x = self.0; x ^= x << 13; x ^= x >> 7; x ^= x << 17; self.0 = x; x }
    pub fn f(&mut self) -> f32 { (self.next() >> 40) as f32 / 16777216.0 }
    pub fn norm(&mut self) -> f32 { let u = self.f().max(1e-7); let v = self.f(); (-2.0 * u.ln()).sqrt() * (6.2831853 * v).cos() }
}

/// Calibratable knobs; Default = calibrated values.
#[derive(Clone, Copy, Debug)]
pub struct Tune { pub react_sig: f32, pub hold_pen: f32, pub fire_mul: f32, pub run_mul: f32, pub plant_ticks: u16, pub rot_delay: u32, pub defuse_mul: f32, pub agg_p: f32, pub commit: u32, pub ct_sig: f32, pub ct_edge: f32 }
impl Default for Tune { fn default() -> Tune { Tune { react_sig: 1.8725199, hold_pen: 0.10, fire_mul: 1.0, run_mul: 0.7692308, plant_ticks: 40, rot_delay: 68, defuse_mul: 0.7, agg_p: 0.6, commit: 1144, ct_sig: REACT_SIG, ct_edge: 0.059 } } }

pub struct Sim {
    pub tune: Tune,
    pub map: Rc<Map>, pub cb: Rc<Combat>, pub pather: Pather, pub rng: Rng,
    // Last decision tick at which each group size was present at the split.
    grouped_at: [Option<u32>; 5],
    pub p: Vec<Player>, pub tick: u32, pub smokes: Vec<Smoke>, nades: Vec<Nade>, pub bomb: Bomb,
    pub done: bool, pub winner: Option<usize>,
    /// team-shared last-seen enemies: mem[side][enemy local idx] = (x, y, tick seen); tick 0 = never
    pub mem: [[(f32, f32, u32); 5]; 2],
    holder: [[u8; 5]; 5], duel: [[[f32; 2]; 5]; 5], pub t_site: u8, pub ct_agg: bool, /// first-seen duel wins, total
    pub fs: [u32; 2], terr: Vec<(u32, u32, bool)>,
    pub real: Option<std::sync::Arc<crate::realworld::RealWorld>>, pub rpath: Vec<Vec<(f32, f32)>>,
    pub round: u32, pub squad_t: usize, pub score: [u8; 2], pub streak: [u32; 2], pub last_income: [i32; 2],
    pub kills: [u32; 2], pub kev: Vec<(u32, usize, usize)>, pub kinfo: Vec<(f32, usize, bool)>, pub dst: Vec<(usize, bool, bool)>, dix: [[usize; 5]; 5], survived: [bool; 10], fresh: bool, pub match_over: bool, pub full_buy: bool,
}

fn dist(a: (f32, f32), b: (f32, f32)) -> f32 { ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt() }
fn seg_dist(c: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1); let l2 = dx * dx + dy * dy;
    let t = if l2 < 1e-6 { 0.0 } else { (((c.0 - a.0) * dx + (c.1 - a.1) * dy) / l2).clamp(0.0, 1.0) };
    dist(c, (a.0 + t * dx, a.1 + t * dy))
}
pub fn loss_bonus(streak: u32) -> i32 { 1400 + 500 * (streak.clamp(1, 5) as i32 - 1) }

impl Sim {
    pub fn new(map: Rc<Map>, cb: Rc<Combat>, seed: u64) -> Sim {
        let blank = Player { alive: true, x: 0., y: 0., hp: 100, armor: false, kit: false, weapon: 0, money: 800, smokes: 0, flashes: 0, face: 0., path: Vec::new(), goal: u32::MAX, walk: false, act: Act::Idle, prog: 0, blind_until: 0 };
        let pather = Pather::new(&map);
        let mut s = Sim { grouped_at: [None; 5], tune: Tune::default(), map, cb, pather, rng: Rng::new(seed), p: vec![blank; 10], tick: 0, smokes: vec![], nades: vec![], bomb: Bomb::Carried(0),
            done: false, winner: None, mem: [[(0., 0., 0); 5]; 2], holder: [[0; 5]; 5], duel: [[[0.; 2]; 5]; 5], t_site: 0, ct_agg: false, fs: [0; 2], terr: vec![(u32::MAX, 0, false); 25],
            real: None, rpath: vec![Vec::new(); 10], round: 0, squad_t: 0, score: [0; 2], streak: [0; 2], last_income: [0; 2], kills: [0; 2], kev: vec![], kinfo: vec![], dst: vec![], dix: [[0; 5]; 5], survived: [false; 10], fresh: true, match_over: false, full_buy: false };
        s.start_round();
        s
    }
    /// Real-world mode: nav-mesh movement, BVH LOS, CSV weapons. Grid stays the action space.
    pub fn new_real(map: Rc<Map>, cb: Rc<Combat>, seed: u64, rw: std::sync::Arc<crate::realworld::RealWorld>) -> Sim {
        let mut s = Sim::new(map, cb, seed); s.real = Some(rw); s.place_spawns(); s
    }
    pub fn place_spawns(&mut self) {
        let Some(rw) = self.real.clone() else { return };
        for i in 0..10 {
            let sp = if i < 5 { rw.spawn_t } else { rw.spawn_ct };
            let k = (i % 5) as f32;
            let p = &mut self.p[i]; p.x = sp.0 + 24.0 * (k - 2.0); p.y = sp.1 + 24.0 * ((i % 2) as f32);
            self.rpath[i].clear();
            let tgt = if i < 5 { rw.spawn_ct } else { rw.spawn_t };
            p.face = (tgt.1 - p.y).atan2(tgt.0 - p.x);
        }
    }
    fn wname(&self, w: usize) -> &str {
        let n = self.cb.names.get(w).map(|s| s.as_str()).unwrap_or("");
        if self.cb.names.get(w).is_some() && !n.is_empty() { n } else if w == self.cb.t_rifle { "ak47" } else if w == self.cb.ct_rifle { "m4a1" } else if w == self.cb.t_pistol { "glock" } else { "usp_silencer" }
    }
    pub fn side(i: usize) -> usize { i / 5 }
    pub fn cell_xy(&self, i: usize) -> Option<usize> { self.map.idx_of(self.p[i].x, self.p[i].y) }
    pub fn at_split(&self) -> usize {
        (0..5).filter(|&i| {
            let p = &self.p[i];
            let (x, y) = self.map.center(self.map.waypoint[i % 2]);
            p.alive && (x - p.x).abs() < 120.0 && (y - p.y).abs() < 120.0
        }).count()
    }

    pub fn grouped_since(&self, start: u32, need: usize) -> bool {
        need == 0 || self.grouped_at[need - 1].is_some_and(|t| t >= start)
            || (self.tick >= start && self.at_split() >= need)
    }

    pub fn alive_count(&self, side: usize) -> usize { self.p[side * 5..side * 5 + 5].iter().filter(|p| p.alive).count() }

    fn start_round(&mut self) {
        let (m, cb) = (self.map.clone(), self.cb.clone());
        for i in 0..10 {
            let side = i / 5;
            let keep = !self.fresh && self.survived[i];
            let p = &mut self.p[i];
            if self.fresh { p.money = 800; }
            if !keep { p.weapon = if side == T { cb.t_pistol } else { cb.ct_pistol }; p.armor = false; p.kit = false; p.smokes = 0; p.flashes = 0; }
            p.alive = true; p.hp = 100; p.path.clear(); p.goal = u32::MAX; p.act = Act::Idle; p.prog = 0; p.blind_until = 0;
            let sp = if side == T { m.spawn_t[(i % 5) % m.spawn_t.len()] } else { m.spawn_ct[(i % 5) % m.spawn_ct.len()] };
            p.x = sp.0; p.y = sp.1;
            let tgt = if side == T { m.ct_center } else { m.t_center };
            p.face = (tgt.1 - p.y).atan2(tgt.0 - p.x);
            self.buy_rule(i);
        }
        self.fresh = false;
        self.grouped_at = [None; 5];
        self.tick = 0; self.done = false; self.winner = None; self.smokes.clear(); self.nades.clear();
        self.bomb = Bomb::Carried(0); self.mem = [[(0., 0., 0); 5]; 2]; self.holder = [[0; 5]; 5]; self.t_site = (self.rng.next() % 2) as u8; self.ct_agg = self.rng.f() < self.tune.agg_p;
        for t in self.terr.iter_mut() { *t = (u32::MAX, 0, false); }
        self.kills = [0; 2]; self.kev.clear(); self.kinfo.clear(); self.dst.clear();
        if self.real.is_some() { self.place_spawns(); }
        if self.full_buy { self.buy_full(0); self.buy_full(1); }
    }
    pub fn buy_full(&mut self, side: usize) { for i in side*5..side*5+5 { self.p[i].money = 16000; self.buy(i, Item::Rifle); self.buy(i, Item::Armor); if side == 1 { self.buy(i, Item::Kit); } } }
    /// Auto-buy: full buy if affordable, else armor/utility on partial, else save.
    fn buy_rule(&mut self, i: usize) {
        let side = i / 5; let cb = self.cb.clone();
        let rifle = if side == T { cb.t_rifle } else { cb.ct_rifle };
        let p = &self.p[i];
        let full = cb.prices[rifle] + cb.armor_price;
        if p.weapon != rifle && p.money >= full { self.buy(i, Item::Rifle); self.buy(i, Item::Armor); }
        else if p.money >= 1500 || (self.round % 12 == 0 && p.money >= cb.armor_price) { self.buy(i, Item::Armor); }
        if side == CT { self.buy(i, Item::Kit); }
        self.buy(i, Item::Smoke); self.buy(i, Item::Flash);
    }
    pub fn buy(&mut self, i: usize, it: Item) -> bool {
        let cb = self.cb.clone(); let side = i / 5;
        let p = &mut self.p[i];
        let rifle = if side == T { cb.t_rifle } else { cb.ct_rifle };
        let (cost, ok) = match it {
            Item::Rifle => (cb.prices[rifle], p.weapon != rifle),
            Item::Armor => (cb.armor_price, !p.armor),
            Item::Kit => (cb.kit_price, !p.kit && side == CT),
            Item::Smoke => (cb.smoke_price, p.smokes < 1),
            Item::Flash => (cb.flash_price, p.flashes < 2),
        };
        if !ok || p.money < cost { return false; }
        p.money -= cost;
        match it { Item::Rifle => p.weapon = rifle, Item::Armor => p.armor = true, Item::Kit => p.kit = true, Item::Smoke => p.smokes += 1, Item::Flash => p.flashes += 1 }
        true
    }

    /// Ends the round: economy + score. Winner is a side (T=0 / CT=1).
    pub fn finish(&mut self, winner: usize) {
        if self.done { return; }
        self.done = true; self.winner = Some(winner);
        let planted = matches!(self.bomb, Bomb::Planted { .. });
        let obj = planted && (winner == CT || matches!(self.bomb, Bomb::Planted { at, .. } if self.tick >= at));
        for side in 0..2 {
            let inc = if side == winner { self.streak[side] = self.streak[side].saturating_sub(1); if obj { 3500 } else { 3250 } }
                      else { self.streak[side] = (self.streak[side] + 1).min(5); loss_bonus(self.streak[side]) + if side == T && planted { 800 } else { 0 } };
            self.last_income[side] = inc;
            for p in &mut self.p[side * 5..side * 5 + 5] { p.money = (p.money + inc).min(16000); }
        }
        let squad = if winner == T { self.squad_t } else { 1 - self.squad_t };
        self.score[squad] += 1;
        for i in 0..10 { self.survived[i] = self.p[i].alive; }
        if self.score[squad] >= 13 || self.round >= 23 { self.match_over = true; }
    }
    /// Advance to next round of the match (starts a new match when over).
    pub fn next_round(&mut self) {
        if self.match_over { self.round = 0; self.score = [0; 2]; self.streak = [0; 2]; self.squad_t = 0; self.fresh = true; self.match_over = false; }
        else {
            self.round += 1;
            if self.round == 12 { self.squad_t = 1 - self.squad_t; self.streak = [0; 2]; self.fresh = true; }
        }
        self.start_round();
    }

    pub fn path(&mut self, from: usize, to: usize) -> Option<Vec<u32>> { let m = self.map.clone(); self.pather.path(&m, from, to) }

    pub fn los(&self, a: (f32, f32), b: (f32, f32)) -> bool {
        for s in &self.smokes { if seg_dist((s.x, s.y), a, b) < SMOKE_R { return false; } }
        if let Some(rw) = &self.real { return rw.los_xy(a, b); }
        self.map.los(a, b)
    }

    pub fn apply(&mut self, i: usize, a: Action) {
        if !self.p[i].alive || self.done { return; }
        let m = self.map.clone();
        match a {
            Action::None => {}
            Action::Move { x, y, walk } => {
                let g = y as usize * m.w + x as usize;
                if (x as usize) >= m.w || (y as usize) >= m.h { return; }
                if let Some(rw) = self.real.clone() {
                    let p = &self.p[i];
                    if p.act == Act::Move && p.goal == g as u32 { self.p[i].walk = walk; return; }
                    let c = m.center(g);
                    match rw.path((p.x, p.y), c) {
                        Some(mut wp) => { wp.reverse(); self.rpath[i] = wp; let p = &mut self.p[i]; p.path = vec![0; 1]; p.goal = g as u32; p.walk = walk; p.act = Act::Move; p.prog = 0; }
                        None => { self.p[i].act = Act::Idle; self.p[i].path.clear(); self.rpath[i].clear(); }
                    }
                    return;
                }
                let p = &self.p[i];
                if p.act == Act::Move && p.goal == g as u32 { self.p[i].walk = walk; return; }
                let Some(s) = self.cell_xy(i) else { return };
                match self.pather.path(&m, s, g) {
                    Some(path) => { let p = &mut self.p[i]; p.path = path; p.goal = g as u32; p.walk = walk; p.act = Act::Move; p.prog = 0; }
                    None => { self.p[i].act = Act::Idle; self.p[i].path.clear(); }
                }
            }
            Action::Hold(ang) => { let p = &mut self.p[i]; p.act = Act::Hold; p.face = ang; p.path.clear(); p.goal = u32::MAX; p.prog = 0; }
            Action::Smoke(x, y) | Action::Flash(x, y) => {
                let flash = matches!(a, Action::Flash(..));
                if (x as usize) >= m.w || (y as usize) >= m.h { return; }
                let c = m.center(y as usize * m.w + x as usize);
                let from = (self.p[i].x, self.p[i].y);
                if dist(from, c) > 1200.0 || !m.los(from, c) { return; }
                let p = &mut self.p[i];
                if flash { if p.flashes == 0 { return; } p.flashes -= 1; } else { if p.smokes == 0 { return; } p.smokes -= 1; }
                self.nades.push(Nade { land: self.tick + if flash { 12 } else { 16 }, x: c.0, y: c.1, flash });
            }
            Action::Plant => {
                let on_site = self.cell_xy(i).map_or(false, |c| m.site[c] != 0);
                if self.bomb == Bomb::Carried(i) && on_site {
                    let p = &mut self.p[i]; if p.act != Act::Plant { p.prog = 0; } p.act = Act::Plant; p.path.clear(); p.goal = u32::MAX;
                }
            }
            Action::Defuse => {
                if let Bomb::Planted { x, y, .. } = self.bomb {
                    if i >= 5 && dist((self.p[i].x, self.p[i].y), (x, y)) <= 64.0 {
                        let p = &mut self.p[i]; if p.act != Act::Defuse { p.prog = 0; } p.act = Act::Defuse; p.path.clear(); p.goal = u32::MAX;
                    }
                }
            }
            Action::Buy(it) => { if self.tick < 16 { self.buy(i, it); } }
        }
    }

    /// Advance `n` ticks (stops early when the round ends).
    pub fn step(&mut self, acts: &[Action; 10], n: u32) {
        for i in 0..10 { self.apply(i, acts[i]); }
        for _ in 0..n { if self.done { break; } self.tick1(); }
    }

    pub fn tick1(&mut self) {
        if self.done { return; }
        if self.tick % 8 == 0 {
            let count = self.at_split();
            self.grouped_at[..count].fill(Some(self.tick));
        }
        self.tick += 1;
        let m = self.map.clone();
        for i in 0..10 {
            if !self.p[i].alive { continue; }
            match self.p[i].act {
                Act::Move if self.real.is_some() => {
                    let sp = self.real.as_ref().unwrap().wpn(self.wname(self.p[i].weapon)).speed / 16.0;
                    let p = &mut self.p[i];
                    let step = sp * if p.walk { 0.52 } else { self.tune.run_mul };
                    if let Some(&c) = self.rpath[i].last() {
                        let (dx, dy) = (c.0 - p.x, c.1 - p.y); let d = (dx * dx + dy * dy).sqrt();
                        p.face = dy.atan2(dx);
                        if d <= step { p.x = c.0; p.y = c.1; self.rpath[i].pop(); } else { p.x += dx / d * step; p.y += dy / d * step; }
                    }
                    if self.rpath[i].is_empty() { p.path.clear(); p.act = Act::Idle; p.goal = u32::MAX; }
                }
                Act::Move => {
                    let p = &mut self.p[i];
                    let step = if p.walk { WALK } else { RUN * self.tune.run_mul };
                    if let Some(&nx) = p.path.last() {
                        let c = m.center(nx as usize);
                        let (dx, dy) = (c.0 - p.x, c.1 - p.y); let d = (dx * dx + dy * dy).sqrt();
                        p.face = dy.atan2(dx);
                        if d <= step { p.x = c.0; p.y = c.1; p.path.pop(); } else { p.x += dx / d * step; p.y += dy / d * step; }
                    }
                    if p.path.is_empty() { p.act = Act::Idle; p.goal = u32::MAX; }
                }
                Act::Plant => {
                    self.p[i].prog += 1;
                    if self.p[i].prog >= self.tune.plant_ticks {
                        let (x, y) = (self.p[i].x, self.p[i].y);
                        let site = self.cell_xy(i).map_or(1, |c| m.site[c].max(1));
                        self.bomb = Bomb::Planted { x, y, site, at: self.tick + FUSE_TICKS };
                        self.p[i].act = Act::Idle; self.p[i].prog = 0;
                    }
                }
                Act::Defuse => {
                    self.p[i].prog += 1;
                    if self.p[i].prog as f32 >= self.tune.defuse_mul * if self.p[i].kit { 80.0 } else { 160.0 } { self.finish(CT); return; }
                }
                _ => {}
            }
        }
        if !self.nades.is_empty() { self.land_nades(); }
        if self.tick % 16 == 0 { let t = self.tick; self.smokes.retain(|s| s.end > t); }
        if let Bomb::Dropped(bx, by) = self.bomb {
            for i in 0..5 { if self.p[i].alive && dist((self.p[i].x, self.p[i].y), (bx, by)) < 40.0 { self.bomb = Bomb::Carried(i); break; } }
        }
        if self.tick % COMBAT_EVERY == 0 { self.combat(); }
        self.check_end();
    }

    fn land_nades(&mut self) {
        let t = self.tick;
        let mut i = 0;
        while i < self.nades.len() {
            if self.nades[i].land > t { i += 1; continue; }
            let n = self.nades.swap_remove(i);
            if !n.flash { self.smokes.push(Smoke { x: n.x, y: n.y, end: t + SMOKE_TICKS }); continue; }
            for j in 0..10 {
                let p = &self.p[j];
                if !p.alive { continue; }
                let d = dist((p.x, p.y), (n.x, n.y));
                if d > FLASH_R || !self.los((n.x, n.y), (p.x, p.y)) { continue; }
                let ang = (n.y - p.y).atan2(n.x - p.x);
                if d < 1.0 || (ang - p.face).cos() > 0.0 { self.p[j].blind_until = t + 32; }
            }
        }
    }

    fn terrain_los(&mut self, i: usize, j: usize, ci: usize, cj: usize) -> bool {
        if let Some(rw) = &self.real { return rw.los_areas(ci, cj); }
        let k = i * 5 + j;
        let (a, b, r) = self.terr[k];
        if a == ci as u32 && b == cj as u32 { return r; }
        let w = self.map.w;
        let r = self.map.los_cells((ci % w) as i32, (ci / w) as i32, (cj % w) as i32, (cj / w) as i32);
        self.terr[k] = (ci as u32, cj as u32, r);
        r
    }

    fn combat(&mut self) {
        let dt = COMBAT_EVERY as f32 / 16.0;
        let t = self.tick;
        let mut fv = [(0f32, 0f32); 10];
        let mut cells = [usize::MAX; 10];
        for i in 0..10 { let p = &self.p[i]; fv[i] = (p.face.cos(), p.face.sin()); if p.alive { cells[i] = match &self.real { Some(rw) => rw.area_of(p.x, p.y), None => self.map.idx_of(p.x, p.y) }.unwrap_or(usize::MAX); } }
        let mut dmg = [0i32; 10]; let mut by = [usize::MAX; 10];
        let mut aim = [(f32::MAX, 0f32); 10];
        for i in 0..5 {
            if !self.p[i].alive || cells[i] == usize::MAX { continue; }
            for j in 0..5 {
                let jj = 5 + j;
                if !self.p[jj].alive || cells[jj] == usize::MAX { continue; }
                let (dx, dy) = (self.p[jj].x - self.p[i].x, self.p[jj].y - self.p[i].y);
                let d2 = dx * dx + dy * dy;
                if d2 > MAX_VIEW * MAX_VIEW { self.holder[i][j] = 0; continue; }
                let d = d2.sqrt();
                let si = self.p[i].blind_until <= t && fv[i].0 * dx + fv[i].1 * dy >= COS45 * d;
                let sj = self.p[jj].blind_until <= t && -(fv[jj].0 * dx + fv[jj].1 * dy) >= COS45 * d;
                if !(si || sj) { self.holder[i][j] = 0; continue; }
                let (pi, pj) = ((self.p[i].x, self.p[i].y), (self.p[jj].x, self.p[jj].y));
                if !self.terrain_los(i, j, cells[i], cells[jj]) || self.smokes.iter().any(|s| seg_dist((s.x, s.y), pi, pj) < SMOKE_R) { self.holder[i][j] = 0; continue; }
                if self.holder[i][j] == 0 {
                    let h = if si && !sj { 1 } else if sj && !si { 2 } else if self.rng.f() < 0.5 { 1 } else { 2 };
                    self.holder[i][j] = h;
                    self.dix[i][j] = self.dst.len(); self.dst.push((self.cb.bins.partition_point(|&b| b <= d).saturating_sub(1), self.cb.is_fb(self.p[i].weapon, d) || self.cb.is_fb(self.p[jj].weapon, d), false));
                    for sd in 0..2 {
                        let (sh, tg) = if sd == 0 { (i, jj) } else { (jj, i) };
                        let (z1, z2, u) = (self.rng.norm(), self.rng.norm(), self.rng.f());
                        let sig = if sd == 1 && self.p[sh].act == Act::Hold { self.tune.ct_sig } else { self.tune.react_sig };
                        let edge = if self.p[tg].act != Act::Hold { 0.0 } else if sd == 1 && matches!(self.bomb, Bomb::Planted { .. }) { POST_PLANT_EDGE } else { self.tune.ct_edge }; // hold_edge: whichever side holds // post-plant T holders on the bomb out-aim retaking CTs
                        let react = 0.25 * (sig * z1).exp() + edge + if h as usize != sd + 1 { self.tune.hold_pen } else { 0.0 } + if self.p[sh].blind_until > t { 0.4 } else { 0.0 };
                        let tp = &self.p[tg];
                        let scale = tp.hp.max(1) as f32 / 100.0 * if tp.armor { 1.25 } else { 1.0 };
                        self.duel[i][j][sd] = react + match &self.real {
                            Some(_) => self.cb.fire(self.p[sh].weapon, d, z2, u) * scale * self.tune.fire_mul, // empirical pro TTK (combat.json); analytic rw.ttk gave T win 0.01
                            Some(rw) if false => { let s = &self.p[sh]; rw.ttk(rw.wpn(self.wname(s.weapon)), d, tp.hp.max(1), tp.armor, s.act == Act::Move && !s.walk, u) * self.tune.fire_mul }
                            None => self.cb.fire(self.p[sh].weapon, d, z2, u) * scale * self.tune.fire_mul };
                    }
                }
                let h = self.holder[i][j] as usize;
                if si { self.mem[T][j] = (pj.0, pj.1, t); if d < aim[i].0 { aim[i] = (d, dy.atan2(dx)); } }
                if sj { self.mem[CT][i] = (pi.0, pi.1, t); if d < aim[jj].0 { aim[jj] = (d, (-dy).atan2(-dx)); } }
                self.duel[i][j][0] -= dt;
                self.duel[i][j][1] -= dt;
                let (ta, tb) = (self.duel[i][j][0], self.duel[i][j][1]);
                if ta <= 0.0 || tb <= 0.0 {
                    let w = if ta <= 0.0 && tb <= 0.0 { if ta < tb { 0 } else if tb < ta { 1 } else { h - 1 } } else if ta <= 0.0 { 0 } else { 1 };
                    let (sh, tg) = if w == 0 { (i, jj) } else { (jj, i) };
                    if self.p[tg].hp > 0 && dmg[tg] == 0 { self.fs[1] += 1; if let Some(e) = self.dst.get_mut(self.dix[i][j]) { e.2 = true; } if w + 1 == h { self.fs[0] += 1; } }
                    dmg[tg] = 1000; by[tg] = sh;
                }
            }
        }
        for i in 0..10 { if aim[i].0 < f32::MAX { self.p[i].face = aim[i].1; } }
        for j in 0..10 {
            if dmg[j] == 0 || !self.p[j].alive { continue; }
            let a = by[j];
            self.p[j].hp -= dmg[j];
            if matches!(self.p[j].act, Act::Plant | Act::Defuse) { self.p[j].act = Act::Idle; self.p[j].prog = 0; }
            if self.p[j].hp <= 0 { self.kill(j, a); }
            else if self.p[j].blind_until <= t { self.p[j].face = (self.p[a].y - self.p[j].y).atan2(self.p[a].x - self.p[j].x); }
        }
    }

    fn kill(&mut self, j: usize, by: usize) {
        let (x, y) = (self.p[j].x, self.p[j].y);
        let p = &mut self.p[j]; p.alive = false; p.hp = 0; p.act = Act::Idle; p.path.clear();
        if self.bomb == Bomb::Carried(j) { self.bomb = Bomb::Dropped(x, y); }
        self.kills[by / 5] += 1; self.kev.push((self.tick as u32, by, j)); let d = ((self.p[by].x - x).powi(2) + (self.p[by].y - y).powi(2)).sqrt(); self.kinfo.push((d, self.p[by].weapon, self.cb.is_fb(self.p[by].weapon, d)));
        self.p[by].money = (self.p[by].money + 300).min(16000);
    }

    /// Round-end label: t_elim (CT win, Ts dead) | explode (T win) | ct_elim (T win, CTs dead) | defuse | timeout (CT wins).
    pub fn end_kind(&self) -> &'static str {
        let planted = matches!(self.bomb, Bomb::Planted { .. });
        if self.winner == Some(T) { if matches!(self.bomb, Bomb::Planted { at, .. } if self.tick >= at) { "explode" } else { "ct_elim" } }
        else if planted { "defuse" } else if self.alive_count(T) == 0 { "t_elim" } else { "timeout" }
    }

    fn check_end(&mut self) {
        if self.done { return; }
        let (t, c) = (self.alive_count(T), self.alive_count(CT));
        let planted = matches!(self.bomb, Bomb::Planted { .. });
        if let Bomb::Planted { at, .. } = self.bomb { if self.tick >= at { return self.finish(T); } }
        if c == 0 { return self.finish(if t == 0 && !planted { CT } else { T }); }
        if t == 0 && !planted { return self.finish(CT); }
        if !planted && self.tick >= ROUND_TICKS { self.finish(CT); }
    }
}

/// Parse one action from numbers; rejects non-finite, clamps coordinates.
pub fn parse_action(name: &str, n: &[f32]) -> Result<Action, String> {
    if n.iter().any(|v| !v.is_finite()) { return Err("non-finite number".into()); }
    let g = |k: usize| n.get(k).copied().unwrap_or(0.0);
    let u = |k: usize| g(k).clamp(0.0, 65535.0) as u16;
    Ok(match name {
        "move" => Action::Move { x: u(0), y: u(1), walk: g(2) != 0.0 },
        "hold" => Action::Hold(g(0)), "smoke" => Action::Smoke(u(0), u(1)), "flash" => Action::Flash(u(0), u(1)),
        "plant" => Action::Plant, "defuse" => Action::Defuse, _ => Action::None })
}
