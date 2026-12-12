//! A full match on the simulator, plus what a spectator needs to read it: plans, tactic phase, per-agent intent, events.
//! Rounds follow the same decision loop as `plans::rollout` (every plan acts on ticks divisible by 8); nothing here changes the simulation.
use sim::{combat::Combat, intent::*, json, map::Map, plans::*, policy::*, pro::*, safeexp::*, sim::*};
use std::fmt::Write;
use std::rc::Rc;

pub const SQUADS: [(&str, [&str; 5]); 2] = [("Kestrel", ["Ash", "Brook", "Cedar", "Dune", "Elm"]), ("Marten", ["Flint", "Gale", "Heath", "Isle", "Jade"])];
pub const SPEEDS: [f32; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];
const SITE: [&str; 2] = ["A", "B"];
const T_OPTS: [(&str, &str); 6] = [("nash", "Nash mix"), ("pro", "Pro-fitted sampler"), ("model", "Intent model"), ("rush_a", "Script: rush A"), ("rush_b", "Script: rush B"), ("default", "Script: default")];
const CT_OPTS: [(&str, &str); 7] = [("nash", "Nash mix"), ("pro", "Pro-fitted sampler"), ("model", "Intent model"), ("ct_hold", "Script: hold"), ("ct_stack_a", "Script: stack A"), ("ct_stack_b", "Script: stack B"), ("ct_deep", "Script: deep hold")];
fn opts(side: usize) -> &'static [(&'static str, &'static str)] { if side == T { &T_OPTS } else { &CT_OPTS } }
pub fn has_opt(side: usize, key: &str) -> bool { opts(side).iter().any(|o| o.0 == key) }
const BRIEF_S: f32 = 4.0;
const OVER_S: f32 = 5.0;
const FINAL_S: f32 = 15.0;

/// How one side is driven this round: a round plan, or the intent model choosing per agent.
#[derive(Clone, Copy)]
enum Ag { St(Strat), M }
#[derive(Clone, Copy, PartialEq)]
pub enum Phase { Brief, Live, Over, Final }
struct Nade { a: usize, from: (f32, f32), to: (f32, f32), t0: u32, land: u32, flash: bool }
#[derive(Default)]
struct Tac { ph: String, txt: String, site: usize, until: Option<u32> }

pub struct Show {
    s: Sim, pm: PlaceMap, model: Real, pid: Vec<Option<usize>>, feat: Feat,
    mix: [Vec<(Strat, f64)>; 2], src: [usize; 2], ag: [Ag; 2], names: [String; 2], u: [f64; 4],
    seed: u64, st: u64, mst: u64, game: u32,
    last: [Action; 10], it: [usize; 10], pl: [usize; 10], read: [Option<(usize, f32, usize)>; 10],
    nades: Vec<Nade>, ev: Vec<String>, nev: u32, contact: [bool; 2], said: [Vec<String>; 2], tac: [Tac; 2], site_planted: u8,
    stat: [[u32; 2]; 10], hist: Vec<String>, acc: f32, hold: f32, pub phase: Phase,
    /// bumped whenever `info` changes
    pub ver: u64,
}

/// Weighted members of one "T mix:" / "CT mix:" line, scripted members included.
fn mix(txt: &str, head: &str) -> Vec<(Strat, f64)> {
    let Some(line) = txt.lines().find(|l| l.starts_with(head)) else { return vec![] };
    let v: Vec<(Strat, f64)> = line[head.len()..].split(" + ").filter_map(|m| {
        let (w, body) = m.split_once('*')?; let w: f64 = w.trim().parse().ok()?;
        let st = match body.trim().strip_prefix("Scr(") {
            Some(r) => { let n = r.trim_end_matches(')'); Strat::Scr(T_PLANS.iter().chain(&CT_PLANS).copied().find(|p| format!("{p:?}") == n)?) }
            None => parse_mix(&format!("X: {m}"), "X: ").into_iter().next()? };
        Some((st, w)) }).collect();
    let z: f64 = v.iter().map(|x| x.1).sum();
    v.into_iter().map(|(s, w)| (s, w / z)).collect()
}
/// Round clock (time left) when `tick` ticks have been played.
fn clk(tick: u32) -> String { let s = ROUND_TICKS.saturating_sub(tick) / 16; format!("{}:{:02}", s / 60, s % 60) }
fn weapon(n: &str) -> &str { match n { "ak47" => "AK-47", "awp" => "AWP", "m4a4" => "M4A4", "m4a1" => "M4A1", "m4a1_s" | "m4a1_silencer" => "M4A1-S", "glock" => "Glock", "usp" | "usp_s" | "usp_silencer" => "USP-S", "hkp2000" => "P2000", _ => n } }
fn intent_name(i: usize) -> &'static str { ["Hold", "Advance A", "Advance B", "Rotate", "Lurk", "Trade", "Entry", "Retreat", "Plant", "Retake", "Save", "Utility", "Roam"][i] }
fn pts(v: &[(f32, f32)]) -> String { format!("[{}]", v.iter().map(|p| format!("[{:.0},{:.0}]", p.0, p.1)).collect::<Vec<_>>().join(",")) }
fn quoted<'a>(v: impl Iterator<Item = &'a str>) -> String { format!("[{}]", v.map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(",")) }

impl Show {
    pub fn new(grid: &str, combat: &str, policy: &str, seed: u64, full: bool) -> Result<Show, String> {
        let stubs = concat!(env!("CARGO_MANIFEST_DIR"), "/stubs");
        let map = Rc::new(Map::load(grid)?);
        let txt = std::fs::read_to_string(policy).map_err(|e| format!("{policy}: {e}"))?;
        let mix = [mix(&txt, "T mix:"), mix(&txt, "CT mix:")];
        if mix.iter().any(|m| m.is_empty()) { return Err(format!("{policy}: no usable T mix / CT mix line")); }
        let pm = PlaceMap::load(&format!("{stubs}/grid_places.txt"), &map);
        let model = Real::load(&format!("{stubs}/intent_model.txt"))?;
        let pid = model.places.iter().map(|n| Some(pm.id(n)).filter(|&k| k > 0)).collect();
        let feat = Feat::new(&pm, &model.places);
        let mut s = Sim::new(map, Rc::new(Combat::load(combat)?), seed); s.full_buy = full;
        let mut w = Show { s, pm, model, pid, feat, mix, src: [0; 2], ag: [Ag::M; 2], names: Default::default(), u: [0.0; 4],
            seed, st: 0, mst: 0, game: 0, last: [Action::None; 10], it: [0; 10], pl: [0; 10], read: [None; 10],
            nades: vec![], ev: vec![], nev: 0, contact: [false; 2], said: Default::default(), tac: Default::default(), site_planted: 0,
            stat: [[0; 2]; 10], hist: vec![], acc: 0.0, hold: 0.0, phase: Phase::Brief, ver: 0 };
        w.new_match(seed);
        Ok(w)
    }

    // ---- match flow ----
    pub fn new_match(&mut self, seed: u64) {
        self.seed = seed; self.st = seed ^ 0x5bec_7a7e; self.mst = seed ^ 0xA5A5; self.game += 1;
        self.stat = [[0; 2]; 10]; self.hist.clear();
        self.s.rng = Rng::new(seed); self.s.match_over = true;
        self.start();
    }
    pub fn next_seed(&self) -> u64 { (self.seed + 1) & 0xffff_ffff }
    fn start(&mut self) {
        self.s.next_round();
        for u in self.u.iter_mut() { *u = rnd(&mut self.st); } // always four draws, so a changed plan source does not shift later rounds
        self.feat = Feat::new(&self.pm, &self.model.places);
        self.last = [Action::None; 10]; self.read = [None; 10]; self.nades.clear(); self.ev.clear(); self.contact = [false; 2]; self.site_planted = 0;
        self.acc = 0.0; self.hold = BRIEF_S; self.phase = Phase::Brief;
        self.choose(T); self.choose(CT);
    }
    fn choose(&mut self, side: usize) {
        let (a, b) = (self.u[side * 2], self.u[side * 2 + 1]); let key = opts(side)[self.src[side]].0;
        self.ag[side] = match key {
            "nash" => { let m = &self.mix[side]; Ag::St(m[draw(&m.iter().map(|x| x.1).collect::<Vec<_>>(), a)].0) }
            "pro" => Ag::St(if side == T { pro_t(a, b) } else { pro_ct(a, b) }),
            "model" => Ag::M,
            k => Ag::St(Strat::Scr(Plan::parse(k).expect("plan key"))) };
        self.names[side] = self.plan_name(side); self.said[side].clear(); self.tac[side] = self.tactic(side);
        self.ver += 1;
    }
    /// Plan source for a side: from the next round, or at once while the current round is still in its briefing.
    pub fn set_src(&mut self, side: usize, key: &str) -> bool {
        let Some(k) = opts(side).iter().position(|o| o.0 == key) else { return false };
        self.src[side] = k; self.ver += 1;
        if self.phase == Phase::Brief { self.choose(side); }
        true
    }
    fn turn(&mut self) { match self.phase { Phase::Over => self.start(), Phase::Final => self.new_match(self.next_seed()), _ => self.phase = Phase::Live } }
    pub fn advance(&mut self, dt: f32, speed: f32) {
        if self.phase != Phase::Live { self.hold -= dt * speed.clamp(1.0, 4.0); if self.hold <= 0.0 { self.turn(); } return; }
        self.acc += dt * speed * 16.0;
        while self.acc >= 1.0 && self.phase == Phase::Live { self.acc -= 1.0; self.tick(); }
    }
    /// One decision interval (0.5 s), or the end of the current break.
    pub fn step(&mut self) { if self.phase != Phase::Live { return self.turn(); } for _ in 0..8 { if self.phase == Phase::Live { self.tick(); } } }
    pub fn skip(&mut self) { if self.phase != Phase::Live { return self.turn(); } while self.phase == Phase::Live { self.tick(); } }

    // ---- simulation ----
    fn decide(&mut self, act: &mut [Action; 10]) {
        self.feat.update(&self.s, &self.pm);
        for i in 0..10 {
            if !self.s.p[i].alive { continue; }
            let m = matches!(self.ag[i / 5], Ag::M);
            let trig = if self.s.tick % 32 == 0 { Some(0) } else { self.feat.pend[i] };
            if let Some(g) = trig {
                self.feat.pend[i] = None;
                let x = self.feat.obs(&self.s, &self.pm, i, g);
                let (pi, pt) = self.model.probs(&x, &self.model.theta_eff(5 * (self.seed % 128) as usize + i % 5, i < 5));
                let top = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap_or(0);
                let (k, q) = (top(&pi), top(&pt));
                self.read[i] = Some((k, pi[k], self.pid[q].unwrap_or(0)));
                self.it[i] = k;
                if m {
                    self.it[i] = sample(&pi, rnd(&mut self.mst) as f32);
                    self.pl[i] = match self.pid[sample(&pt, rnd(&mut self.mst) as f32)] { Some(p) => p, None => default_place(&self.s, &self.pm, i, self.it[i]) };
                }
                if g == 0 { self.feat.note(&self.s, i, self.it[i]); }
            }
            act[i] = match &self.ag[i / 5] { Ag::St(p) => p.act(&self.s, i), Ag::M => exec(&self.s, &self.pm, i, self.it[i], self.pl[i]) };
            if !matches!(act[i], Action::None | Action::Smoke(..) | Action::Flash(..)) { self.last[i] = act[i]; }
        }
        for side in 0..2 {
            let t = self.tactic(side);
            if !self.said[side].contains(&t.ph) { self.said[side].push(t.ph.clone()); self.event(format!("\"k\":\"phase\",\"side\":{side},\"txt\":\"{}\"", t.ph)); }
            self.tac[side] = t;
        }
    }
    fn event(&mut self, body: String) { self.nev += 1; self.ev.push(format!("{{\"id\":{},\"t\":{},{body}}}", self.nev, self.s.tick)); }
    /// Player slot -> fixed identity (squad * 5 + slot); sides swap at half-time.
    fn id(&self, i: usize) -> usize { (if i < 5 { self.s.squad_t } else { 1 - self.s.squad_t }) * 5 + i % 5 }
    fn tick(&mut self) {
        let mut act = [Action::None; 10];
        if self.s.tick % 8 == 0 { self.decide(&mut act); }
        let (t0, bomb0, k0) = (self.s.tick, self.s.bomb, self.s.kev.len());
        let util: [(u8, u8); 10] = std::array::from_fn(|i| (self.s.p[i].smokes, self.s.p[i].flashes));
        self.s.step(&act, 1);
        for i in 0..10 {
            let p = &self.s.p[i]; if (p.smokes, p.flashes) == util[i] { continue; }
            if let Action::Smoke(x, y) | Action::Flash(x, y) = act[i] {
                let flash = matches!(act[i], Action::Flash(..));
                self.nades.push(Nade { a: i, from: (p.x, p.y), to: self.s.map.center(y as usize * self.s.map.w + x as usize), t0, land: t0 + if flash { 12 } else { 16 }, flash });
            }
        }
        let now = self.s.tick;
        let (landed, fly): (Vec<Nade>, Vec<Nade>) = std::mem::take(&mut self.nades).into_iter().partition(|n| n.land <= now); self.nades = fly;
        for n in landed {
            let (x, y) = n.to;
            if !n.flash { self.event(format!("\"k\":\"smoke\",\"a\":{},\"x\":{x:.0},\"y\":{y:.0}", n.a)); continue; }
            let hit: Vec<String> = (0..10).filter(|&j| self.s.p[j].blind_until == now + 32).map(|j| j.to_string()).collect();
            self.event(format!("\"k\":\"flash\",\"a\":{},\"x\":{x:.0},\"y\":{y:.0},\"hit\":[{}]", n.a, hit.join(",")));
        }
        for side in 0..2 {
            if self.contact[side] { continue; }
            if let Some(&(x, y, _)) = self.s.mem[side].iter().find(|m| m.2 > 0) { self.contact[side] = true; self.event(format!("\"k\":\"contact\",\"side\":{side},\"x\":{x:.0},\"y\":{y:.0}")); }
        }
        for k in k0..self.s.kev.len() {
            let ((_, a, b), (d, w, _)) = (self.s.kev[k], self.s.kinfo[k]);
            let (ka, kb) = (self.id(a), self.id(b)); self.stat[ka][0] += 1; self.stat[kb][1] += 1;
            let (p, v) = (&self.s.p[a], &self.s.p[b]);
            let e = format!("\"k\":\"kill\",\"a\":{a},\"b\":{b},\"w\":\"{}\",\"d\":{d:.0},\"ax\":{:.0},\"ay\":{:.0},\"bx\":{:.0},\"by\":{:.0}", weapon(&self.s.cb.names[w]), p.x, p.y, v.x, v.y);
            self.event(e);
        }
        match (bomb0, self.s.bomb) {
            (Bomb::Carried(a), Bomb::Planted { x, y, site, .. }) => { self.site_planted = site; self.event(format!("\"k\":\"plant\",\"a\":{a},\"x\":{x:.0},\"y\":{y:.0},\"site\":{site}")); }
            (Bomb::Carried(a), Bomb::Dropped(x, y)) => self.event(format!("\"k\":\"drop\",\"a\":{a},\"x\":{x:.0},\"y\":{y:.0}")),
            (Bomb::Dropped(..), Bomb::Carried(a)) => self.event(format!("\"k\":\"pickup\",\"a\":{a}")),
            _ => {}
        }
        if self.s.done { self.end(); }
    }
    fn end(&mut self) {
        let (win, why) = (self.s.winner.unwrap_or(CT), self.s.end_kind());
        match (why, self.s.bomb) {
            ("defuse", _) => if let Some(a) = (5..10).find(|&i| self.s.p[i].alive && self.s.p[i].act == Act::Defuse) { self.event(format!("\"k\":\"defuse\",\"a\":{a}")); },
            ("explode", Bomb::Planted { x, y, .. }) => self.event(format!("\"k\":\"explode\",\"x\":{x:.0},\"y\":{y:.0}")),
            _ => {}
        }
        self.event(format!("\"k\":\"end\",\"win\":{win},\"why\":\"{why}\""));
        let squad = if win == T { self.s.squad_t } else { 1 - self.s.squad_t };
        self.hist.push(format!("{{\"r\":{},\"win\":{win},\"squad\":{squad},\"why\":\"{why}\",\"t\":\"{}\",\"ct\":\"{}\",\"site\":{},\"kills\":[{},{}],\"len\":{}}}", self.s.round, self.names[T], self.names[CT], self.site_planted, self.s.kills[T], self.s.kills[CT], self.s.tick / 16));
        (self.phase, self.hold) = if self.s.match_over { (Phase::Final, FINAL_S) } else { (Phase::Over, OVER_S) };
        self.ver += 1;
    }

    // ---- reading the plans ----
    /// The T plan's numbers; scripted plans expressed in the same terms (policy::act). None when the intent model drives T.
    fn tp(&self) -> Option<TP> { match self.ag[T] {
        Ag::St(Strat::T(p)) => Some(p),
        Ag::St(Strat::Scr(p)) => Some(TP { site: match p { Plan::RushA => 0, Plan::RushB => 1, _ => 2 }, n_main: 5, start: if p == Plan::Default { self.s.tune.commit } else { 0 }, wait: 3, fake: 0, spread: 0.0 }),
        _ => None } }
    fn main_site(&self, tp: &TP) -> usize { if tp.site == 2 { self.s.t_site as usize } else { tp.site as usize } }
    /// Site CT slot `i` guards before any rotation.
    fn anchor(&self, i: usize) -> usize { let k = i % 5; match self.ag[CT] {
        Ag::St(Strat::C(c)) => (k >= c.a_cnt) as usize,
        Ag::St(Strat::Scr(Plan::CtStackA)) => (k > 2) as usize, Ag::St(Strat::Scr(Plan::CtStackB)) => (k < 3) as usize,
        _ => k % 2 } }
    /// Tick until which two CTs push forward (0 = no push).
    fn push_until(&self) -> u32 { match self.ag[CT] { Ag::St(Strat::C(c)) if c.push => c.push_tick, Ag::St(Strat::Scr(_)) if self.s.ct_agg => 480, _ => 0 } }
    fn plan_name(&self, side: usize) -> String {
        if matches!(self.ag[side], Ag::M) { return "Per-agent intents".into(); }
        if side == T {
            let tp = self.tp().expect("T plan"); let m = self.main_site(&tp);
            return if tp.start == 0 { format!("{} rush", SITE[m]) } else if tp.n_main < 5 && tp.fake > 0 { format!("{} split, fake {}", SITE[m], SITE[1 - m]) } else { format!("{} execute", SITE[m]) };
        }
        let a = (5..10).filter(|&i| self.anchor(i) == 0).count();
        format!("{a} A / {} B{}", 5 - a, if matches!(self.ag[CT], Ag::St(Strat::Scr(Plan::CtDeep))) { " deep" } else if self.push_until() > 0 { ", push" } else { ", hold" })
    }
    fn facts(&self, side: usize) -> String {
        let mut f: Vec<(&str, String)> = vec![];
        match (side, self.ag[side]) {
            (_, Ag::M) => { f.push(("Driver", "trained intent model".into())); f.push(("Decides", "every 2 s and after contact".into())); }
            (T, _) => { let p = self.tp().expect("T plan"); let m = self.main_site(&p);
                f.push(("Site", if p.site == 2 { format!("{} (drawn at random)", SITE[m]) } else { SITE[m].into() }));
                f.push(("Go", if p.start == 0 { "at once".into() } else { clk(p.start) })); f.push(("Waits for", format!("{} in position", p.wait)));
                if p.n_main < 5 && p.fake > 0 { f.push(("Group", format!("{} to {}, {} to {}", p.n_main, SITE[m], 5 - p.n_main, SITE[1 - m]))); f.push(("Fake for", format!("{} s", p.fake / 16))); } }
            (_, Ag::St(st)) => { let a = (5..10).filter(|&i| self.anchor(i) == 0).count(); let u = self.push_until();
                f.push(("Setup", format!("{a} on A, {} on B", 5 - a))); f.push(("Push", if u > 0 { format!("2 forward until {}", clk(u)) } else { "none".into() }));
                if let Strat::C(c) = st { f.push(("Rotates", format!("{} seen on a site, +{} s", c.rot_cnt, c.rot_delay / 16))); f.push(("Retake", format!("after {} s", c.retake / 16))); } }
        }
        format!("[{}]", f.iter().map(|(k, v)| format!("[\"{k}\",\"{v}\"]")).collect::<Vec<_>>().join(","))
    }
    /// Cell agent `i` is heading for, or standing on.
    fn dest(&self, i: usize) -> Option<usize> { match self.last[i] { Action::Move { x, y, .. } => Some(y as usize * self.s.map.w + x as usize), _ => self.s.cell_xy(i) } }
    fn dest_site(&self, i: usize) -> usize { self.dest(i).map_or(0, |c| self.s.map.site[c] as usize) }
    /// What the team is doing now, from the same conditions act_t / act_c / policy::act branch on.
    fn tactic(&self, side: usize) -> Tac {
        let s = &self.s; let (nt, nc) = (s.alive_count(T), s.alive_count(CT));
        let tac = |ph: &str, txt: String, site: usize, until: Option<u32>| Tac { ph: ph.into(), txt, site, until };
        if matches!(self.ag[side], Ag::M) {
            let mut n = [0usize; NI]; for i in side * 5..side * 5 + 5 { if s.p[i].alive && s.tick > 0 { n[self.it[i]] += 1; } }
            let mut o: Vec<usize> = (0..NI).filter(|&k| n[k] > 0).collect(); o.sort_by_key(|&k| std::cmp::Reverse(n[k]));
            return tac("Free play", if o.is_empty() { "Each agent samples its own intent".into() } else { o.iter().map(|&k| format!("{} {}", n[k], intent_name(k))).collect::<Vec<_>>().join(", ") }, 0, None);
        }
        if let Bomb::Planted { site, at, .. } = s.bomb {
            let z = site.clamp(1, 2) as usize; let n = SITE[z - 1];
            if side == T { return tac("Post-plant", format!("{nt} left covering the bomb on {n}"), z, Some(at)); }
            let retake = match self.ag[CT] { Ag::St(Strat::C(c)) => c.retake, _ => 0 }; let from = at - FUSE_TICKS + retake;
            let defusing = (5..10).any(|i| s.p[i].alive && s.p[i].act == Act::Defuse);
            return if defusing { tac("Defuse", format!("On the bomb at {n}"), z, Some(at)) }
                else if nc < nt || s.tick + 160 > at { tac("Save", format!("Retake called off, {nc} against {nt}"), 0, None) }
                else if s.tick < from { tac("Regroup", format!("Gathering before the {n} retake"), z, Some(from)) }
                else { tac("Retake", format!("{nc} moving on {n}"), z, Some(at)) };
        }
        if side == T {
            let p = self.tp().expect("T plan"); let m = self.main_site(&p); let (a, b) = (SITE[m], SITE[1 - m]);
            if let Bomb::Dropped(..) = s.bomb { return tac("Recover bomb", "Nearest agent goes back for it".into(), 0, None); }
            if s.tick < p.start { return tac("Stage", format!("Walking to the split points, then {a} at {}", clk(p.start)), 0, Some(p.start)); }
            if s.tick < p.start + 320 {
                let near = (0..5).filter(|&j| s.p[j].alive && { let q = s.map.center(s.map.waypoint[j % 2]); (q.0 - s.p[j].x).abs() < 120.0 && (q.1 - s.p[j].y).abs() < 120.0 }).count(); let need = p.wait.min(nt);
                if near < need { return tac("Group up", format!("{near} of {need} in position"), 0, Some(p.start + 320)); }
            }
            if p.n_main < 5 && s.tick - p.start < p.fake { return tac(&format!("Fake {b}"), format!("{} and the bomb to {a}, the rest show {b}", p.n_main), m + 1, Some(p.start + p.fake)); }
            return tac(&format!("Execute {a}"), format!("Everyone onto {a}, bomb to the site"), m + 1, None);
        }
        let mut on = [0usize; 3]; let mut moved = [0usize; 3];
        for i in 5..10 { if !s.p[i].alive { continue; } let z = if s.tick == 0 { self.anchor(i) + 1 } else { self.dest_site(i) }; on[z] += 1; if z > 0 && z - 1 != self.anchor(i) { moved[z] += 1; } }
        let txt = format!("{} on A, {} on B{}", on[1], on[2], if on[0] > 0 { format!(", {} forward", on[0]) } else { String::new() });
        if moved[1] + moved[2] > 0 { let z = if moved[1] >= moved[2] { 1 } else { 2 }; return tac(&format!("Rotate to {}", SITE[z - 1]), txt, z, None); }
        let u = self.push_until();
        if s.tick < u && (5..7).any(|i| s.p[i].alive) { tac("Push", txt, 0, Some(u)) } else { tac("Hold sites", txt, 0, None) }
    }
    /// Short intent label for one agent, from its live state and its last order.
    fn label(&self, i: usize) -> String {
        let (s, p) = (&self.s, &self.s.p[i]);
        if !p.alive { return "Down".into(); }
        match p.act { Act::Plant => return "Planting".into(), Act::Defuse => return "Defusing".into(), _ => {} }
        if let Some(n) = self.nades.iter().find(|n| n.a == i) { return if n.flash { "Throwing flash" } else { "Throwing smoke" }.into(); }
        if self.last[i] == Action::None { return "Ready".into(); }
        if matches!(self.ag[i / 5], Ag::M) { return intent_name(self.it[i]).into(); }
        let (z, dest) = (self.dest_site(i), self.dest(i)); let mv = matches!(self.last[i], Action::Move { .. }); let n = if z > 0 { SITE[z - 1] } else { "" };
        if i < 5 {
            match s.bomb {
                Bomb::Planted { .. } => return if mv { "Take post-plant" } else { "Cover bomb" }.into(),
                Bomb::Dropped(x, y) if mv && dest == s.map.idx_of(x, y) => return "Recover bomb".into(),
                Bomb::Carried(c) if c == i && mv && z > 0 => return format!("Carry bomb to {n}"), _ => {}
            }
            if z == 0 { return match self.last[i] { Action::Move { walk: true, .. } => "Move to split", Action::Move { .. } => "Press forward", _ => "Wait for go" }.into(); }
            let fake = self.tp().map_or(false, |t| self.main_site(&t) != z - 1);
            return if fake { format!("Fake {n}") } else if mv { format!("Execute {n}") } else { format!("Hold {n}") };
        }
        if let Bomb::Planted { x, y, at, .. } = s.bomb {
            return if mv && dest == s.map.idx_of(x, y) { "Retake" } else if s.alive_count(CT) < s.alive_count(T) || s.tick + 160 > at { "Save" } else { "Regroup" }.into();
        }
        if z == 0 { return if mv { "Push forward" } else { "Hold forward" }.into(); }
        if z - 1 != self.anchor(i) { if mv { format!("Rotate to {n}") } else { format!("Hold {n}, rotated") } } else if mv { format!("Anchor {n}") } else { format!("Hold {n}") }
    }

    // ---- JSON for the page ----
    pub fn map_json(&self, grid: &str, policy: &str) -> Result<String, String> {
        let m = &self.s.map; let j = json::parse(&std::fs::read_to_string(grid).map_err(|e| format!("{grid}: {e}"))?)?; let z = j.get("z").arr();
        let mut o = String::with_capacity(200_000);
        let _ = write!(o, "{{\"w\":{},\"h\":{},\"cell\":{},\"ox\":{},\"oy\":{},\"z\":[", m.w, m.h, m.cell, m.ox, m.oy);
        for i in 0..m.w * m.h {
            if i > 0 { o.push(','); }
            let h = z.get(i / m.w).and_then(|r| r.arr().get(i % m.w)).map_or(f64::NAN, |v| v.f());
            if m.walk[i] && h.is_finite() { let _ = write!(o, "{h:.0}"); } else { o.push_str("null"); }
        }
        let nums = |v: &mut dyn Iterator<Item = u8>| v.map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        let _ = write!(o, "],\"site\":[{}],\"place\":[{}],\"places\":{}", nums(&mut m.site.iter().copied()), nums(&mut self.pm.of.iter().copied()), quoted(self.pm.names.iter().map(|s| s.as_str())));
        let cen: Vec<String> = (1..=self.pm.names.len()).map(|k| if self.pm.of.iter().any(|&p| p as usize == k) { let c = m.center(self.pm.cen[k]); format!("[{:.0},{:.0}]", c.0, c.1) } else { "null".into() }).collect();
        let c2 = |v: [usize; 2]| pts(&[m.center(v[0]), m.center(v[1])]);
        let opt = |side: usize| format!("[{}]", opts(side).iter().map(|(k, l)| format!("[\"{k}\",\"{l}\"]")).collect::<Vec<_>>().join(","));
        let squads: Vec<String> = SQUADS.iter().map(|(n, p)| format!("{{\"name\":\"{n}\",\"players\":{}}}", quoted(p.iter().copied()))).collect();
        let _ = write!(o, ",\"cen\":[{}],\"spawn_t\":{},\"spawn_ct\":{},\"site_goal\":{},\"waypoint\":{},\"smoke_r\":{SMOKE_R},\"flash_r\":{FLASH_R},\"round_s\":{},\"fuse_s\":{},\"tps\":16,\"speeds\":{SPEEDS:?},\"opts\":{{\"t\":{},\"ct\":{}}},\"squads\":[{}],\"policy\":\"{policy}\",\"econ\":\"{}\"}}",
            cen.join(","), pts(&m.spawn_t), pts(&m.spawn_ct), c2(m.site_goal), c2(m.waypoint), ROUND_TICKS / 16, FUSE_TICKS / 16, opt(T), opt(CT), squads.join(","), if self.s.full_buy { "full" } else { "match" });
        Ok(o)
    }
    pub fn info(&self) -> String {
        let s = &self.s; let over = self.phase == Phase::Final;
        let win = if !over || s.score[0] == s.score[1] { "null" } else if s.score[0] > s.score[1] { "0" } else { "1" };
        let cur = |side: usize| format!("{{\"src\":\"{}\",\"name\":\"{}\",\"facts\":{}}}", self.src_label(side), self.names[side], self.facts(side));
        format!("{{\"g\":{},\"seed\":{},\"round\":{},\"squad_t\":{},\"score\":[{},{}],\"over\":{over},\"winner\":{win},\"sel\":{{\"t\":\"{}\",\"ct\":\"{}\"}},\"cur\":{{\"t\":{},\"ct\":{}}},\"hist\":[{}]}}",
            self.game, self.seed, s.round, s.squad_t, s.score[0], s.score[1], T_OPTS[self.src[T]].0, CT_OPTS[self.src[CT]].0, cur(T), cur(CT), self.hist.join(","))
    }
    pub fn frame(&self, paused: bool, speed: f32) -> String {
        let s = &self.s; let m = &s.map; let now = s.tick; let mut o = String::with_capacity(8192);
        let ph = match self.phase { Phase::Brief => "brief", Phase::Live => "live", Phase::Over => "over", Phase::Final => "final" };
        let (bs, by, bx, byy, bz, fuse) = match s.bomb {
            Bomb::Carried(i) => ("carried", i.to_string(), s.p[i].x, s.p[i].y, 0, "null".into()),
            Bomb::Dropped(x, y) => ("dropped", "null".into(), x, y, 0, "null".into()),
            Bomb::Planted { x, y, site, at } => ("planted", "null".into(), x, y, site, format!("{:.1}", at.saturating_sub(now) as f32 / 16.0)) };
        let _ = write!(o, "{{\"g\":{},\"r\":{},\"ph\":\"{ph}\",\"hold\":{:.1},\"paused\":{paused},\"speed\":{speed},\"tick\":{now},\"clock\":{:.1},\"fuse\":{fuse},\"bomb\":{{\"s\":\"{bs}\",\"by\":{by},\"x\":{bx:.0},\"y\":{byy:.0},\"site\":{bz}}},\"p\":[",
            self.game, s.round, if self.phase == Phase::Live { 0.0 } else { self.hold.max(0.0) }, ROUND_TICKS.saturating_sub(now) as f32 / 16.0);
        for i in 0..10 {
            let p = &s.p[i]; let id = self.id(i); if i > 0 { o.push(','); }
            let (act, need) = match p.act { Act::Idle => ("idle", 0.0), Act::Move => ("move", 0.0), Act::Hold => ("hold", 0.0), Act::Plant => ("plant", s.tune.plant_ticks as f32), Act::Defuse => ("defuse", s.tune.defuse_mul * if p.kit { 80.0 } else { 160.0 }) };
            let moving = p.alive && p.act == Act::Move && (p.goal as usize) < m.walk.len();
            // next step first; every third cell is enough to draw the route
            let mut path: Vec<(f32, f32)> = if moving { p.path.iter().rev().step_by(3).map(|&c| m.center(c as usize)).collect() } else { vec![] };
            let goal = if moving { let g = m.center(p.goal as usize); if path.last() != Some(&g) { path.push(g); } format!("[{:.0},{:.0}]", g.0, g.1) } else { "null".into() };
            let _ = write!(o, "{{\"n\":\"{}\",\"x\":{:.1},\"y\":{:.1},\"f\":{:.3},\"al\":{},\"ar\":{},\"kit\":{},\"w\":\"{}\",\"m\":{},\"sm\":{},\"fl\":{},\"act\":\"{act}\",\"pr\":{:.2},\"walk\":{},\"bl\":{:.1},\"lab\":\"{}\",\"to\":\"{}\",\"goal\":{goal},\"path\":{},\"k\":{},\"d\":{},\"read\":",
                SQUADS[id / 5].1[id % 5], p.x, p.y, p.face, p.alive, p.armor, p.kit, weapon(&s.cb.names[p.weapon]), p.money, p.smokes, p.flashes, if need > 0.0 { (p.prog as f32 / need).min(1.0) } else { 0.0 }, p.walk && p.act == Act::Move,
                p.blind_until.saturating_sub(now) as f32 / 16.0, self.label(i), self.dest(i).map_or("-", |c| self.pm.name(self.pm.place_of(c))), pts(&path), self.stat[id][0], self.stat[id][1]);
            match self.read[i] { Some((k, q, to)) if p.alive => { let _ = write!(o, "{{\"it\":\"{}\",\"p\":{q:.2},\"to\":\"{}\"}}}}", intent_name(k), self.pm.name(to)); } _ => o.push_str("null}") }
        }
        let smokes: Vec<String> = s.smokes.iter().filter(|x| x.end > now).map(|x| format!("[{:.0},{:.0},{:.1}]", x.x, x.y, (x.end - now) as f32 / 16.0)).collect();
        let nades: Vec<String> = self.nades.iter().map(|n| format!("[{:.0},{:.0},{:.0},{:.0},{:.2},\"{}\"]", n.from.0, n.from.1, n.to.0, n.to.1, (now - n.t0) as f32 / (n.land - n.t0) as f32, if n.flash { "flash" } else { "smoke" })).collect();
        let mem: Vec<String> = s.mem.iter().map(|v| format!("[{}]", v.iter().map(|&(x, y, t)| if t == 0 { "null".into() } else { format!("[{x:.0},{y:.0},{:.1}]", now.saturating_sub(t) as f32 / 16.0) }).collect::<Vec<String>>().join(","))).collect();
        let tac: Vec<String> = self.tac.iter().map(|t| format!("{{\"ph\":\"{}\",\"txt\":\"{}\",\"site\":{},\"left\":{}}}", t.ph, t.txt, t.site, t.until.map_or("null".into(), |u| format!("{:.1}", u.saturating_sub(now) as f32 / 16.0)))).collect();
        let _ = write!(o, "],\"smokes\":[{}],\"nades\":[{}],\"mem\":[{}],\"tac\":[{}],\"ev\":[{}]}}", smokes.join(","), nades.join(","), mem.join(","), tac.join(","), self.ev.join(","));
        o
    }
    fn src_label(&self, side: usize) -> &'static str { opts(side)[self.src[side]].1 }
}
