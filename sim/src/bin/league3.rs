//! PSRO-style self-improving league (pipeline stage 5) over scenario variations (stubs/variations.txt).
//! usage: league3 [--gens 3 --rounds 8 --pairs 8 --iters 2 --threads 4 --resume --imit --vars PATH --out DIR]
//! per gen: payoff matrix per variation -> meta-Nash -> ES main vs PFSP mixture -> ES exploiter vs champion -> held-out benchmark (Wilson) -> promotion gate -> checkpoint.
use sim::{intent::*, plans::*, safeexp::*, sim::*};
use std::{fmt::Write as _, io::Write as _, sync::{Arc, OnceLock}};

const WORLD: &str = "grid"; // coordinator: tag rows with world; a nav-mesh world is coming

// shortcut: copied from league2.rs (bin, not importable); keep in sync by hand.
fn real() -> &'static Real { static R: OnceLock<Real> = OnceLock::new(); R.get_or_init(|| Real::load(&format!("{}/stubs/intent_model.txt", env!("CARGO_MANIFEST_DIR"))).expect("intent_model")) }
#[derive(Clone)]
pub enum Ag { Th(Vec<f32>), St(Strat), M(Vec<f32>), E(Arc<Real>) }
const REDO: u32 = 32;
type Mix = (Vec<(Strat, f64)>, Vec<(Strat, f64)>);
fn mix(txt: &str, head: &str) -> Vec<(Strat, f64)> {
    let line = txt.lines().find(|l| l.starts_with(head)).expect("mix line");
    let v: Vec<(Strat, f64)> = line[head.len()..].split(" + ").filter_map(|t| {
        let w: f64 = t.split('*').next()?.trim().parse().ok()?;
        parse_mix(&format!("X: {t}"), "X: ").into_iter().next().map(|s| (s, w))
    }).collect();
    let z: f64 = v.iter().map(|x| x.1).sum();
    v.into_iter().map(|(s, w)| (s, w / z)).collect()
}
fn nash_mix() -> Mix {
    let txt = ["oracle_policy.txt".to_string(), format!("{}/../weights/oracle_policy.txt", env!("CARGO_MANIFEST_DIR"))].iter().find_map(|p| std::fs::read_to_string(p).ok()).expect("oracle_policy.txt");
    (mix(&txt, "T mix:"), mix(&txt, "CT mix:"))
}
fn pick(m: &[(Strat, f64)], u: f64) -> Ag { Ag::St(m[draw(&m.iter().map(|x| x.1).collect::<Vec<_>>(), u)].0.clone()) }
fn gauss(st: &mut u64) -> f32 { let (u, v) = (rnd(st).max(1e-9), rnd(st)); ((-2.0 * u.ln()).sqrt() * (6.2831853 * v).cos()) as f32 }
fn test_paths() -> Paths { let d = format!("{}/stubs", env!("CARGO_MANIFEST_DIR")); Paths { grid: format!("{d}/dust2_grid_full.json"), combat: format!("{d}/combat.json") } }
fn load_pm(paths: &Paths) -> PlaceMap { PlaceMap::load(&format!("{}/stubs/grid_places.txt", env!("CARGO_MANIFEST_DIR")), &new_sim(paths).map) }
fn wilson(k: u32, n: u32) -> (f64, f64, f64) {
    if n == 0 { return (0.5, 0.0, 1.0); }
    let (nf, p, z) = (n as f64, k as f64 / n as f64, 1.96f64);
    let d = 1.0 + z * z / nf; let c = (p + z * z / (2.0 * nf)) / d; let h = z * (p * (1.0 - p) / nf + z * z / (4.0 * nf * nf)).sqrt() / d;
    (p, (c - h).max(0.0), (c + h).min(1.0))
}

// ---- variations ----
#[derive(Clone, Copy, Debug, PartialEq)] pub enum Start { Full, Site { site: usize, nt: usize, nct: usize }, Adv { nt: usize, nct: usize } }
#[derive(Clone, Copy, Debug, PartialEq)] pub enum Econ { Full, Pistol, EcoT, EcoCt }
#[derive(Clone, Copy, Debug, PartialEq)] pub enum Side { T, CT, Both }
#[derive(Clone, Debug)] pub struct Var { pub name: String, pub start: Start, pub econ: Econ, pub side: Side, pub pool: String }

pub fn parse_var(line: &str) -> Result<Var, String> {
    let mut it = line.split('|'); let name = it.next().unwrap_or("").trim().to_string();
    if name.is_empty() { return Err("empty name".into()); }
    let (mut start, mut econ, mut side, mut pool) = (Start::Full, Econ::Full, Side::Both, "all".to_string());
    for kv in it {
        let (k, v) = kv.split_once('=').ok_or(format!("{name}: bad field {kv}"))?;
        let p: Vec<&str> = v.split(':').collect();
        let num = |i: usize| -> Result<usize, String> { p.get(i).and_then(|x| x.parse::<usize>().ok()).filter(|n| (1..=5).contains(n)).ok_or(format!("{name}: bad count in {v}")) };
        let site = || -> Result<usize, String> { match p.get(1).copied() { Some("A") => Ok(0), Some("B") => Ok(1), _ => Err(format!("{name}: bad site {v}")) } };
        match k.trim() {
            "start" => start = match p[0] {
                "full" => Start::Full,
                "retake" => Start::Site { site: site()?, nct: num(2)?, nt: num(3)? },
                "postplant" => Start::Site { site: site()?, nt: num(2)?, nct: num(3)? },
                "adv" => Start::Adv { nt: num(1)?, nct: num(2)? },
                o => return Err(format!("{name}: unknown start {o}")) },
            "econ" => econ = match v { "full" => Econ::Full, "pistol" => Econ::Pistol, "eco_t" => Econ::EcoT, "eco_ct" => Econ::EcoCt, o => return Err(format!("{name}: unknown econ {o}")) },
            "side" => side = match v { "t" => Side::T, "ct" => Side::CT, "both" => Side::Both, o => return Err(format!("{name}: unknown side {o}")) },
            "pool" => { if !["all", "nash", "scripted", "imit", "main"].contains(&v) { return Err(format!("{name}: unknown pool {v}")); } pool = v.to_string() }
            o => return Err(format!("{name}: unknown key {o}")),
        }
    }
    Ok(Var { name, start, econ, side, pool })
}
pub fn parse_vars(txt: &str) -> Result<Vec<Var>, String> { txt.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(parse_var).collect() }

fn setup(s: &mut Sim, v: &Var) {
    fn buy_full(s: &mut Sim, side: usize) { for i in side * 5..side * 5 + 5 { s.p[i].money = 16000; s.buy(i, Item::Rifle); s.buy(i, Item::Armor); if side == 1 { s.buy(i, Item::Kit); } } }
    match v.econ { Econ::Full => { buy_full(s, 0); buy_full(s, 1) } Econ::Pistol => {} Econ::EcoT => buy_full(s, 1), Econ::EcoCt => buy_full(s, 0) }
    let (nt, nct) = match v.start { Start::Full => (5, 5), Start::Site { nt, nct, .. } | Start::Adv { nt, nct } => (nt, nct) };
    for k in nt..5 { s.p[k].alive = false; s.p[k].hp = 0; }
    for k in nct..5 { s.p[5 + k].alive = false; s.p[5 + k].hp = 0; }
    if let Bomb::Carried(b) = s.bomb { if b < 10 && !s.p[b].alive { s.bomb = Bomb::Carried(0); } }
    if let Start::Site { site, .. } = v.start {
        let cs: Vec<(f32, f32)> = s.map.site_cells[site].iter().map(|&c| s.map.center(c)).collect();
        if cs.is_empty() { return; }
        for k in 0..nt { s.p[k].x = cs[(k + 1) % cs.len()].0; s.p[k].y = cs[(k + 1) % cs.len()].1; }
        s.bomb = Bomb::Planted { x: cs[0].0, y: cs[0].1, site: site as u8, at: s.tick + FUSE_TICKS };
    }
}

/// One round of variation `v`; true = T wins. shortcut: league2 play_k without the REC/TALLY recorders.
fn play_var(s: &mut Sim, pm: &PlaceMap, t: &Ag, c: &Ag, seed: u64, v: &Var) -> bool {
    s.rng = Rng::new(seed); s.match_over = true; s.next_round(); setup(s, v);
    let mut st = seed ^ 0xA5A5;
    let (mut it, mut pl) = ([0usize; 10], [0usize; 10]);
    let mut a = [Action::None; 10];
    let r = real(); let mut f = Feat::new(pm, &r.places);
    let pid: Vec<Option<usize>> = r.places.iter().map(|n| pm.names.iter().position(|x| x == n).map(|k| k + 1)).collect();
    while !s.done {
        if s.tick % 8 == 0 {
            f.update(s, pm);
            for i in 0..10 {
                let ag = if i < 5 { t } else { c };
                if matches!(ag, Ag::St(_)) || !s.p[i].alive { continue; }
                let trig = if s.tick % REDO == 0 { 0 } else if let Some(g) = f.pend[i] { g } else { continue };
                f.pend[i] = None; let k = i % 5; let o = f.obs(s, pm, i, trig);
                match ag {
                    Ag::Th(th) => { let pr = Stub.probs(&o, &th[k * DT..(k + 1) * DT]); it[i] = sample(&pr, rnd(&mut st) as f32); pl[i] = default_place(s, pm, i, it[i]); }
                    Ag::M(_) | Ag::E(_) => {
                        let (r, d): (&Real, &[f32]) = match ag { Ag::M(d) => (r, &d[..]), Ag::E(e) => (&**e, &[]), _ => unreachable!() };
                        let mut th = r.theta_eff(5 * (seed % 128) as usize + k, i < 5); for q in 0..DT { th[q] += d.get(k * DT + q).copied().unwrap_or(0.0); }
                        let (pi, pt) = r.probs(&o, &th); it[i] = sample(&pi, rnd(&mut st) as f32);
                        pl[i] = match pid[sample(&pt, rnd(&mut st) as f32)] { Some(x) => x, None => default_place(s, pm, i, it[i]) };
                    }
                    _ => {}
                }
                if trig == 0 { f.note(s, i, it[i]); }
            }
        }
        for i in 0..10 {
            a[i] = if s.tick % 8 != 0 { Action::None } else { match if i < 5 { t } else { c } {
                Ag::Th(_) | Ag::M(_) | Ag::E(_) => if s.p[i].alive { exec(s, pm, i, it[i], pl[i]) } else { Action::None },
                Ag::St(x) => x.act(s, i) } };
        }
        s.step(&a, 1);
        if s.tick > ROUND_TICKS + FUSE_TICKS + 2000 { break; }
    }
    s.winner == Some(T)
}

// ---- population ----
#[derive(Clone, Copy, PartialEq, Debug)] pub enum Ty { Nash, Stub, Imit, Main, Exploiter }
impl Ty {
    fn s(self) -> &'static str { match self { Ty::Nash => "nash", Ty::Stub => "stub", Ty::Imit => "imit", Ty::Main => "main", Ty::Exploiter => "exploiter" } }
    fn parse(x: &str) -> Option<Ty> { [Ty::Nash, Ty::Stub, Ty::Imit, Ty::Main, Ty::Exploiter].into_iter().find(|t| t.s() == x) }
}
#[derive(Clone)] pub struct Agent { pub name: String, pub ty: Ty, pub x: Vec<f32>, ag: Option<Ag> }
impl Agent {
    /// x: stub theta (5*DT) | imitation delta (5*DT) | ES params for Main/Exploiter | empty for Nash.
    pub fn build(name: &str, ty: Ty, x: Vec<f32>) -> Agent {
        let ag = match ty { Ty::Nash => None, Ty::Stub => Some(Ag::Th(x.clone())), Ty::Imit => Some(Ag::M(x.clone())), Ty::Main | Ty::Exploiter => Some(Ag::E(Arc::new(real().perturbed(&x)))) };
        Agent { name: name.into(), ty, x, ag }
    }
    fn resolve(&self, is_t: bool, nm: &Mix, st: &mut u64) -> Ag { match &self.ag { Some(a) => a.clone(), None => pick(if is_t { &nm.0 } else { &nm.1 }, rnd(st)) } }
}
fn side_t(v: &Var, r: usize) -> bool { match v.side { Side::T => true, Side::CT => false, Side::Both => r % 2 == 0 } }
/// a wins one round of v as T (a_is_t) or CT.
fn game(s: &mut Sim, pm: &PlaceMap, a: &Agent, b: &Agent, a_is_t: bool, seed: u64, v: &Var, nm: &Mix) -> bool {
    let mut st = seed ^ 0x77;
    let (ra, rb) = (a.resolve(a_is_t, nm, &mut st), b.resolve(!a_is_t, nm, &mut st));
    let tw = if a_is_t { play_var(s, pm, &ra, &rb, seed, v) } else { play_var(s, pm, &rb, &ra, seed, v) };
    tw == a_is_t
}
fn in_pool(v: &Var, o: &Agent) -> bool { match v.pool.as_str() { "nash" => o.ty == Ty::Nash, "scripted" => o.ty == Ty::Stub, "imit" => o.ty == Ty::Imit, "main" => o.ty == Ty::Main, _ => true } }
/// mask[j] over pop for variation v; falls back to everyone when the pool is empty.
fn pool_mask(v: &Var, pop: &[Agent], me: Option<usize>) -> Vec<bool> {
    let m: Vec<bool> = pop.iter().enumerate().map(|(j, o)| Some(j) != me && in_pool(v, o)).collect();
    if m.iter().any(|&b| b) { m } else { pop.iter().enumerate().map(|(j, _)| Some(j) != me).collect() }
}

// shortcut: imitation theta is a squashed projection of decision_params.csv columns into a small 5*DT delta on the real model, not a fitted DT=12 theta; fit properly when a per-player theta table exists.
fn imit_rows() -> Vec<Vec<f64>> {
    let txt = ["data/derived/decision_params.csv".to_string(), format!("{}/../data/derived/decision_params.csv", env!("CARGO_MANIFEST_DIR"))].iter().find_map(|p| std::fs::read_to_string(p).ok());
    let rows: Vec<Vec<f64>> = txt.map(|t| t.lines().skip(1).map(|l| l.split(',').skip(4).filter_map(|x| x.parse().ok()).collect::<Vec<f64>>()).filter(|r: &Vec<f64>| r.len() >= 11).collect()).unwrap_or_default();
    if !rows.is_empty() { return rows; }
    let mut st = 4242u64; (0..64).map(|_| (0..11).map(|_| rnd(&mut st)).collect()).collect() // csv absent (e.g. Modal image): synthetic rows
}
fn imit_delta(rows: &[Vec<f64>], k: usize, salt: usize) -> Vec<f32> {
    let row = &rows[(k * rows.len() / 16 + salt) % rows.len()];
    (0..5 * DT).map(|i| { let v = row[(i % DT + i / DT) % row.len()].abs(); (((v / (1.0 + v)) - 0.5) * 0.3) as f32 }).collect()
}
fn stub_theta(seed: u64) -> Vec<f32> { let mut st = seed; (0..5 * DT).map(|_| 0.5 * gauss(&mut st)).collect() }

#[derive(Clone)] pub struct Cfg { pub gens: usize, pub rounds: usize, pub pairs: usize, pub iters: usize, pub threads: usize, pub resume: bool, pub imit: bool, pub out: String }
pub fn init_pop(cfg: &Cfg) -> Vec<Agent> {
    let mut p = vec![Agent::build("nash", Ty::Nash, vec![]), Agent::build("stub_a", Ty::Stub, stub_theta(11)), Agent::build("stub_b", Ty::Stub, stub_theta(12)), Agent::build("main_0", Ty::Main, vec![0.0; real().nparam()])];
    if cfg.imit { let rows = imit_rows(); for k in 0..16 { p.push(Agent::build(&format!("imit_{k}"), Ty::Imit, imit_delta(&rows, k, 0))); } }
    p
}

// ---- evaluation ----
/// wins, n per variation for `a` vs each of `opps` (R rounds each).
fn eval_vs(paths: &Paths, pm: &PlaceMap, cfg: &Cfg, a: &Agent, opps: &[&Agent], vars: &[Var], nm: &Mix, seed: u64) -> Vec<(u32, u32)> {
    let tasks: Vec<(usize, usize)> = (0..vars.len()).flat_map(|v| (0..opps.len()).map(move |k| (v, k))).collect();
    let res = par_map(paths, cfg.threads, tasks.len(), &|s, c| { let (v, k) = tasks[c];
        (0..cfg.rounds).filter(|&r| game(s, pm, a, opps[k], side_t(&vars[v], r), seed + (c * 64 + r) as u64, &vars[v], nm)).count() as u32 });
    let mut out = vec![(0u32, 0u32); vars.len()];
    for (c, w) in res.iter().enumerate() { out[tasks[c].0].0 += w; out[tasks[c].0].1 += cfg.rounds as u32; }
    out
}
fn row(log: &mut String, g: usize, name: &str, ty: &str, v: &str, w: u32, n: u32) { let (p, lo, hi) = wilson(w, n); let _ = writeln!(log, "{g}\t{WORLD}\t{name}\t{ty}\t{v}\t{p:.4}\t{lo:.4}\t{hi:.4}\t{n}"); }

/// Promotion gate: no variation below the champion's CI lower bound, and the mean improves.
pub fn gate(champ_lo: &[f64], new_wr: &[f64], new_mean: f64, champ_mean: f64) -> bool { new_wr.iter().zip(champ_lo).all(|(n, l)| n >= l) && new_mean > champ_mean }

type Tensor = Vec<Vec<Vec<Option<(u32, u32)>>>>; // [var][i][j]
fn matrix(paths: &Paths, pm: &PlaceMap, cfg: &Cfg, pop: &[Agent], vars: &[Var], nm: &Mix, gen: usize) -> Tensor {
    let masks: Vec<Vec<Vec<bool>>> = vars.iter().map(|v| (0..pop.len()).map(|i| pool_mask(v, pop, Some(i))).collect()).collect();
    let cells: Vec<(usize, usize, usize)> = (0..vars.len()).flat_map(|v| (0..pop.len()).flat_map(move |i| (0..pop.len()).map(move |j| (v, i, j)))).filter(|&(v, i, j)| masks[v][i][j]).collect();
    let res = par_map(paths, cfg.threads, cells.len(), &|s, c| { let (v, i, j) = cells[c];
        (0..cfg.rounds).filter(|&r| game(s, pm, &pop[i], &pop[j], side_t(&vars[v], r), HB + gen as u64 * 1_000_003 + (c * 64 + r) as u64, &vars[v], nm)).count() as u32 });
    let mut t: Tensor = vec![vec![vec![None; pop.len()]; pop.len()]; vars.len()];
    for (c, w) in res.iter().enumerate() { let (v, i, j) = cells[c]; t[v][i][j] = Some((*w, cfg.rounds as u32)); }
    t
}
fn mean_wr(t: &Tensor, i: usize, j: usize) -> f64 { let (mut s, mut n) = (0.0, 0); for v in t { if let Some((w, c)) = v[i][j] { s += w as f64 / c as f64; n += 1; } } if n == 0 { 0.5 } else { s / n as f64 } }

// ---- ES ----
type Fit<'a> = &'a (dyn Fn(&mut Sim, &Agent, u64) -> f64 + Sync);
fn es(paths: &Paths, cfg: &Cfg, x0: &[f32], seed: u64, fit: Fit) -> Vec<f32> {
    let (sigma, lr, pairs) = (0.05f32, 0.5f32, cfg.pairs);
    let (mut x, mut st) = (x0.to_vec(), seed);
    for it in 0..cfg.iters {
        let eps: Vec<Vec<f32>> = (0..pairs).map(|_| (0..x.len()).map(|_| gauss(&mut st)).collect()).collect();
        let res = par_map(paths, cfg.threads, 2 * pairs, &|s, c| {
            let sg = if c % 2 == 0 { sigma } else { -sigma };
            let cand = Agent::build("cand", Ty::Main, x.iter().zip(&eps[c / 2]).map(|(a, e)| a + sg * e).collect());
            fit(s, &cand, seed ^ ((it * 1000 + c / 2) as u64).wrapping_mul(7919))
        });
        for (e, p) in eps.iter().zip(res.chunks(2)) { let d = (p[0] - p[1]) as f32 * lr / (2.0 * pairs as f32 * sigma); for (a, b) in x.iter_mut().zip(e) { *a += d * b; } }
    }
    x
}
/// fitness: win rate over R rounds vs opponents drawn from `w` (masked per variation by pool).
fn pfsp_fit(s: &mut Sim, pm: &PlaceMap, cfg: &Cfg, cand: &Agent, pop: &[Agent], w: &[f64], vars: &[Var], nm: &Mix, seed: u64) -> f64 {
    let mut st = seed ^ 0x51; let mut wins = 0;
    for r in 0..cfg.rounds {
        let v = &vars[r % vars.len()];
        let mk: Vec<f64> = pool_mask(v, pop, None).iter().zip(w).map(|(&m, &x)| if m { x } else { 0.0 }).collect();
        let z: f64 = mk.iter().sum(); let mk: Vec<f64> = if z > 0.0 { mk.iter().map(|x| x / z).collect() } else { vec![1.0 / pop.len() as f64; pop.len()] };
        let j = draw(&mk, rnd(&mut st));
        if game(s, pm, cand, &pop[j], side_t(v, r), seed + r as u64, v, nm) { wins += 1; }
    }
    wins as f64 / cfg.rounds as f64
}

// ---- league state / checkpoint ----
pub struct League { pub gen: usize, pub champ: String, pub pop: Vec<Agent> }
impl League {
    pub fn new(pop: Vec<Agent>) -> League { let champ = pop.iter().find(|a| a.ty == Ty::Main).map(|a| a.name.clone()).unwrap_or_else(|| pop[0].name.clone()); League { gen: 0, champ, pop } }
    pub fn save(&self, dir: &str) {
        std::fs::create_dir_all(dir).unwrap();
        let mut s = format!("gen {} champ {}\n", self.gen, self.champ);
        for a in &self.pop { let _ = writeln!(s, "{}|{}|{}", a.name, a.ty.s(), a.x.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")); }
        let tmp = format!("{dir}/state.tmp"); std::fs::write(&tmp, s).unwrap(); std::fs::rename(&tmp, format!("{dir}/state.txt")).unwrap();
    }
    pub fn load(dir: &str) -> Option<League> {
        let txt = std::fs::read_to_string(format!("{dir}/state.txt")).ok()?; let mut ls = txt.lines();
        let h: Vec<&str> = ls.next()?.split(' ').collect(); if h.len() != 4 { return None; }
        let pop = ls.map(|l| { let p: Vec<&str> = l.splitn(3, '|').collect();
            Some(Agent::build(p[0], Ty::parse(p[1])?, p.get(2)?.split_whitespace().filter_map(|v| v.parse().ok()).collect())) }).collect::<Option<Vec<_>>>()?;
        Some(League { gen: h[1].parse().ok()?, champ: h[3].to_string(), pop })
    }
    fn champ_idx(&self) -> usize { self.pop.iter().position(|a| a.name == self.champ).unwrap_or(0) }
}
fn append(path: &str, s: &str, header: Option<&str>) {
    if let Some(d) = std::path::Path::new(path).parent() { let _ = std::fs::create_dir_all(d); }
    let new = std::fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
    if new { if let Some(h) = header { let _ = f.write_all(h.as_bytes()); } }
    let _ = f.write_all(s.as_bytes());
}

/// One generation (steps a-h). Returns the result line.
pub fn step(paths: &Paths, pm: &PlaceMap, cfg: &Cfg, lg: &mut League, vars: &[Var], nm: &Mix) -> String {
    let g = lg.gen + 1; let n = lg.pop.len(); let ci = lg.champ_idx();
    // a. payoff matrix per variation + log rows
    let t = matrix(paths, pm, cfg, &lg.pop, vars, nm, g);
    let mut log = String::new();
    for (v, var) in vars.iter().enumerate() { for (i, a) in lg.pop.iter().enumerate() {
        let (w, c) = t[v][i].iter().flatten().fold((0, 0), |(w, c), x| (w + x.0, c + x.1));
        row(&mut log, g, &a.name, a.ty.s(), &var.name, w, c); } }
    // b. meta-Nash on the symmetrised mean matrix
    let agg: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 0.5 } else { mean_wr(&t, i, j) }).collect()).collect();
    let meta: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| (agg[i][j] + 1.0 - agg[j][i]) / 2.0).collect()).collect();
    let mx = nash(&meta).0; let zs: f64 = mx.iter().sum::<f64>().max(1e-12); let mx: Vec<f64> = mx.iter().map(|x| x / zs).collect();
    let support = mx.iter().filter(|&&p| p > 0.01).count();
    // c. new main vs meta-Nash mixture, PFSP-weighted toward opponents the champion loses to
    let w: Vec<f64> = (0..n).map(|j| (mx[j] + 0.02) * (1.0 - agg[ci][j]).max(0.05).powi(2)).collect();
    let zw: f64 = w.iter().sum(); let w: Vec<f64> = w.iter().map(|x| x / zw).collect();
    let pop = &lg.pop;
    let xm = es(paths, cfg, &pop[ci].x, 1000 + g as u64, &|s, cand, seed| pfsp_fit(s, pm, cfg, cand, pop, &w, vars, nm, seed));
    // d. exploiter vs current champion only
    let champ = &pop[ci]; let one = [1.0];
    let xe = es(paths, cfg, &vec![0.0; xm.len()], 2000 + g as u64, &|s, cand, seed| pfsp_fit(s, pm, cfg, cand, std::slice::from_ref(champ), &one, vars, nm, seed));
    // e. add to population
    let (main, expl) = (Agent::build(&format!("main_{g}"), Ty::Main, xm), Agent::build(&format!("expl_{g}"), Ty::Exploiter, xe));
    // f. held-out benchmark: Nash, best scripted, 4 held-out imitation thetas (salt 7, not in population)
    let rows = imit_rows(); let held: Vec<Agent> = (0..4).map(|k| Agent::build(&format!("held_{k}"), Ty::Imit, imit_delta(&rows, k * 4 + 1, 7))).collect();
    let best_stub = (0..n).filter(|&i| pop[i].ty == Ty::Stub).max_by(|&a, &b| agg[a].iter().sum::<f64>().partial_cmp(&agg[b].iter().sum::<f64>()).unwrap());
    let mut opps: Vec<&Agent> = vec![&pop[0]]; if let Some(b) = best_stub { opps.push(&pop[b]); } opps.extend(held.iter());
    let nash_a = pop.iter().find(|a| a.ty == Ty::Nash); if let Some(a) = nash_a { opps[0] = a; }
    let bseed = HB + 500_000_000 + g as u64 * 1_000_003;
    let bc = eval_vs(paths, pm, cfg, champ, &opps, vars, nm, bseed);
    let bn = eval_vs(paths, pm, cfg, &main, &opps, vars, nm, bseed);
    let be = eval_vs(paths, pm, cfg, &expl, &[champ], vars, nm, bseed + 77);
    for (v, var) in vars.iter().enumerate() {
        row(&mut log, g, &champ.name, "bench:champion", &var.name, bc[v].0, bc[v].1);
        row(&mut log, g, &main.name, "bench:candidate", &var.name, bn[v].0, bn[v].1);
        row(&mut log, g, &expl.name, "exploiter_vs_champion", &var.name, be[v].0, be[v].1); }
    let wr = |b: &[(u32, u32)]| -> Vec<f64> { b.iter().map(|&(w, c)| wilson(w, c).0).collect() };
    let (wc, wn) = (wr(&bc), wr(&bn));
    let (mc, mn) = (wc.iter().sum::<f64>() / wc.len() as f64, wn.iter().sum::<f64>() / wn.len() as f64);
    let lo: Vec<f64> = bc.iter().map(|&(w, c)| wilson(w, c).1).collect();
    let exploit = be.iter().map(|b| b.0 as f64).sum::<f64>() / be.iter().map(|b| b.1 as f64).sum::<f64>().max(1.0);
    // g. promotion gate
    let promote = gate(&lo, &wn, mn, mc);
    let newname = main.name.clone(); let cur = champ.name.clone();
    lg.pop.push(main); lg.pop.push(expl);
    if promote { lg.champ = newname; }
    lg.gen = g;
    let mean_bench = if promote { mn } else { mc };
    // h. outputs + checkpoint
    append(&format!("{}/league3_log.tsv", cfg.out), &log, Some("gen\tworld\tagent\ttype\tvariation\twin_rate\tci_low\tci_high\tn\n"));
    let line = format!("gen {g} champion {} (was {cur}, promote={promote}) exploitability {exploit:.3} mean_bench {mean_bench:.3} meta_nash_support {support}\n", lg.champ);
    append(&format!("{}/league3_result.txt", cfg.out), &line, None);
    lg.save(&format!("{}/league3_ckpt", cfg.out));
    line
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let flag = |n: &str, d: usize| a.iter().position(|v| v == n).and_then(|i| a.get(i + 1)?.parse().ok()).unwrap_or(d);
    let sflag = |n: &str, d: &str| a.iter().position(|v| v == n).and_then(|i| a.get(i + 1).cloned()).unwrap_or(d.to_string());
    let cfg = Cfg { gens: flag("--gens", 3), rounds: flag("--rounds", 8), pairs: flag("--pairs", 8), iters: flag("--iters", 2), threads: flag("--threads", 4), resume: a.iter().any(|v| v == "--resume"), imit: a.iter().any(|v| v == "--imit"), out: sflag("--out", ".") };
    let vars = parse_vars(&std::fs::read_to_string(sflag("--vars", &format!("{}/stubs/variations.txt", env!("CARGO_MANIFEST_DIR")))).expect("variations")).expect("parse variations");
    let (paths, nm) = (test_paths(), nash_mix()); let pm = load_pm(&paths);
    let mut lg = if cfg.resume { League::load(&format!("{}/league3_ckpt", cfg.out)) } else { None }.unwrap_or_else(|| League::new(init_pop(&cfg)));
    let target = lg.gen + cfg.gens;
    while lg.gen < target { print!("{}", step(&paths, &pm, &cfg, &mut lg, &vars, &nm)); }
}

#[cfg(test)]
mod t {
    use super::*;
    const TINY: &str = "t1|start=full|econ=pistol|side=both|pool=all\nt2|start=adv:2:2|econ=full|side=t|pool=all\n";
    fn tiny_cfg(tag: &str) -> Cfg { let d = std::env::temp_dir().join(format!("l3_{tag}_{}", std::process::id())); let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap(); Cfg { gens: 1, rounds: 4, pairs: 1, iters: 1, threads: 2, resume: false, imit: false, out: d.to_string_lossy().into() } }
    fn tiny_pop() -> Vec<Agent> { vec![Agent::build("nash", Ty::Nash, vec![]), Agent::build("stub_a", Ty::Stub, stub_theta(11)), Agent::build("main_0", Ty::Main, vec![0.0; real().nparam()])] }
    #[test]
    fn variations_parse() {
        let v = parse_vars(&std::fs::read_to_string(format!("{}/stubs/variations.txt", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap();
        assert!(v.len() >= 10);
        assert!(v.iter().any(|x| x.start == Start::Site { site: 0, nt: 2, nct: 3 } && x.side == Side::CT)); // retake A 3v2
        assert!(v.iter().any(|x| x.econ == Econ::EcoT) && v.iter().any(|x| matches!(x.start, Start::Adv { nt: 5, nct: 5 })));
        assert!(parse_var("x|start=retake:C:3:2").is_err() && parse_var("x|start=adv:0:2").is_err() && parse_var("x|pool=zzz").is_err());
    }
    #[test]
    fn tiny_league_logs_every_agent_variation() {
        let (cfg, paths) = (tiny_cfg("tiny"), test_paths()); let pm = load_pm(&paths); let nm = nash_mix();
        let vars = parse_vars(TINY).unwrap(); let mut lg = League::new(tiny_pop());
        step(&paths, &pm, &cfg, &mut lg, &vars, &nm);
        let log = std::fs::read_to_string(format!("{}/league3_log.tsv", cfg.out)).unwrap();
        for a in ["nash", "stub_a", "main_0"] { for v in ["t1", "t2"] {
            assert!(log.lines().any(|l| { let c: Vec<&str> = l.split('\t').collect(); c.len() == 9 && c[2] == a && c[4] == v && c[1] == "grid" }), "missing row {a} {v}"); } }
        assert!(log.lines().skip(1).all(|l| l.split('\t').all(|c| !c.contains("NaN"))));
        assert_eq!(lg.pop.len(), 5); assert!(std::fs::read_to_string(format!("{}/league3_result.txt", cfg.out)).unwrap().starts_with("gen 1 champion"));
    }
    #[test]
    fn resume_same_population() {
        let (cfg, paths) = (tiny_cfg("resume"), test_paths()); let pm = load_pm(&paths); let nm = nash_mix();
        let vars = parse_vars(TINY).unwrap(); let mut lg = League::new(tiny_pop());
        step(&paths, &pm, &cfg, &mut lg, &vars, &nm);
        let r = League::load(&format!("{}/league3_ckpt", cfg.out)).expect("ckpt");
        assert_eq!((r.gen, r.pop.len(), &r.champ), (lg.gen, lg.pop.len(), &lg.champ));
        assert!(r.pop.iter().zip(&lg.pop).all(|(a, b)| a.name == b.name && a.ty == b.ty && a.x == b.x));
    }
    #[test]
    fn gate_rejects_regression() {
        // synthetic agent: much better mean, but variation 1 falls below the champion's CI lower bound
        assert!(!gate(&[0.40, 0.40], &[0.90, 0.30], 0.60, 0.45));
        assert!(!gate(&[0.40, 0.40], &[0.50, 0.50], 0.45, 0.45)); // no mean improvement
        assert!(gate(&[0.40, 0.40], &[0.55, 0.45], 0.50, 0.45));
    }
}
