//! Intent-bot league: per-player theta, PFSP opponents, Elo, CEM with imitation penalty, main + exploiters.
//! usage: league2 [gens] [rounds] [threads] | league2 diag [--rounds N] [--threads N] | league2 es [--gens 3 --pairs 16 --rounds 50 --beta 0.5 --threads N]
//! older usage: league2 [gens] [rounds] [threads]   (also runs the stub-vs-Nash baseline first)
use sim::{intent::*, plans::*, safeexp::*, sim::*};
use std::sync::{atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed}, Arc, Mutex, OnceLock};
/// Diag/ES recorders (off unless REC_ON): sim obs, executor outcomes (intent, reached, ticks), T funnel (model?, reached site, planted, first contact tick).
struct Rec { cap: usize, obs: Vec<Vec<f32>>, ex: Vec<(usize, bool, u32)>, fun: Vec<(bool, bool, bool, Option<u32>)> }
static REC: Mutex<Rec> = Mutex::new(Rec { cap: 0, obs: Vec::new(), ex: Vec::new(), fun: Vec::new() });
static REC_ON: AtomicBool = AtomicBool::new(false);
fn rec_start(cap: usize) { let mut r = REC.lock().unwrap(); *r = Rec { cap, obs: vec![], ex: vec![], fun: vec![] }; REC_ON.store(true, Relaxed); }
fn rec_take() -> Rec { REC_ON.store(false, Relaxed); std::mem::replace(&mut *REC.lock().unwrap(), Rec { cap: 0, obs: vec![], ex: vec![], fun: vec![] }) }
static TALLY: [AtomicUsize; NI] = [const { AtomicUsize::new(0) }; NI];
fn real() -> &'static Real { static R: OnceLock<Real> = OnceLock::new(); R.get_or_init(|| Real::load(&format!("{}/stubs/intent_model.txt", env!("CARGO_MANIFEST_DIR"))).expect("intent_model")) }

pub enum Ag { Th(Vec<f32>), St(Strat), M(Vec<f32>), E(Arc<Real>) } // E = ES-perturbed model; // Th = stub, 5*DT flat theta; M = real model, 5*DT delta added to its theta_eff (group = seed%128)
const REDO: u32 = 32;

pub fn mix(txt: &str, head: &str) -> Vec<(Strat, f64)> {
    let line = txt.lines().find(|l| l.starts_with(head)).expect("mix line");
    let v: Vec<(Strat, f64)> = line[head.len()..].split(" + ").filter_map(|t| {
        let w: f64 = t.split('*').next()?.trim().parse().ok()?;
        parse_mix(&format!("X: {t}"), "X: ").into_iter().next().map(|s| (s, w))
    }).collect();
    let z: f64 = v.iter().map(|x| x.1).sum();
    v.into_iter().map(|(s, w)| (s, w / z)).collect()
}

/// One round; true = T wins.
pub fn play(s: &mut Sim, pm: &PlaceMap, t: &Ag, c: &Ag, seed: u64) -> bool { play_k(s, pm, t, c, seed).0 }

/// Round with outcome kind: explode / ct_elim / defuse / t_elim / timeout.
pub fn play_k(s: &mut Sim, pm: &PlaceMap, t: &Ag, c: &Ag, seed: u64) -> (bool, &'static str) {
    s.rng = Rng::new(seed); s.match_over = true; s.next_round();
    let mut st = seed ^ 0xA5A5;
    let (mut it, mut pl) = ([0usize; 10], [0usize; 10]);
    let mut a = [Action::None; 10];
    let rec = REC_ON.load(Relaxed); let mut ex: [Option<(usize, usize, u32)>; 10] = [None; 10]; let (mut reached, mut planted) = (false, false);
    let r = real(); let mut f = Feat::new(pm, &r.places);
    let pid: Vec<Option<usize>> = r.places.iter().map(|n| pm.names.iter().position(|x| x == n).map(|k| k + 1)).collect();
    while !s.done {
        if s.tick % 8 == 0 {
            f.update(s, pm);
            if rec {
                for i in 0..10 { if let Some((x, p, t0)) = ex[i] {
                    let at = s.cell_xy(i).map(|c| pm.place_of(c)) == Some(p); let dt = s.tick as u32 - t0;
                    if at || dt >= 128 || !s.p[i].alive { if s.p[i].alive || at { REC.lock().unwrap().ex.push((x, at, dt)); } ex[i] = None; } } }
                if let Bomb::Planted { .. } = s.bomb { planted = true; reached = true; }
                if let Bomb::Carried(b) = s.bomb { if s.cell_xy(b).map_or(false, |c| s.map.site[c] != 0) { reached = true; } }
            }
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
                        if rec { let mut g = REC.lock().unwrap(); if g.obs.len() < g.cap && (s.tick / 8 + i as u32) % 7 == 0 { g.obs.push(o.clone()); } }
                        let (pi, pt) = r.probs(&o, &th); it[i] = sample(&pi, rnd(&mut st) as f32); TALLY[it[i]].fetch_add(1, Relaxed);
                        pl[i] = match pid[sample(&pt, rnd(&mut st) as f32)] { Some(x) => x, None => default_place(s, pm, i, it[i]) };
                        if rec { ex[i] = Some((it[i], pl[i], s.tick as u32)); }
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
    if rec { REC.lock().unwrap().fun.push((!matches!(t, Ag::St(_)), reached, planted, s.kev.first().map(|k| k.0 as u32))); }
    (s.winner == Some(T), s.end_kind())
}

fn nash() -> (Vec<(Strat, f64)>, Vec<(Strat, f64)>) {
    let txt = ["oracle_policy.txt".to_string(), format!("{}/../weights/oracle_policy.txt", env!("CARGO_MANIFEST_DIR"))].iter().find_map(|p| std::fs::read_to_string(p).ok()).expect("oracle_policy.txt");
    (mix(&txt, "T mix:"), mix(&txt, "CT mix:"))
}
fn pick(m: &[(Strat, f64)], u: f64) -> Ag { Ag::St(m[draw(&m.iter().map(|x| x.1).collect::<Vec<_>>(), u)].0.clone()) }

/// Model wins one round vs Nash on `seed`; even r = model T, odd r = model CT.
fn vs_nash(s: &mut Sim, pm: &PlaceMap, m: &Ag, nm: &(Vec<(Strat, f64)>, Vec<(Strat, f64)>), r: usize, seed: u64) -> bool {
    let mut st = seed ^ 0x77;
    if r % 2 == 0 { play(s, pm, m, &pick(&nm.1, rnd(&mut st)), seed) } else { !play(s, pm, &pick(&nm.0, rnd(&mut st)), m, seed) }
}

fn median(v: &mut Vec<u32>) -> f64 { if v.is_empty() { return f64::NAN; } v.sort(); v[v.len() / 2] as f64 / 16.0 }

/// Sim-vs-real feature drift, per-intent executor success, T funnel (model vs Nash T).
fn diag(paths: &Paths, pm: &PlaceMap, threads: usize, n: usize) -> String {
    let nm = nash(); let md = Ag::M(vec![0.0; 5 * DT]); let mut o = String::new();
    rec_start(2000);
    par_map(paths, threads, 2 * n, &|s, k| vs_nash(s, pm, &md, &nm, k, MS + (k / 2) as u64));
    // Nash-vs-Nash rounds for the Nash T funnel
    par_map(paths, threads, n, &|s, k| { let mut st = k as u64 + 3; play(s, pm, &pick(&nm.0, rnd(&mut st)), &pick(&nm.1, rnd(&mut st)), MS + k as u64) });
    let r = rec_take();
    let txt = std::fs::read_to_string(format!("{}/stubs/feat_stats.txt", env!("CARGO_MANIFEST_DIR"))).expect("stubs/feat_stats.txt (copy of data/derived/feat_stats.txt)");
    let st: Vec<(f64, f64)> = txt.lines().skip(1).map(|l| { let mut w = l.split_whitespace().map(|x| x.parse::<f64>().unwrap()); (w.next().unwrap(), w.next().unwrap()) }).collect();
    let mut z: Vec<(f64, usize, f64, f64)> = (0..st.len().min(NF)).map(|j| {
        let m = r.obs.iter().map(|x| x[j] as f64).sum::<f64>() / r.obs.len().max(1) as f64; ((m - st[j].0).abs() / st[j].1.max(1e-6), j, m, st[j].0) }).collect();
    z.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    o.push_str(&format!("diag: {} sim obs; top10 |std mean diff| (feat idx: z sim_mean real_mean)\n", r.obs.len()));
    for (d, j, m, rm) in z.iter().take(10) { o.push_str(&format!("  f{j}: {d:.2} {m:.3} {rm:.3}\n")); }
    o.push_str("executor success within 8s (intent: n, %reached, median s):\n");
    for (k, nme) in INTENTS.iter().enumerate() {
        let v: Vec<&(usize, bool, u32)> = r.ex.iter().filter(|e| e.0 == k).collect(); if v.is_empty() { continue; }
        let mut ts: Vec<u32> = v.iter().filter(|e| e.1).map(|e| e.2).collect();
        o.push_str(&format!("  {nme}: n={} {:.0}% med {:.1}s\n", v.len(), 100.0 * ts.len() as f64 / v.len() as f64, median(&mut ts)));
    }
    for (nme, mm) in [("model T", true), ("Nash T", false)] {
        let v: Vec<_> = r.fun.iter().filter(|f| f.0 == mm).collect(); let c = v.len().max(1) as f64;
        let mut ct: Vec<u32> = v.iter().filter_map(|f| f.3).collect();
        o.push_str(&format!("T funnel {nme}: rounds={} carrier-at-site {:.0}% plant {:.0}% first-contact med {:.1}s\n", v.len(),
            100.0 * v.iter().filter(|f| f.1).count() as f64 / c, 100.0 * v.iter().filter(|f| f.2).count() as f64 / c, median(&mut ct)));
    }
    o
}

/// Antithetic ES on the decision head (W2|b2|Ui). fitness = win rate vs Nash - beta*KL(policy||imitation) on a fixed state set.
/// Returns (mean fitness per gen, final params).
fn es(paths: &Paths, pm: &PlaceMap, gens: usize, pairs: usize, rounds: usize, threads: usize, beta: f64, log: &mut String) -> (Vec<f64>, Vec<f32>) {
    let (base, nm) = (real(), nash()); let np = base.nparam();
    let (sigma, lr) = (0.05f32, 0.5f32);
    rec_start(200); { let mut s = new_sim(paths); for r in 0..2 { play(&mut s, pm, &Ag::M(vec![0.0; 5 * DT]), &Ag::M(vec![0.0; 5 * DT]), HB + r); } }
    let states = rec_take().obs; let th = base.theta_eff(0, true);
    let q: Vec<[f32; NI]> = states.iter().map(|x| base.probs(x, &th).0).collect();
    let kl = |m: &Real| -> f64 { states.iter().zip(&q).map(|(x, q)| { let p = m.probs(x, &th).0; (0..NI).map(|k| if p[k] > 1e-9 { (p[k] * (p[k] / q[k].max(1e-9)).ln()) as f64 } else { 0.0 }).sum::<f64>() }).sum::<f64>() / states.len().max(1) as f64 };
    let (mut x, mut st, mut hist) = (vec![0.0f32; np], 99u64, vec![]);
    for g in 0..gens {
        let eps: Vec<Vec<f32>> = (0..pairs).map(|_| (0..np).map(|_| gauss(&mut st)).collect()).collect();
        let res = par_map(paths, threads, 2 * pairs, &|s, c| {
            let sg = if c % 2 == 0 { sigma } else { -sigma };
            let m = Arc::new(base.perturbed(&x.iter().zip(&eps[c / 2]).map(|(a, e)| a + sg * e).collect::<Vec<_>>()));
            let w = (0..rounds).filter(|&r| vs_nash(s, pm, &Ag::E(m.clone()), &nm, r, HB + 1000 * g as u64 + r as u64)).count();
            w as f64 / rounds as f64 - beta * kl(&m)
        });
        for (e, p) in eps.iter().zip(res.chunks(2)) { let d = (p[0] - p[1]) as f32 * lr / (2.0 * pairs as f32 * sigma); for (a, b) in x.iter_mut().zip(e) { *a += d * b; } }
        let mf = res.iter().sum::<f64>() / res.len() as f64; hist.push(mf);
        log.push_str(&format!("es gen {g} mean fitness {mf:.4} |x|={:.4}\n", x.iter().map(|v| (v * v) as f64).sum::<f64>().sqrt()));
    }
    (hist, x)
}

struct Ent { th: Vec<f32>, elo: f64, w: f64, g: f64, exploiter: bool }
const LAMBDA: f32 = 0.05; // penalty weight on |theta - theta_imit|^2 / dim; theta_imit = 0 for the stub
const SIGMA: f32 = 0.5;

fn pfsp(p: f64) -> f64 { (1.0 - p).powi(2) + 0.02 }
fn gauss(st: &mut u64) -> f32 { let (u, v) = (rnd(st).max(1e-9), rnd(st)); ((-2.0 * u.ln()).sqrt() * (6.2831853 * v).cos()) as f32 }

/// Train; returns final pop elos. `wins[i][j]` = i's winrate vs j.
fn league(paths: &Paths, pm: &PlaceMap, gens: usize, rounds: usize, threads: usize, log: &mut String) -> Vec<f64> {
    let (nm, ne, k) = (3usize, 1usize, 8usize);
    let mut st = 12345u64;
    let mut pop: Vec<Ent> = (0..nm + ne).map(|i| Ent { th: vec![0.0; 5 * DT], elo: 1000.0, w: 0.0, g: 0.0, exploiter: i >= nm }).collect();
    let mut wr = vec![vec![0.5f64; pop.len()]; pop.len()];
    for g in 0..gens {
        for i in 0..pop.len() {
            // opponent: exploiters face main 0; mains PFSP over other mains
            let j = if pop[i].exploiter { 0 } else {
                let ws: Vec<f64> = (0..nm).map(|j| if j == i { 0.0 } else { pfsp(wr[i][j]) }).collect();
                let z: f64 = ws.iter().sum(); draw(&ws.iter().map(|w| w / z).collect::<Vec<_>>(), rnd(&mut st))
            };
            let opp = pop[j].th.clone();
            let cand: Vec<Vec<f32>> = (0..k).map(|c| if c == 0 { pop[i].th.clone() } else { pop[i].th.iter().map(|x| x + SIGMA * gauss(&mut st)).collect() }).collect();
            let base = 1000 * (g * 16 + i) as u64;
            let res = par_map(paths, threads, k, &|s, c| {
                let me = Ag::M(cand[c].clone()); let op = Ag::M(opp.clone());
                let w = (0..rounds).filter(|&r| { let sd = HB + base + r as u64; if r % 2 == 0 { play(s, pm, &me, &op, sd) } else { !play(s, pm, &op, &me, sd) } }).count();
                w as f64 / rounds as f64
            });
            let fit: Vec<f64> = (0..k).map(|c| res[c] - (LAMBDA as f64) * cand[c].iter().map(|x| (x * x) as f64).sum::<f64>() / cand[c].len() as f64).collect();
            let mut ord: Vec<usize> = (0..k).collect(); ord.sort_by(|&a, &b| fit[b].partial_cmp(&fit[a]).unwrap());
            let el = &ord[..k / 2];
            pop[i].th = (0..5 * DT).map(|d| el.iter().map(|&c| cand[c][d]).sum::<f32>() / el.len() as f32).collect();
            // Elo from the unperturbed candidate's result vs j
            let p = res[0]; let e = 1.0 / (1.0 + 10f64.powf((pop[j].elo - pop[i].elo) / 400.0));
            let d = 16.0 * (p - e); pop[i].elo += d; pop[j].elo -= d;
            wr[i][j] = 0.7 * wr[i][j] + 0.3 * p; wr[j][i] = 1.0 - wr[i][j];
            pop[i].w += p; pop[i].g += 1.0;
        }
        log.push_str(&format!("gen {g} elo {:?}\n", pop.iter().map(|e| e.elo.round() as i64).collect::<Vec<_>>()));
    }
    pop.iter().map(|e| e.elo).collect()
}

fn baseline(paths: &Paths, pm: &PlaceMap, n: usize, threads: usize) -> (f64, f64) {
    let txt = ["oracle_policy.txt".to_string(), format!("{}/../weights/oracle_policy.txt", env!("CARGO_MANIFEST_DIR"))].iter().find_map(|p| std::fs::read_to_string(p).ok()).expect("oracle_policy.txt");
    let (tm, cm) = (mix(&txt, "T mix:"), mix(&txt, "CT mix:"));
    let pick = |m: &[(Strat, f64)], u: f64| m[draw(&m.iter().map(|x| x.1).collect::<Vec<_>>(), u)].0.clone();
    let stub = Ag::Th(vec![0.0; 5 * DT]);
    let r = par_map(paths, threads, 2 * n, &|s, k| {
        let mut st = k as u64 + 77;
        let sd = MS + (k % n) as u64;
        if k < n { play(s, pm, &stub, &Ag::St(pick(&cm, rnd(&mut st))), sd) } else { !play(s, pm, &Ag::St(pick(&tm, rnd(&mut st))), &stub, sd) }
    });
    let mut kinds = std::collections::BTreeMap::new();
    let ks = par_map(paths, threads, 2 * n, &|s, k| {
        let mut st = k as u64 + 77; let sd = MS + (k % n) as u64;
        if k < n { play_k(s, pm, &stub, &Ag::St(pick(&cm, rnd(&mut st))), sd).1 } else { play_k(s, pm, &Ag::St(pick(&tm, rnd(&mut st))), &stub, sd).1 }
    });
    for k in ks { *kinds.entry(k).or_insert(0usize) += 1; }
    eprintln!("baseline outcome kinds: {kinds:?}");
    let f = |v: &[bool]| v.iter().filter(|&&b| b).count() as f64 / n as f64;
    (f(&r[..n]), f(&r[n..]))
}

fn wilson(w: usize, n: usize) -> String { let (p, z) = (w as f64 / n as f64, 1.96f64); let d = 1.0 + z * z / n as f64; let c = (p + z * z / (2.0 * n as f64)) / d; let h = z * (p * (1.0 - p) / n as f64 + z * z / (4.0 * (n * n) as f64)).sqrt() / d; format!("{p:.3} [{:.3},{:.3}] n={n}", c - h, c + h) }

/// Imitation (KL/TV vs real label distribution) and win rates of the real model, n rounds each.
fn evals(paths: &Paths, pm: &PlaceMap, threads: usize) -> String {
    let txt = ["oracle_policy.txt".to_string(), format!("{}/../weights/oracle_policy.txt", env!("CARGO_MANIFEST_DIR"))].iter().find_map(|p| std::fs::read_to_string(p).ok()).expect("oracle_policy.txt");
    let (tm, cm) = (mix(&txt, "T mix:"), mix(&txt, "CT mix:"));
    let pick = |m: &[(Strat, f64)], u: f64| m[draw(&m.iter().map(|x| x.1).collect::<Vec<_>>(), u)].0.clone();
    let (n, md, stub) = (200usize, Ag::M(vec![0.0; 5 * DT]), Ag::Th(vec![0.0; 5 * DT]));
    let mut o = String::new();
    for q in &TALLY { q.store(0, Relaxed); }
    let wt: usize = par_map(paths, threads, n, &|s, k| { let mut st = k as u64 + 5; play(s, pm, &md, &Ag::St(pick(&cm, rnd(&mut st))), MS + k as u64) }).into_iter().filter(|&b| b).count();
    let wc: usize = par_map(paths, threads, n, &|s, k| { let mut st = k as u64 + 9; !play(s, pm, &Ag::St(pick(&tm, rnd(&mut st))), &md, MS + k as u64) }).into_iter().filter(|&b| b).count();
    let tl: Vec<f64> = TALLY.iter().map(|q| q.load(Relaxed) as f64).collect(); let z: f64 = tl.iter().sum::<f64>().max(1.0);
    let mut p = [0.08 / 6.0; NI]; for (k, v) in [(0, 0.28), (12, 0.20), (5, 0.14), (11, 0.13), (6, 0.04), (2, 0.035), (1, 0.03)] { p[k] = v; }
    let q: Vec<f64> = tl.iter().map(|v| (v / z).max(1e-4)).collect();
    let kl: f64 = (0..NI).map(|k| p[k] * (p[k] / q[k]).ln()).sum(); let tv: f64 = (0..NI).map(|k| (p[k] - v_(&tl, z, k)).abs()).sum::<f64>() / 2.0;
    o.push_str(&format!("model intents vs Nash (n={z}): {:?}\nimitation KL(real||model)={kl:.3} TV={tv:.3}\n", INTENTS.iter().zip(&tl).map(|(a, b)| format!("{a}:{:.3}", b / z)).collect::<Vec<_>>()));
    o.push_str(&format!("model as T vs Nash CT: {}\nmodel as CT vs Nash T: {}\n", wilson(wt, n), wilson(wc, n)));
    let ws: usize = par_map(paths, threads, n, &|s, k| if k % 2 == 0 { play(s, pm, &md, &stub, MS + k as u64) } else { !play(s, pm, &stub, &md, MS + k as u64) }).into_iter().filter(|&b| b).count();
    o.push_str(&format!("model vs stub (alternating sides): {}\n", wilson(ws, n)));
    o
}
fn v_(tl: &[f64], z: f64, k: usize) -> f64 { tl[k] / z }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let flag = |n: &str, d: f64| a.iter().position(|v| v == n).and_then(|i| a.get(i + 1)?.parse().ok()).unwrap_or(d);
    let paths = test_paths();
    if matches!(a.get(1).map(|s| s.as_str()), Some("diag") | Some("es")) {
        let pm = PlaceMap::load(&format!("{}/stubs/grid_places.txt", env!("CARGO_MANIFEST_DIR")), &new_sim(&paths).map);
        let threads = flag("--threads", 4.0) as usize;
        if a[1] == "diag" { print!("{}", diag(&paths, &pm, threads, flag("--rounds", 100.0) as usize)); } else {
            let mut log = String::new(); let (h, x) = es(&paths, &pm, flag("--gens", 3.0) as usize, flag("--pairs", 16.0) as usize, flag("--rounds", 50.0) as usize, threads, flag("--beta", 0.5), &mut log);
            print!("{log}final fitness {h:?} |x|={:.4}\n", x.iter().map(|v| (v * v) as f64).sum::<f64>().sqrt()); }
        return;
    }
    let (gens, rounds, threads) = (arg(1, 4), arg(2, 6), arg(3, 4));
    let pm = PlaceMap::load(&format!("{}/stubs/grid_places.txt", env!("CARGO_MANIFEST_DIR")), &new_sim(&paths).map);
    let (bt, bc) = baseline(&paths, &pm, 40, threads);
    let mut log = format!("baseline stub-vs-Nash (40 rounds each): stub as T wins {bt:.3}; stub as CT wins {bc:.3}\n");
    log.push_str(&evals(&paths, &pm, threads));
    let el = league(&paths, &pm, gens, rounds, threads, &mut log);
    log.push_str(&format!("final elo {el:?}\n"));
    print!("{log}");
}

fn test_paths() -> Paths { let d = format!("{}/stubs", env!("CARGO_MANIFEST_DIR")); Paths { grid: format!("{d}/dust2_grid_full.json"), combat: format!("{d}/combat.json") } }

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn outcomes_not_degenerate() {
        let paths = test_paths();
        let pm = PlaceMap::load(&format!("{}/stubs/grid_places.txt", env!("CARGO_MANIFEST_DIR")), &new_sim(&paths).map);
        let mut s = new_sim(&paths);
        let stub = Ag::Th(vec![0.0; 5 * DT]);
        let ks: Vec<_> = (0..12).map(|r| play_k(&mut s, &pm, &stub, &stub, HB + r).1).collect();
        assert!(ks.iter().any(|k| *k != ks[0]), "all rounds same outcome: {ks:?}");
    }
    #[test]
    fn smoke_two_gens() {
        let paths = test_paths();
        let pm = PlaceMap::load(&format!("{}/stubs/grid_places.txt", env!("CARGO_MANIFEST_DIR")), &new_sim(&paths).map);
        let mut log = String::new();
        let (h, x) = es(&paths, &pm, 1, 2, 4, 2, 0.5, &mut log);
        assert!(h.iter().all(|f| f.is_finite()), "fitness not finite: {log}");
        assert!(x.iter().any(|v| *v != 0.0), "params unchanged: {log}");
    }
}
