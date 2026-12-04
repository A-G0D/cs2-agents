//! World scorecard: Nash-vs-Nash and model-vs-Nash rounds in grid and real worlds, each metric beside its pro value.
//! usage: scorecard [rounds] [threads]  -> prints and writes ../results/scorecard_result.txt
use sim::{combat::Combat, intent::*, map::Map, plans::*, realworld, safeexp::*, sim::*};
use std::rc::Rc;
use std::sync::{Arc, OnceLock};
const VERSION: &str = "scorecard-v1";
// Pro values: post-plant T win 0.82 and explode rate 0.17 are the pro-demo figures used in league2_result.txt / data/derived/sim_vs_real.txt (not re-verified here).
// Other pro columns (T win, alive at plant, first contact, intent mix) are read from stubs/pro_ref.txt (`key value` lines) if present, else n/a.
fn real() -> &'static Real { static R: OnceLock<Real> = OnceLock::new(); R.get_or_init(|| Real::load(&format!("{}/stubs/intent_model.txt", env!("CARGO_MANIFEST_DIR"))).expect("intent_model")) }
fn mixes() -> (Vec<(Strat, f64)>, Vec<(Strat, f64)>) {
    let txt = ["oracle_policy.txt".to_string(), format!("{}/../weights/oracle_policy.txt", env!("CARGO_MANIFEST_DIR"))].iter().find_map(|p| std::fs::read_to_string(p).ok()).expect("oracle_policy.txt");
    let f = |head: &str| -> Vec<(Strat, f64)> {
        let line = txt.lines().find(|l| l.starts_with(head)).expect("mix line");
        let v: Vec<(Strat, f64)> = line[head.len()..].split(" + ").filter_map(|t| { let w: f64 = t.split('*').next()?.trim().parse().ok()?; parse_mix(&format!("X: {t}"), "X: ").into_iter().next().map(|s| (s, w)) }).collect();
        let z: f64 = v.iter().map(|x| x.1).sum(); v.into_iter().map(|(s, w)| (s, w / z)).collect() };
    (f("T mix:"), f("CT mix:"))
}
fn pick(m: &[(Strat, f64)], u: f64) -> Strat { m[draw(&m.iter().map(|x| x.1).collect::<Vec<_>>(), u)].0.clone() }
#[derive(Clone)] enum Ag { St(Strat), M }
#[derive(Default, Clone)]
struct R { t_win: bool, kind: &'static str, planted: bool, alive_plant: Option<(usize, usize)>, first: Option<u32>, mix: [u32; NI], ex: Vec<(usize, bool)> }
fn play(s: &mut Sim, pm: &PlaceMap, rw: Option<&realworld::RealWorld>, t: &Ag, c: &Ag, seed: u64) -> R {
    s.rng = Rng::new(seed); s.match_over = true; s.next_round();
    let mut st = seed ^ 0xA5A5; let r = real(); let mut f = Feat::new(pm, &r.places);
    let pid: Vec<Option<usize>> = r.places.iter().map(|n| pm.names.iter().position(|x| x == n).map(|k| k + 1)).collect();
    let (mut it, mut pl) = ([0usize; 10], [0usize; 10]); let mut a = [Action::None; 10];
    let mut o = R::default(); let mut ex: [Option<(usize, usize, u32)>; 10] = [None; 10];
    while !s.done {
        if s.tick % 8 == 0 {
            f.update(s, pm);
            if o.alive_plant.is_none() { if let Bomb::Planted { .. } = s.bomb { o.planted = true; o.alive_plant = Some((s.alive_count(T), s.alive_count(CT))); } }
            for i in 0..10 { if let Some((x, p, t0)) = ex[i] {
                let cur = match rw { Some(w) => pm.place_real(w, s.p[i].x, s.p[i].y), None => s.cell_xy(i).map_or(0, |c| pm.place_of(c)) };
                let dt = s.tick - t0; if cur == p || dt >= 512 || !s.p[i].alive { if s.p[i].alive || cur == p { o.ex.push((x, cur == p)); } ex[i] = None; } } }
            for i in 0..10 {
                let ag = if i < 5 { t } else { c };
                if matches!(ag, Ag::St(_)) || !s.p[i].alive { continue; }
                let trig = if s.tick % 32 == 0 { 0 } else if let Some(g) = f.pend[i] { g } else { continue };
                f.pend[i] = None; let k = i % 5; let ob = f.obs(s, pm, i, trig);
                let th = r.theta_eff(5 * (seed % 128) as usize + k, i < 5);
                let (pi, pt) = r.probs(&ob, &th); it[i] = sample(&pi, rnd(&mut st) as f32); o.mix[it[i]] += 1;
                pl[i] = match pid[sample(&pt, rnd(&mut st) as f32)] { Some(x) => x, None => default_place(s, pm, i, it[i]) };
                let here = match rw { Some(w) => pm.place_real(w, s.p[i].x, s.p[i].y), None => s.cell_xy(i).map_or(0, |c| pm.place_of(c)) };
                if ex[i].is_none() && here != pl[i] { ex[i] = Some((it[i], pl[i], s.tick)); } if trig == 0 { f.note(s, i, it[i]); }
            }
        }
        for i in 0..10 { a[i] = if s.tick % 8 != 0 { Action::None } else { match if i < 5 { t } else { c } {
            Ag::M => if s.p[i].alive { exec(s, pm, i, it[i], pl[i]) } else { Action::None }, Ag::St(x) => x.act(s, i) } }; }
        s.step(&a, 1);
        if s.tick > ROUND_TICKS + FUSE_TICKS + 2000 { break; }
    }
    o.t_win = s.winner == Some(T); o.kind = s.end_kind(); o.first = s.kev.first().map(|k| k.0 as u32); o
}
fn wilson(w: usize, n: usize) -> String { if n == 0 { return "n/a".into(); } let (p, z) = (w as f64 / n as f64, 1.96f64); let d = 1.0 + z * z / n as f64; let c = (p + z * z / (2.0 * n as f64)) / d; let h = z * (p * (1.0 - p) / n as f64 + z * z / (4.0 * (n * n) as f64)).sqrt() / d; format!("{p:.3} [{:.3},{:.3}] n={n}", c - h, c + h) }
fn pro(k: &str) -> String { std::fs::read_to_string(format!("{}/stubs/pro_ref.txt", env!("CARGO_MANIFEST_DIR"))).ok().and_then(|t| t.lines().find_map(|l| l.strip_prefix(k).map(|v| v.trim().to_string()))).unwrap_or("n/a".into()) }
/// (nash-vs-nash rounds, model-vs-nash rounds) for one world; model is T on even rounds, CT on odd.
fn run(real_w: bool, n: usize, threads: usize) -> (Vec<R>, Vec<(bool, bool)>, Vec<R>) {
    let d = format!("{}/stubs", env!("CARGO_MANIFEST_DIR")); let (nt, nc) = mixes();
    let out: Vec<(R, (bool, bool), R)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads).map(|th| { let (d, nt, nc) = (d.clone(), nt.clone(), nc.clone()); sc.spawn(move || {
            let map = Rc::new(Map::load(&format!("{d}/dust2_grid_full.json")).unwrap()); let cb = Rc::new(Combat::load(&format!("{d}/combat.json")).unwrap());
            let rw: Option<Arc<realworld::RealWorld>> = if real_w { Some(realworld::global()) } else { None };
            let mut s = match &rw { Some(w) => Sim::new_real(map.clone(), cb, 0, w.clone()), None => Sim::new(map.clone(), cb, 0) };
            let pm = PlaceMap::load(&format!("{d}/grid_places.txt"), &map);
            (th..n).step_by(threads).map(|k| {
                let mut st = k as u64 + 77; let sd = MS + k as u64;
                let nn = play(&mut s, &pm, rw.as_deref(), &Ag::St(pick(&nt, rnd(&mut st))), &Ag::St(pick(&nc, rnd(&mut st))), sd);
                let mr = if k % 2 == 0 { play(&mut s, &pm, rw.as_deref(), &Ag::M, &Ag::St(pick(&nc, rnd(&mut st))), sd) }
                        else { play(&mut s, &pm, rw.as_deref(), &Ag::St(pick(&nt, rnd(&mut st))), &Ag::M, sd) };
                let m = if k % 2 == 0 { mr.t_win } else { !mr.t_win };
                (nn, (k % 2 == 0, m), mr) }).collect::<Vec<_>>() }) }).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect() });
    // model-bot rounds: also need mix/ex from the model side, collected below from a model-vs-nash pass
    (out.iter().map(|x| x.0.clone()).collect(), out.iter().map(|x| x.1).collect(), out.iter().map(|x| x.2.clone()).collect())
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(1).and_then(|v| v.parse().ok()).unwrap_or(40); let th: usize = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(2);
    let mut out = format!("{VERSION} rounds={n} threads={th}\n");
    for (name, rw) in [("grid", false), ("real", true)] {
        // the map-geometry world needs files from a game install; skip it when they are absent
        if rw && !std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/valve/de_dust2.nav")).exists() { out += "\n== real ==\nskipped: data/valve/de_dust2.nav not found\n"; continue; }
        let (r, mv, mr) = run(rw, n, th);
        let tw = r.iter().filter(|x| x.t_win).count();
        let pl: Vec<&R> = r.iter().filter(|x| x.planted).collect(); let pw = pl.iter().filter(|x| x.t_win).count();
        let expl = r.iter().filter(|x| x.kind == "explode").count();
        let (at, ac) = pl.iter().filter_map(|x| x.alive_plant).fold((0.0, 0.0), |s, v| (s.0 + v.0 as f64, s.1 + v.1 as f64)); let np = pl.len().max(1) as f64;
        let fc: Vec<f64> = r.iter().filter_map(|x| x.first).map(|t| t as f64 / 16.0).collect(); let fcm = if fc.is_empty() { f64::NAN } else { fc.iter().sum::<f64>() / fc.len() as f64 };
        let mut ex = [(0usize, 0usize); NI]; for x in &mr { for &(i, ok) in &x.ex { ex[i].1 += 1; ex[i].0 += ok as usize; } }
        let mut mx = [0u32; NI]; for x in &mr { for i in 0..NI { mx[i] += x.mix[i]; } } let mz = mx.iter().sum::<u32>().max(1) as f64;
        let mt = mv.iter().filter(|x| x.0).filter(|x| x.1).count() + mv.iter().filter(|x| !x.0).filter(|x| x.1).count();
        out += &format!("\n== {name} ==\nT win (nash vs nash): {}  pro {}\npost-plant T win: {}  pro 0.82\nexplode rate: {}  pro 0.17\nalive at plant T/CT: {:.2}/{:.2}  pro {}\nfirst contact s: {fcm:.1}  pro {}\n", wilson(tw, r.len()), pro("t_win"), wilson(pw, pl.len()), wilson(expl, r.len()), at / np, ac / np, pro("alive_plant"), pro("first_contact"));
        let tv = std::fs::read_to_string(format!("{}/stubs/pro_intent_mix.txt", env!("CARGO_MANIFEST_DIR"))).ok().map(|t| { let p: Vec<f64> = t.split_whitespace().filter_map(|v| v.parse().ok()).collect(); if p.len() < NI { f64::NAN } else { let z: f64 = p.iter().sum(); 0.5 * (0..NI).map(|i| (mx[i] as f64 / mz - p[i] / z).abs()).sum::<f64>() } });
        out += &format!("intent mix (sim, model bots): {:?}\nintent mix TV vs real: {}\n", mx.iter().map(|&v| (v as f64 / mz * 1000.0).round() / 1000.0).collect::<Vec<_>>(), tv.map_or("n/a (stubs/pro_intent_mix.txt missing)".into(), |v| format!("{v:.3}")));
        out += &format!("executor success per intent: {}\nmodel-bot T win vs Nash (model wins as T or CT): {}\n", (0..NI).map(|i| format!("{i}:{}", wilson(ex[i].0, ex[i].1))).collect::<Vec<_>>().join(" "), wilson(mt, mv.len()));
    }
    print!("{out}"); let _ = std::fs::write(format!("{}/../results/scorecard_result.txt", env!("CARGO_MANIFEST_DIR")), &out);
}
