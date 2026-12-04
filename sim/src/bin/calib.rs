// usage: calib [report|fit] [n_per_pair] ; compares sim round stats with data/derived/pro_targets.json
use sim::{combat::Combat, map::Map, policy::*, sim::*};
use std::rc::Rc;

const KEYS: [&str; 14] = ["t_win", "plant_rate", "plant_A", "median_dur", "median_first_kill", "kills_per_round", "first_kill_T", "postplant_t_win",
    "win_t_elim", "win_explode", "win_ct_elim", "win_defuse", "win_timeout", "t_win_full"];
// weights of T plans (rush_a, rush_b, default) inferred from early-plant share in pro data
const MIX: [f64; 3] = [0.03, 0.053, 0.917];

struct Rec { w: f64, tw: bool, planted: bool, a: bool, dur: f64, fk: f64, kills: f64, fkt: Option<bool>, ty: usize, ta: f64, ca: f64, nt: bool }

fn eval(map: &Rc<Map>, cb: &Rc<Combat>, tune: Tune, n: u32, seed: u64) -> Vec<f64> {
    let mut recs = vec![]; let mut acts = [Action::None; 10];
    for (ti, &tp) in T_PLANS.iter().enumerate() { for (ci, &cp) in CT_PLANS.iter().enumerate() {
        let mut s = Sim::new(map.clone(), cb.clone(), seed + (ti * 4 + ci) as u64); s.tune = tune;
        let w = MIX[ti] / (4.0 * n as f64);
        for _ in 0..n {
            let (mut fk, mut fkt, mut k0) = (f64::NAN, None, 0); let mut pa: Option<(usize, usize)> = None;
            while !s.done {
                script(&s, tp, cp, &mut acts); s.step(&acts, 1);
                if pa.is_none() && matches!(s.bomb, Bomb::Planted { .. }) { pa = Some((s.alive_count(T), s.alive_count(CT))); }
                let k = s.kills[0] + s.kills[1];
                if k0 == 0 && k > 0 { k0 = k; fk = s.tick as f64 / 16.0; fkt = Some(s.kills[0] > 0); }
            }
            let tw = s.winner == Some(T);
            let (planted, a) = match s.bomb { Bomb::Planted { site, .. } => (true, site == 1), _ => (false, false) };
            let ty = match s.end_kind() { "t_elim" => 0, "explode" => 1, "ct_elim" => 2, "defuse" => 3, _ => 4 };
            recs.push(Rec { w, tw, planted, a, dur: s.tick as f64 / 16.0, fk, kills: (s.kills[0] + s.kills[1]) as f64, fkt, ty, ta: pa.map_or(f64::NAN, |x| x.0 as f64), ca: pa.map_or(f64::NAN, |x| x.1 as f64), nt: ty == 1 && s.alive_count(CT) > 0 });
            s.next_round();
        }
    }}
    let mean = |f: &dyn Fn(&Rec) -> Option<f64>| { let (mut a, mut b) = (0.0, 0.0); for r in &recs { if let Some(v) = f(r) { a += v * r.w; b += r.w; } } a / b.max(1e-12) };
    let med = |f: &dyn Fn(&Rec) -> f64| { let mut v: Vec<(f64, f64)> = recs.iter().map(|r| (f(r), r.w)).filter(|x| !x.0.is_nan()).collect();
        v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap()); let h = v.iter().map(|x| x.1).sum::<f64>() / 2.0; let mut c = 0.0;
        for x in &v { c += x.1; if c >= h { return x.0; } } 0.0 };
    // extra post-plant metrics (same defs as pro_targets.py): alive at plant, T win / CT-no-touch by alive diff
    let pp: Vec<&Rec> = recs.iter().filter(|r| r.planted).collect(); let pw: f64 = pp.iter().map(|r| r.w).sum();
    let wm = |f: &dyn Fn(&Rec) -> f64| pp.iter().map(|r| f(r) * r.w).sum::<f64>() / pw;
    if n >= 1000 { println!("alive_T_plant {:.3} alive_CT_plant {:.3} ct_no_touch {:.3}", wm(&|r| r.ta), wm(&|r| r.ca), wm(&|r| r.nt as u8 as f64));
    for d in -3i32..=3 { let g: Vec<&&Rec> = pp.iter().filter(|r| (r.ta as i32 - r.ca as i32).clamp(-3, 3) == d).collect(); let gw: f64 = g.iter().map(|r| r.w).sum();
        if gw > 0.0 { println!("diff {d:>2} share {:.3} t_win {:.3} no_touch {:.3}", gw / pw, g.iter().map(|r| r.tw as u8 as f64 * r.w).sum::<f64>() / gw, g.iter().map(|r| r.nt as u8 as f64 * r.w).sum::<f64>() / gw); } } }
    let b = |x: bool| Some(x as u8 as f64);
    vec![mean(&|r| b(r.tw)), mean(&|r| b(r.planted)), mean(&|r| if r.planted { b(r.a) } else { None }), med(&|r| r.dur), med(&|r| r.fk),
        mean(&|r| Some(r.kills)), mean(&|r| r.fkt.and_then(|x| b(x))), mean(&|r| if r.planted { b(r.tw) } else { None }),
        mean(&|r| b(r.ty == 0)), mean(&|r| b(r.ty == 1)), mean(&|r| b(r.ty == 2)), mean(&|r| b(r.ty == 3)), mean(&|r| b(r.ty == 4)), mean(&|r| b(r.tw))]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a.get(1).map(|s| s.as_str()).unwrap_or("report");
    let n: u32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(2000);
    let root = env!("CARGO_MANIFEST_DIR");
    let pick = |f: &str| { let d = format!("{root}/../data/derived/{f}"); if std::path::Path::new(&d).exists() { d } else { format!("{root}/stubs/{f}") } };
    let map = Rc::new(Map::load(&pick("dust2_grid.json")).expect("grid"));
    let cb = Rc::new(Combat::load(&pick("combat.json")).expect("combat"));
    let tj = sim::json::parse(&std::fs::read_to_string(format!("{root}/../data/derived/pro_targets.json")).expect("pro_targets.json")).expect("json");
    let tgt: Vec<(f64, f64)> = KEYS.iter().map(|k| (tj.get(k).get("v").f(), tj.get(k).get("se").f().max(0.005))).collect();
    // t_win_full is not simulated separately: compared to overall sim T win as a sanity row, excluded from the loss
    let loss = |m: &[f64]| -> f64 { (0..KEYS.len() - 1).map(|i| ((m[i] - tgt[i].0) / tgt[i].1).powi(2)).sum() };
    let show = |t: &Tune, m: &[f64]| {
        println!("{:<20}{:>9}{:>9}", "metric", "pro", "sim");
        for i in 0..KEYS.len() { println!("{:<20}{:>9.3}{:>9.3}", KEYS[i], tgt[i].0, m[i]); }
        println!("loss {:.1}\n{:?}", loss(m), t);
    };
    let mut t = Tune::default();
    if mode == "fit" {
        let fast = (n / 8).max(100);
        let mut best = loss(&eval(&map, &cb, t, fast, 5000));
        // coordinate descent, multiplicative steps, fixed seeds (common random numbers)
        let mut step = 0.3f32;
        for _pass in 0..4 {
            for p in 0..11 {
                for dir in [1.0 + step, 1.0 / (1.0 + step)] {
                    let mut c = t;
                    match p { 0 => c.react_sig *= dir, 1 => c.hold_pen *= dir, 2 => c.fire_mul *= dir, 3 => c.run_mul = (c.run_mul * dir).clamp(0.6, 1.2),
                        4 => c.plant_ticks = ((c.plant_ticks as f32 * dir) as u16).clamp(40, 100), 5 => c.rot_delay = ((c.rot_delay as f32 * dir) as u32).clamp(16, 200), 6 => c.defuse_mul = (c.defuse_mul * dir).clamp(0.7, 1.5), 7 => c.agg_p = (c.agg_p * dir).clamp(0.05, 0.9), 8 => c.commit = ((c.commit as f32 * dir) as u32).clamp(500, 1400), 9 => c.ct_sig *= dir, _ => c.ct_edge = (c.ct_edge * dir).min(0.5) } // c.commit = ((c.commit as f32 * dir) as u32).clamp(500, 1400) }
                    let l = loss(&eval(&map, &cb, c, fast, 5000));
                    if l < best { best = l; t = c; println!("pass {_pass} p{p} loss {best:.1} {t:?}"); break; }
                }
            }
            step *= 0.6;
        }
    }
    let m = eval(&map, &cb, t, n, 9000);
    show(&t, &m);
}
