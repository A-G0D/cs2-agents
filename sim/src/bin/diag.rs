// Sim diagnostics matching scripts/pro_diag.py. usage: diag [rounds_per_pair]
use sim::{combat::Combat, map::Map, policy::*, sim::*};
use std::rc::Rc;
fn main() {
    let n: u32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(300);
    let root = env!("CARGO_MANIFEST_DIR");
    let pick = |f: &str| { let d = format!("{root}/../data/derived/{f}"); if std::path::Path::new(&d).exists() { d } else { format!("{root}/stubs/{f}") } };
    let map = Rc::new(Map::load(&pick("dust2_grid.json")).unwrap());
    let cb = Rc::new(Combat::load(&pick("combat.json")).unwrap());
    let (tc, cc) = (map.t_center, map.ct_center);
    let ax = ((cc.0 - tc.0), (cc.1 - tc.1)); let al = (ax.0 * ax.0 + ax.1 * ax.1);
    let frac = |x: f32, y: f32| ((x - tc.0) * ax.0 + (y - tc.1) * ax.1) / al; // 0 = T spawn, 1 = CT spawn
    let (mut npl, mut nex) = (0u32, 0u32); let (mut tdh, mut tdm, mut cdh, mut cdm, mut dsum, mut dn, mut tplant, mut tend) = (0u32, 0u32, 0u32, 0u32, 0i64, 0u32, 0u32, 0u32); let mut ex = 0; let (mut rounds, mut fk, mut fkt, mut ftimes, mut ffrac) = (0u32, 0u32, 0u32, vec![], vec![]);
    let (mut k30, mut k30t, mut kall, mut kallt) = (0u32, 0u32, 0u32, 0u32);
    let (mut arrw, mut seesum, mut seen) = (0u32, 0u32, 0u32); let (mut fs0, mut fs1) = (0u32, 0u32);
    let (mut agg_r, mut agg_reach, mut agg_tsum, mut agg_c0, mut agg_c1) = (0u32, 0u32, 0u32, 0u32, 0u32);
    let (mut tpos, mut tn, mut cpos, mut cn) = (0.0f32, 0u32, 0.0f32, 0u32);
    for (ci, &cp) in CT_PLANS.iter().enumerate() {
        let mut s = Sim::new(map.clone(), cb.clone(), 31 + ci as u64);
        let mut a = [Action::None; 10];
        for _ in 0..n {
            let mut alive = [true; 10]; let mut first = true; let mut reached = None; let mut t480 = false;
            let mut pa = [false; 10]; let mut dstart = false; let agg = s.ct_agg; let mut pl: Option<(usize, usize, u32)> = None; let mut prev = [Act::Idle; 10]; let (mut rd, mut arr) = ([0u32; 4], [0u32; 10]); let mut tsee = -1i32;
            while !s.done {
                script(&s, Plan::Default, cp, &mut a); s.step(&a, 1);
                if pl.is_some() { for i in 0..10 {
                    if i >= 5 && !dstart && s.p[i].alive && s.p[i].act == Act::Defuse { dstart = true; if let Bomb::Planted { x, y, .. } = s.bomb { tsee = (0..5).filter(|&j| s.p[j].alive && s.los((s.p[j].x, s.p[j].y), (x, y))).count() as i32; } if let Bomb::Planted { at, .. } = s.bomb { dsum += at as i64 - s.tick as i64; dn += 1; } }
                    if pa[i] && !s.p[i].alive { pa[i] = false; let h = prev[i] == Act::Hold; if i < 5 { if h { tdh += 1; rd[0] += 1 } else { tdm += 1; rd[1] += 1 } } else if h { cdh += 1; rd[2] += 1 } else { cdm += 1; rd[3] += 1 } }
                    if i >= 5 && s.p[i].alive && arr[i] == 0 { if let Bomb::Planted { x, y, .. } = s.bomb { if (s.p[i].x - x).powi(2) + (s.p[i].y - y).powi(2) < 400.0 * 400.0 { arr[i] = s.tick } } } } }
                if pl.is_none() { if let Bomb::Planted { .. } = s.bomb { pl = Some((s.alive_count(T), s.alive_count(CT), s.tick)); for i in 0..10 { pa[i] = s.p[i].alive } } }
                if s.tick == 320 { for i in 0..10 { if s.p[i].alive { if i < 5 { tpos += frac(s.p[i].x, s.p[i].y); tn += 1 } else { cpos += frac(s.p[i].x, s.p[i].y); cn += 1 } } } }
                if agg && reached.is_none() && (5..7).any(|i| s.p[i].alive && s.p[i].face.is_finite() && (frac(s.p[i].x, s.p[i].y) - 0.5).abs() < 0.2 && s.tick > 0) { reached = Some(s.tick); }
                for i in 0..10 { if alive[i] && !s.p[i].alive {
                    alive[i] = false; let tk = s.tick;
                    // killer side unknown per-event: infer from victim side
                    let tkill = i >= 5; kall += 1; if tkill { kallt += 1 }
                    if tk < 480 { k30 += 1; if tkill { k30t += 1 } }
                    if first && tk < 200 && ex < 10 { ex += 1; println!("ex vic {} side {} tick {tk} axis {:.2} agg {agg}", i, if i >= 5 { "CT" } else { "T" }, frac(s.p[i].x, s.p[i].y)); }
                    if first { first = false; fk += 1; if tkill { fkt += 1 } ftimes.push(tk as f32 / 16.0); ffrac.push(frac(s.p[i].x, s.p[i].y)); }
                } }
                if s.tick == 480 { t480 = true }
                for i in 0..10 { prev[i] = s.p[i].act }
            }
            if let Some((nt, nc, pt)) = pl { npl += 1; if s.end_kind() == "explode" { nex += 1 } tplant += pl.unwrap().0 as u32; tend += s.alive_count(T) as u32; let a: Vec<u32> = arr[5..].iter().copied().filter(|&x| x > 0).collect(); let w = a.len() >= 2 && a.iter().max().unwrap() - a.iter().min().unwrap() <= 32; if w { arrw += 1 } if tsee >= 0 { seesum += tsee as u32; seen += 1 }
                if npl <= 20 { println!("post-plant: at plant T{nt} CT{nc} tick {pt}; end T{} CT{} tick {} {} | Tdeath hold {} move {} CTdeath hold {} move {} | kills T {} CT {} | CT arrive<=2s {} (n={}) | Ts see bomb at defuse {}", s.alive_count(T), s.alive_count(CT), s.tick, s.end_kind(), rd[0], rd[1], rd[2], rd[3], rd[2] + rd[3], rd[0] + rd[1], w, a.len(), tsee); } }
            let _ = t480; rounds += 1; fs0 += s.fs[0]; fs1 += s.fs[1];
            if agg { agg_r += 1; if let Some(t) = reached { agg_reach += 1; agg_tsum += t; if t < 160 { agg_c0 += 1 } if t < 320 { agg_c1 += 1 } } }
            s.next_round();
        }
    }
    let q = |v: &mut Vec<f32>, p: f32| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v.get(((v.len() as f32 - 1.0) * p) as usize).copied().unwrap_or(f32::NAN) };
    println!("rounds {rounds}  T kill share all {:.3}  first30s {:.3} (n={k30})", kallt as f32 / kall as f32, k30t as f32 / k30.max(1) as f32);
    println!("first kill: T-got {:.3} of {fk}; time q10/25/50/75/90 = {:.1} {:.1} {:.1} {:.1} {:.1}", fkt as f32 / fk as f32, q(&mut ftimes, 0.1), q(&mut ftimes, 0.25), q(&mut ftimes, 0.5), q(&mut ftimes, 0.75), q(&mut ftimes, 0.9));
    println!("first-kill victim position along T->CT axis (0=Tspawn,1=CTspawn) q10/50/90 = {:.2} {:.2} {:.2}", q(&mut ffrac, 0.1), q(&mut ffrac, 0.5), q(&mut ffrac, 0.9));
    println!("holder wins duel {:.3} (fs {fs0}/{fs1}); first-kill-capable duels per round {:.2}", fs0 as f32 / fs1.max(1) as f32, fs1 as f32 / rounds as f32);
    println!("agg rounds {agg_r}/{rounds}; CT0/1 reached mid band {agg_reach}; by 10s {agg_c0}, by 20s {agg_c1}; mean reach tick {:.0}", agg_tsum as f32 / agg_reach.max(1) as f32);
    println!("post-plants {npl}, exploded {nex}; Ts alive plant {:.2} end {:.2}; T deaths holding {tdh} moving {tdm}; CT deaths holding {cdh} moving {cdm}; mean time left at defuse start {:.0} ticks (n={dn})", tplant as f32 / npl.max(1) as f32, tend as f32 / npl.max(1) as f32, dsum as f32 / dn.max(1) as f32);
    println!("post-plant: CT arrive within 2s {arrw}/{npl}; mean Ts seeing bomb at defuse start {:.2} (n={seen})", seesum as f32 / seen.max(1) as f32);
    println!("tick320 mean axis pos: T {:.2}  CT {:.2}", tpos / tn.max(1) as f32, cpos / cn.max(1) as f32);
}
