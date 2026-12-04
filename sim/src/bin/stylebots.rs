//! Style bots: each of the 16 test matches x 2 teams becomes a sampler over TP (when T) and CP (when CT) params,
//! built from that team's real par-0 rounds (par = rank(rnd within match) % 2; par-1 is held out for fidelity).
//!
//! MAPPING (data is 64 Hz, sim 16 Hz; times are relative to fend = first movement of the round; team = the 5 pids
//! that were T in the match's first round, so halftime swaps are followed):
//!  T round -> TP:  site   = bombsite class (A/B) of the last A/B place each T visited, majority vote (ties -> A)
//!                  n_main = Ts voting for the majority site (5 if nobody split)
//!                  start  = (first T tick on the BombsiteX place - fitted pro travel)*16, clamp 0..1600, floor to 1 s
//!                  fake   = tick (relative to start) of the last minority-site visit by a splitter, 0 if no split
//!                  wait=3, spread=0.5 fixed (not observable in position data)
//!  CT round -> CP: a_cnt  = CTs standing on an A place 20 s after fend; push = any CT on an OutsideLong/OutsideTunnel/
//!                  TRamp/TSpawn place in the first 12 s, push_tick = its last such tick (sim ticks, clamp 800)
//!                  rot_cnt=2, rot_delay=160, retake=64 fixed (pro_ct defaults; rotations are not observable)
//! Every TP/CP goes through decode(encode()) so the stored style is exactly what the sim can play.
//! Not representable: lane choice (long/short/mid/tunnel), per-player roles, utility. Measured as lane TV below.
use sim::{plans::*, policy::*, pro::*, safeexp::*};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

const HZ: u32 = 64;
type Tr = Vec<(u32, u8, u8)>; // (tick, team byte, place 1-based)

struct Cls { site: Vec<u8>, lane: Vec<u8>, push: Vec<bool>, bs: [u8; 2] }
impl Cls {
    fn new(names: &[String]) -> Cls {
        let idx = |n: &str| names.iter().position(|x| x == n).map(|i| i as u8 + 1).unwrap_or(0);
        Cls {
            site: names.iter().map(|n| match n.as_str() { "ARamp"|"BombsiteA"|"ExtendedA"|"Hole"|"LongA"|"LongDoors"|"OutsideLong"|"Pit"|"ShortStairs"|"UnderA" => 0, "BDoors"|"BombsiteB"|"LowerTunnel"|"OutsideTunnel"|"TunnelStairs"|"UpperTunnel"|"Side" => 1, _ => 2 }).collect(),
            lane: names.iter().map(|n| match n.as_str() { "LongA"|"LongDoors"|"OutsideLong" => 0, "ShortStairs"|"Catwalk" => 1, "Middle"|"MidDoors"|"TopofMid" => 2, "UpperTunnel"|"LowerTunnel"|"OutsideTunnel"|"TunnelStairs" => 3, _ => 4 }).collect(),
            push: names.iter().map(|n| matches!(n.as_str(), "OutsideLong"|"OutsideTunnel"|"TRamp"|"TSpawn")).collect(),
            bs: [idx("BombsiteA"), idx("BombsiteB")],
        }
    }
    fn site(&self, p: u8) -> u8 { if p == 0 { 2 } else { self.site[p as usize - 1] } }
}

/// One T-team round -> (decoded TP, raw entry seconds). None when no T ever stood on the main bombsite place.
fn t_round(c: &Cls, pl: &[&Tr], fend: u32, travel: f64) -> Option<(TP, f64)> {
    let mut last: Vec<(u8, u32)> = vec![]; // per player: (site, tick) of last A/B visit
    for p in pl { if let Some(r) = p.iter().rev().find(|r| c.site(r.2) < 2) { last.push((c.site(r.2), r.0)); } }
    if last.is_empty() { return None; }
    let va = last.iter().filter(|l| l.0 == 0).count(); let main = if va * 2 >= last.len() { 0u8 } else { 1 };
    let nm = last.iter().filter(|l| l.0 == main).count();
    let entry = pl.iter().filter_map(|p| p.iter().find(|r| r.2 == c.bs[main as usize]).map(|r| r.0)).min()?;
    let es = (entry as f64 - fend as f64) / HZ as f64;
    let start = ((es - travel) * 16.0).clamp(0.0, 1600.0) as u32 / 16 * 16;
    let split = nm < last.len();
    let fake = if split { let e = last.iter().filter(|l| l.0 != main).map(|l| l.1).max().unwrap(); (((e as i64 - fend as i64) / 4 - start as i64).clamp(0, 1600) as u32) / 16 * 16 } else { 0 };
    let tp = TP { site: main, n_main: if split { nm.max(1) } else { 5 }, start, wait: 3, fake, spread: 0.5 };
    Some((TP::decode(&tp.encode()), es))
}
fn c_round(c: &Cls, pl: &[&Tr], fend: u32) -> CP {
    let t20 = fend + 20 * HZ;
    let a_cnt = pl.iter().filter(|p| p.binary_search_by_key(&t20, |r| r.0).map_or(false, |i| c.site(p[i].2) == 0)).count();
    let pt = pl.iter().flat_map(|p| p.iter()).filter(|r| r.0 >= fend && r.0 < fend + 12 * HZ && r.2 > 0 && c.push[r.2 as usize - 1]).map(|r| r.0).max();
    let push_tick = pt.map_or(0, |t| ((t - fend) / 4).min(800) / 16 * 16);
    CP::decode(&CP { a_cnt, push: pt.is_some(), push_tick, rot_cnt: 2, rot_delay: 160, retake: 64 }.encode())
}
fn lanes(c: &Cls, pl: &[&Tr]) -> [f64; 4] {
    let mut l = [0.0; 4];
    for p in pl { if let Some(r) = p.iter().find(|r| r.2 > 0 && c.lane[r.2 as usize - 1] < 4) { l[c.lane[r.2 as usize - 1] as usize] += 1.0; } }
    l
}

struct R { par: usize, tside: bool, tp: Option<(TP, f64)>, lanes: [f64; 4], cp: Option<CP> }
fn load_match(bin: &str, pl: &str, c: &Cls, travel: f64) -> [Vec<R>; 2] {
    let b = std::fs::read(bin).unwrap(); let q = std::fs::read(pl).unwrap(); assert_eq!(q.len(), b.len() / 52 * 2);
    let f = |c: &[u8], o: usize| f32::from_le_bytes(c[o..o + 4].try_into().unwrap()) as f64;
    // (tick, pid, rnd, x, y, team, place), sorted by (pid, tick) in the file
    let rows: Vec<(u32, u8, u8, f64, f64, u8, u8)> = b.chunks_exact(52).enumerate().map(|(i, c)| (u32::from_le_bytes(c[0..4].try_into().unwrap()), c[4], c[5], f(c, 12), f(c, 16), q[2 * i], q[2 * i + 1])).collect();
    let ranks: BTreeSet<u8> = rows.iter().map(|r| r.2).collect();
    let mut fend: BTreeMap<u8, u32> = BTreeMap::new();
    for k in 2..rows.len() { let (a, b) = (&rows[k - 1], &rows[k]);
        if a.1 == b.1 && a.2 == b.2 && b.0 == a.0 + 1 && rows[k - 2].1 == a.1 && rows[k - 2].2 == a.2 && (b.3 - a.3).hypot(b.4 - a.4) > 0.5 { let e = fend.entry(b.2).or_insert(b.0); *e = (*e).min(b.0); } }
    let mut by: BTreeMap<u8, BTreeMap<u8, Tr>> = BTreeMap::new();
    for r in &rows { by.entry(r.2).or_default().entry(r.1).or_default().push((r.0, r.5, r.6)); }
    let first = *ranks.iter().next().unwrap();
    let t0: BTreeSet<u8> = by[&first].iter().filter(|(_, v)| v[0].1 == 2).map(|(p, _)| *p).collect();
    let mut out = [vec![], vec![]];
    for (ri, rnd) in ranks.iter().enumerate() {
        let Some(&fe) = fend.get(rnd) else { continue };
        for team in 0..2 {
            let pl: Vec<&Tr> = by[rnd].iter().filter(|(p, _)| t0.contains(p) == (team == 0)).map(|(_, v)| v).filter(|v| v.iter().any(|r| r.0 == fe)).collect();
            if pl.is_empty() { continue; }
            let tside = pl[0][0].1 == 2;
            out[team].push(R { par: ri % 2, tside, tp: if tside { t_round(c, &pl, fe, travel) } else { None }, lanes: if tside { lanes(c, &pl) } else { [0.0; 4] }, cp: if tside { None } else { Some(c_round(c, &pl, fe)) } });
        }
    }
    out
}

fn tv(a: &[f64], b: &[f64]) -> f64 { let (sa, sb) = (a.iter().sum::<f64>().max(1e-9), b.iter().sum::<f64>().max(1e-9)); a.iter().zip(b).map(|(x, y)| (x / sa - y / sb).abs()).sum::<f64>() / 2.0 }
fn qs(mut v: Vec<f64>) -> [f64; 5] { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); let n = v.len(); [0.1, 0.25, 0.5, 0.75, 0.9].map(|p| v[((p * n as f64) as usize).min(n - 1)]) }
fn mean(v: &[f64]) -> f64 { v.iter().sum::<f64>() / v.len().max(1) as f64 }

#[derive(Default, Clone)]
struct Style { tps: Vec<(TP, f64)>, cps: Vec<CP>, lanes: [f64; 4], t_total: usize, t_bad: usize }

/// (|dpA|, timing mean-abs-quantile-diff s, lane TV, a_cnt TV, push-rate diff) of style `s` against held-out rounds `h`.
fn fidelity(s: &Style, h: &Style, travel: f64, raw0: &[f64]) -> [f64; 6] {
    let pa = |v: &[(TP, f64)]| mean(&v.iter().map(|x| (x.0.site == 0) as u8 as f64).collect::<Vec<_>>());
    let mapped: Vec<f64> = s.tps.iter().map(|x| x.0.start as f64 / 16.0 + travel).collect();
    let real: Vec<f64> = h.tps.iter().map(|x| x.1).collect();
    let (nan, mut r) = (f64::NAN, [f64::NAN; 6]);
    if !s.tps.is_empty() && !h.tps.is_empty() {
        r[0] = (pa(&s.tps) - pa(&h.tps)).abs();
        let (qm, qr, q0) = (qs(mapped), qs(real.clone()), qs(raw0.to_vec()));
        r[1] = mean(&qm.iter().zip(&qr).map(|(a, b)| (a - b).abs()).collect::<Vec<_>>());
        r[5] = mean(&q0.iter().zip(&qr).map(|(a, b)| (a - b).abs()).collect::<Vec<_>>()); // unmapped par-0 vs par-1: the floor
        r[2] = tv(&s.lanes, &h.lanes);
    }
    if !s.cps.is_empty() && !h.cps.is_empty() {
        let hist = |v: &[CP]| { let mut a = [0.0; 6]; for c in v { a[c.a_cnt] += 1.0; } a };
        r[3] = tv(&hist(&s.cps), &hist(&h.cps));
        r[4] = (mean(&s.cps.iter().map(|c| c.push as u8 as f64).collect::<Vec<_>>()) - mean(&h.cps.iter().map(|c| c.push as u8 as f64).collect::<Vec<_>>())).abs();
    }
    let _ = nan; r
}

fn nash_mix(txt: &str, head: &str) -> Vec<(Strat, f64)> {
    let line = txt.lines().find(|l| l.starts_with(head)).expect("mix line");
    let mut ps = parse_mix(txt, head).into_iter();
    line[head.len()..].split(" + ").filter_map(|m| {
        let (w, s) = m.split_once('*')?; let w: f64 = w.trim().parse().ok()?;
        if let Some(n) = s.trim().strip_prefix("Scr(") { let n = n.trim_end_matches(')'); T_PLANS.iter().chain(CT_PLANS.iter()).find(|p| format!("{p:?}") == n).map(|&p| (Strat::Scr(p), w)) } else { Some((ps.next()?, w)) }
    }).collect()
}

fn describe(label: &str, s: &Style, travel: f64) -> String {
    let n = s.tps.len().max(1) as f64;
    let pa = s.tps.iter().filter(|x| x.0.site == 0).count() as f64 / n;
    let split = s.tps.iter().filter(|x| x.0.n_main < 5).count() as f64 / n;
    let st = mean(&s.tps.iter().map(|x| x.0.start as f64 / 16.0 + travel).collect::<Vec<_>>());
    let ac = mean(&s.cps.iter().map(|c| c.a_cnt as f64).collect::<Vec<_>>());
    let pu = mean(&s.cps.iter().map(|c| c.push as u8 as f64).collect::<Vec<_>>());
    format!("{label}: T hits A {:.0}% of rounds, {:.0}% send a decoy group to the other site, reaches the bombsite at {:.0}s | CT puts {:.1} players on A at 20s, pushes forward in {:.0}% of rounds", 100.0 * pa, 100.0 * split, st, ac, 100.0 * pu)
}

fn main() {
    let out = String::from("stylebots_result.txt");
    let a: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: f64| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d);
    let dir = a.get(1).filter(|x| !x.starts_with("--")).cloned().unwrap_or("data/mv_all".into());
    let (threads, n) = (get("--threads", 4.0) as usize, get("--n", 2000.0) as usize);
    let stub = env!("CARGO_MANIFEST_DIR");
    let pick = |f: &str| { let d = format!("{stub}/../data/derived/{f}"); if std::path::Path::new(&d).exists() { d } else { format!("{stub}/stubs/{f}") } };
    let paths = Paths { grid: pick("dust2_grid.json"), combat: pick("combat.json") };
    let t0 = Instant::now();
    let txt = ["oracle_policy.txt".to_string(), format!("{stub}/../weights/oracle_policy.txt")].iter().find_map(|p| std::fs::read_to_string(p).ok()).expect("oracle_policy.txt");
    let (tn, cn) = (nash_mix(&txt, "T mix:"), nash_mix(&txt, "CT mix:"));
    let (travel, fw) = fit_travel(&mut new_sim(&paths), 200);
    let names: Vec<String> = std::fs::read_to_string(format!("{dir}/places.txt")).unwrap().lines().map(String::from).collect();
    let cls = Cls::new(&names);
    let mut ms: Vec<String> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.unwrap().file_name().to_str()?.strip_suffix(".bin").map(String::from)).collect(); ms.sort();
    // styles[i] = (label, par-0 style, par-1 held-out style, raw par-0 entry seconds)
    let mut teams: Vec<(String, Style, Style, Vec<f64>)> = vec![];
    for m in ms.iter().enumerate().filter(|(i, _)| i % 4 == 3).map(|x| x.1) {
        let rs = load_match(&format!("{dir}/{m}.bin"), &format!("{dir}/{m}.pl"), &cls, travel);
        for (k, rds) in rs.iter().enumerate() {
            let (mut s, mut h, mut raw) = (Style::default(), Style::default(), vec![]);
            for r in rds {
                let t = if r.par == 0 { &mut s } else { &mut h };
                if r.tside { t.t_total += 1; match r.tp { Some(x) => { t.tps.push(x); if r.par == 0 { raw.push(x.1); } for (a, b) in t.lanes.iter_mut().zip(r.lanes) { *a += b; } } None => t.t_bad += 1 } }
                if let Some(cp) = r.cp { t.cps.push(cp); }
            }
            teams.push((format!("{}#{k}", &m[..m.len().min(12)]), s, h, raw));
        }
    }
    let nt = teams.len();
    let mut lines = vec![format!("stylebots: {nt} team-styles from {} test matches, fitted travel {travel}s (200-round T win {fw:.3}), {n} rounds per cell, 95% CI", nt / 2)];
    let (tt, tb): (usize, usize) = teams.iter().fold((0, 0), |a, t| (a.0 + t.1.t_total + t.2.t_total, a.1 + t.1.t_bad + t.2.t_bad));
    let lossy_start: f64 = mean(&teams.iter().flat_map(|t| t.1.tps.iter().map(|x| (x.0.start as f64 / 16.0 + travel - x.1).max(-9.0).abs().min(30.0))).collect::<Vec<_>>());
    let fk = mean(&teams.iter().flat_map(|t| t.1.tps.iter().map(|x| (x.0.n_main < 5) as u8 as f64)).collect::<Vec<_>>());
    lines.push(format!("MAPPING LOSS: {tb}/{tt} T rounds ({:.1}%) had no T on a bombsite place (dropped); mean |decoded entry - real entry| {lossy_start:.1}s (1 s floor + clip at start=0); {:.1}% of kept rounds split Ts across sites; lane choice, wait, spread, rot_*, retake not represented", 100.0 * tb as f64 / tt.max(1) as f64, 100.0 * fk));
    // fidelity vs control (control = same side's held-out rounds of a team from another match)
    let mut fr: Vec<[f64; 6]> = vec![]; let mut fc: Vec<[f64; 6]> = vec![];
    for (i, t) in teams.iter().enumerate() { fr.push(fidelity(&t.1, &t.2, travel, &t.3)); fc.push(fidelity(&t.1, &teams[(i + 2) % nt].2, travel, &t.3)); }
    let col = |v: &[[f64; 6]], j: usize| mean(&v.iter().map(|x| x[j]).filter(|x| x.is_finite()).collect::<Vec<_>>());
    lines.push("FIDELITY (mean over teams; lower = closer to the team's own held-out par-1 rounds)   own   control(other match)".into());
    for (j, nm) in ["site-choice |P(A) diff|", "timing: mean |quantile diff| s (mapped)", "lane split TV (raw par-0 vs par-1, not in TP)", "CT a_cnt TV", "CT push-rate diff", "timing floor: raw par-0 vs par-1 s"].iter().enumerate() {
        lines.push(format!("  {nm:48} {:6.3} {:6.3}", col(&fr, j), col(&fc, j)));
    }
    // strength: tasks = team x side x opp; team index nt = pro-imitation baseline
    let tasks: Vec<(usize, bool, bool)> = (0..=nt).flat_map(|t| [(t, true, true), (t, true, false), (t, false, true), (t, false, false)]).collect(); // (team, me is T, opp is pro)
    let res: Vec<Vec<f64>> = par_map(&paths, threads, tasks.len(), &|s, ti| {
        let (tm, tside, pro) = tasks[ti];
        (0..n).map(|r| {
            let mut st = 0xabc0_0000u64 ^ ((ti * 1_000_003 + r) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let (u1, u2, u3, u4) = (rnd(&mut st), rnd(&mut st), rnd(&mut st), rnd(&mut st));
            let me = if tm == nt { if tside { pro_t(u1, u2) } else { pro_ct(u1, u2) } } else if tside { let v = &teams[tm].1.tps; v.get((u1 * v.len() as f64) as usize).map_or_else(|| pro_t(u1, u2), |x| Strat::T(x.0)) } else { let v = &teams[tm].1.cps; v.get((u1 * v.len() as f64) as usize).map_or_else(|| pro_ct(u1, u2), |x| Strat::C(*x)) };
            let opp = if pro { if tside { pro_ct(u3, u4) } else { pro_t(u3, u4) } } else { let m = if tside { &cn } else { &tn }; let tot: f64 = m.iter().map(|x| x.1).sum(); let mut acc = 0.0; let mut o = m[m.len() - 1].0; for (s2, w) in m { acc += w / tot; if u3 < acc { o = *s2; break; } } o };
            let seed = HB + 20_000_000 + (ti * n + r) as u64;
            if tside { rollout(s, &me, &opp, seed) as u8 as f64 } else { !rollout(s, &opp, &me, seed) as u8 as f64 }
        }).collect()
    });
    let cell = |ti: usize| { let c = ci(&res[ti].iter().map(|x| 100.0 * x).collect::<Vec<_>>()); c };
    let mut rank: Vec<(usize, f64)> = (0..=nt).map(|t| (t, (0..4).map(|j| cell(t * 4 + j).0).sum::<f64>() / 4.0)).collect();
    rank.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    lines.push("STRENGTH win% (team's own side win rate). cols: T vs pro-CT | T vs Nash-CT | CT vs pro-T | CT vs Nash-T | mean".into());
    for (t, m) in &rank {
        let nm = if *t == nt { "BASELINE pro-imitation".to_string() } else { teams[*t].0.clone() };
        let c = |j: usize| { let x = cell(t * 4 + j); format!("{:5.1}+-{:.1}", x.0, x.1) };
        lines.push(format!("  {nm:26} {} {} {} {} | {m:5.1}", c(0), c(1), c(2), c(3)));
    }
    let styled: Vec<&(usize, f64)> = rank.iter().filter(|x| x.0 != nt).collect();
    let (best, worst) = (styled[0].0, styled[styled.len() - 1].0);
    lines.push(format!("STRONGEST {} ({:.1}%), WEAKEST {} ({:.1}%)", teams[best].0, styled[0].1, teams[worst].0, styled[styled.len() - 1].1));
    lines.push(describe("  strongest", &teams[best].1, travel)); lines.push(describe("  weakest  ", &teams[worst].1, travel));
    lines.push(format!("total t={:.0}s", t0.elapsed().as_secs_f64()));
    let txt = lines.join("\n"); println!("{txt}"); std::fs::write(&out, txt + "\n").ok();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn synthetic_t_round_maps_to_tp() {
        let names: Vec<String> = ["BombsiteA", "BombsiteB", "TSpawn"].iter().map(|s| s.to_string()).collect();
        let c = Cls::new(&names);
        // 5 Ts: spawn until fend+10 s, all on BombsiteB from fend+40 s
        let p: Tr = (0..60 * HZ).map(|k| (1000 + k, 2u8, if k < 40 * HZ { 3u8 } else { 2 })).collect();
        let pl: Vec<&Tr> = vec![&p; 5];
        let (tp, es) = t_round(&c, &pl, 1000, 20.0).unwrap();
        assert_eq!((tp.site, tp.n_main, tp.start, tp.fake), (1, 5, 320, 0)); // (40-20)s*16 = 320
        assert!((es - 40.0).abs() < 1e-9);
    }
}
