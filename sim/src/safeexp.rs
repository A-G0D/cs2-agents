//! Safe-exploit core shared by bins exploit and probench (moved verbatim from exploit.rs; Opp::Pro added).
use crate::{plans::*, sim::{CT, T}};
pub const EPS: f64 = 0.02;
pub const EPS_CT: f64 = 0.01;
pub const NS: usize = 384; // sighting signature: (A count<=3, B count<=3, any off-site)
pub const MS: u64 = 1_000_000; // matrix seeds
pub const HB: u64 = 7_000_000; // half seeds, disjoint from matrix seeds
pub const ROUNDS: usize = 24;

pub fn fld<'a>(s: &'a str, k: &str) -> &'a str {
    let p = s.find(&format!("{k}: ")).unwrap_or_else(|| panic!("field {k}")) + k.len() + 2;
    s[p..].split(|c: char| c == ',' || c.is_whitespace()).next().unwrap()
}
/// Non-scripted members of a "T mix:" / "CT mix:" line in oracle_policy.txt.
pub fn parse_mix(txt: &str, head: &str) -> Vec<Strat> {
    let line = txt.lines().find(|l| l.starts_with(head)).unwrap_or_else(|| panic!("{head} line"));
    line[head.len()..].split(" + ").filter_map(|m| {
        let m = m.split('*').nth(1)?;
        let f = |k| fld(m, k);
        if m.starts_with("T(TP") { Some(Strat::T(TP { site: f("site").parse().ok()?, n_main: f("n_main").parse().ok()?, start: f("start").parse().ok()?, wait: f("wait").parse().ok()?, fake: f("fake").parse().ok()?, spread: f("spread").parse().ok()? })) }
        else if m.starts_with("C(CP") { Some(Strat::C(CP { a_cnt: f("a_cnt").parse().ok()?, push: f("push") == "true", push_tick: f("push_tick").parse().ok()?, rot_cnt: f("rot_cnt").parse().ok()?, rot_delay: f("rot_delay").parse().ok()?, retake: f("retake").parse().ok()? })) }
        else { None }
    }).collect()
}

pub fn sig(s: &crate::sim::Sim, side: usize) -> usize {
    let (mut a, mut b, mut o) = (0usize, 0usize, 0usize);
    for &(x, y, t) in s.mem[side].iter() {
        if t == 0 { continue; }
        match s.map.idx_of(x, y).map(|c| s.map.site[c]) { Some(1) => a += 1, Some(2) => b += 1, _ => o += 1 }
    }
    let base = ((a.min(3) * 4 + b.min(3)) * 2 + (o > 0) as usize) * 4 + (s.tick as usize / 256).min(3); // + round-end time (push/rotate timing)
    // CT only: plant timing (none / early / late) separates rushes from Default; T signature unchanged
    if side != CT { return base; }
    base + 128 * match s.bomb { crate::sim::Bomb::Planted { at, .. } => 1 + (at.saturating_sub(crate::sim::FUSE_TICKS) >= 600) as usize, _ => 0 }
}

/// Nearest opponent member for plan i given the signature: argmax_j P(sig | i, j).
pub fn infer(conf: &[[f64; NS]], sg: usize) -> usize { (0..conf.len()).max_by(|&a, &b| conf[a][sg].partial_cmp(&conf[b][sg]).unwrap()).unwrap() }
pub fn posterior(alpha: &[f64], counts: &[f64]) -> Vec<f64> { let t: f64 = alpha.iter().zip(counts).map(|(a, c)| a + c).sum(); alpha.iter().zip(counts).map(|(a, c)| (a + c) / t).collect() }
/// Largest w (multiple of 1/20) such that the worst-case one-round loss of (1-w)*nash + w*BR fits inside surplus s. 0 when s <= 0.
pub fn safe_w(m: &[Vec<f64>], x: &[f64], v: f64, s: f64, br: usize) -> f64 {
    if s <= 0.0 { return 0.0; }
    for k in (1..=20).rev() {
        let w = k as f64 / 20.0;
        let worst = (0..m[0].len()).map(|j| (0..m.len()).map(|i| ((1.0 - w) * x[i] + if i == br { w } else { 0.0 }) * m[i][j]).sum::<f64>()).fold(f64::MAX, f64::min);
        if (v - worst).max(0.0) <= s { return w; }
    }
    0.0
}
pub fn draw(p: &[f64], u: f64) -> usize { let mut a = 0.0; for (i, x) in p.iter().enumerate() { a += x; if u < a { return i; } } p.len() - 1 }
pub fn rnd(st: &mut u64) -> f64 { *st = st.wrapping_add(0x9e37_79b9_7f4a_7c15); let mut z = *st; z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9); z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb); ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64 }

/// One side's view: m[my plan][opp plan] = my win rate, conf[my plan][opp plan][sig] sighting counts, my / opp Nash mix, value.
pub struct Side { pub m: Vec<Vec<f64>>, pub conf: Vec<Vec<[f64; NS]>>, pub x: Vec<f64>, pub y: Vec<f64>, pub v: f64 }
#[derive(Clone, Copy)]
pub enum Opp { Fixed(usize), Nash, Adv, Pro(fn(f64, f64) -> Strat) }

/// 24 rounds; returns my wins. exploit=false plays the Nash mix. Same seeds and uniform draws in both modes (paired).
pub fn half(s: &mut crate::sim::Sim, sd: &Side, mine: &[Strat], opp: &[Strat], is_t: bool, exploit: bool, ok: Opp, h: usize) -> f64 {
    let mut rs = 0xc0ffee ^ (h as u64).wrapping_mul(7919);
    let alpha: Vec<f64> = sd.y.iter().map(|y| 2.0 * y + 0.05).collect();
    let mut counts = vec![0.0; opp.len()];
    let (mut surplus, mut wins) = ((if is_t { EPS } else { EPS_CT }) * ROUNDS as f64, 0.0); // risk budget: expected loss vs Nash stays <= EPS*ROUNDS
    let mut picks: Vec<usize> = vec![];
    for r in 0..ROUNDS {
        let (uo, um) = (rnd(&mut rs), rnd(&mut rs));
        let w = if exploit {
            let p = posterior(&alpha, &counts);
            let br = (0..mine.len()).max_by(|&a, &b| { let e = |i: usize| (0..p.len()).map(|j| p[j] * sd.m[i][j]).sum::<f64>(); e(a).partial_cmp(&e(b)).unwrap() }).unwrap();
            Some((safe_w(&sd.m, &sd.x, sd.v, surplus, br), br))
        } else { None };
        let mix: Vec<f64> = match w { Some((w, br)) => (0..mine.len()).map(|i| (1.0 - w) * sd.x[i] + if i == br { w } else { 0.0 }).collect(), None => sd.x.clone() };
        let i = draw(&mix, um);
        let mut ps = None;
        let j = match ok {
            Opp::Pro(f) => { ps = Some(f(uo, rnd(&mut rs))); 0 }
            Opp::Fixed(j) => j,
            Opp::Nash => draw(&sd.y, uo),
            Opp::Adv => if picks.is_empty() { draw(&sd.y, uo) } else {
                let rec = &picks[picks.len().saturating_sub(6)..];
                let e = |j: usize| rec.iter().map(|&i| 1.0 - sd.m[i][j]).sum::<f64>();
                (0..opp.len()).max_by(|&a, &b| e(a).partial_cmp(&e(b)).unwrap()).unwrap()
            },
        };
        picks.push(i);
        let seed = HB + h as u64 * 100 + r as u64;
        let os = ps.unwrap_or(opp[j]);
        let tw = if is_t { rollout(s, &mine[i], &os, seed) } else { rollout(s, &os, &mine[i], seed) };
        let win = if tw == is_t { 1.0 } else { 0.0 };
        wins += win; surplus += win - sd.v;
        counts[infer(&sd.conf[i], sig(s, if is_t { T } else { CT }))] += 1.0;
        if exploit && h == 0 && r == 9 { if let Opp::Fixed(f) = ok { let p = posterior(&alpha, &counts); let t = (0..p.len()).max_by(|&a, &b| p[a].partial_cmp(&p[b]).unwrap()).unwrap(); eprintln!("posterior r10 side={} true={} top={} p={:.2}", if is_t { "T" } else { "CT" }, f, t, p[t]); } }
    }
    wins
}

pub fn ci(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64; let m = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
    (m, 1.96 * sd / n.sqrt())
}
