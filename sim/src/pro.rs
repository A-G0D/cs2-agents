//! Pro-imitation samplers fitted to data/derived/pro_targets.json (scripts/pro_targets.py), mapped to nearest TP / CP vectors.
use crate::plans::*;
const PLANT_A: f64 = 0.573;
// plant-time quantiles (s since freeze end) at p = .1 .25 .5 .75 .9, per site
const QA: [f64; 5] = [45.1, 55.4, 74.0, 91.1, 105.7];
const QB: [f64; 5] = [32.5, 47.5, 71.6, 92.8, 104.5];
const QP: [f64; 5] = [0.1, 0.25, 0.5, 0.75, 0.9];
// CT anchors on A at freeze+20s: P(a_cnt = 0..5), rounded A share of alive CTs
const CT_A: [f64; 6] = [0.0097, 0.0533, 0.3697, 0.4415, 0.1114, 0.0145];
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
// s from execute start to plant; sim ticks are 16/s (ROUND_TICKS=115*16), set by fit_travel so pro-T vs pro-CT matches pro win rate
static TRAVEL: AtomicU64 = AtomicU64::new(0x4034000000000000); // 20.0
pub fn set_travel(t: f64) { TRAVEL.store(t.to_bits(), Relaxed); }
/// Sweep TRAVEL, return (travel, T win rate over `rounds`) closest to the pro T win rate 0.52, and leave it set.
pub fn fit_travel(s: &mut crate::sim::Sim, rounds: usize) -> (f64, f64) {
    let mut best: (f64, f64) = (0.0, 0.0);
    for tr in [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0] {
        set_travel(tr);
        let mut st = 0xfeed_u64;
        let w = (0..rounds).filter(|&r| { let (a, b, c, d) = (crate::safeexp::rnd(&mut st), crate::safeexp::rnd(&mut st), crate::safeexp::rnd(&mut st), crate::safeexp::rnd(&mut st)); rollout(s, &pro_t(a, b), &pro_ct(c, d), 7_000_000 + r as u64) }).count() as f64 / rounds as f64;
        if (w - 0.52).abs() < (best.1 - 0.52).abs() || best.1 == 0.0 { best = (tr, w); }
    }
    set_travel(best.0); best
}

fn interp(q: &[f64; 5], u: f64) -> f64 {
    if u <= QP[0] { return q[0]; }
    for i in 1..5 { if u <= QP[i] { return q[i - 1] + (q[i] - q[i - 1]) * (u - QP[i - 1]) / (QP[i] - QP[i - 1]); } }
    q[4]
}
/// Pro T: site by plant_A, no fakes (98% of plants have no Ts split to the other site), start from plant-time quantiles.
pub fn pro_t(u: f64, v: f64) -> Strat {
    let a = u < PLANT_A;
    let pt = interp(if a { &QA } else { &QB }, v);
    let start = ((pt - f64::from_bits(TRAVEL.load(Relaxed))) * 16.0).clamp(0.0, 1600.0);
    Strat::T(TP::decode(&TP { site: (!a) as u8, n_main: 5, start: start as u32 / 16 * 16, wait: 3, fake: 0, spread: 0.5 }.encode()))
}
/// Pro CT: A anchors drawn from the 20 s setup histogram, hold (pros rarely push), standard rotate.
pub fn pro_ct(u: f64, _v: f64) -> Strat {
    let (mut acc, mut k) = (0.0, 5);
    for (i, p) in CT_A.iter().enumerate() { acc += p; if u < acc { k = i; break; } }
    Strat::C(CP::decode(&CP { a_cnt: k, push: false, push_tick: 0, rot_cnt: 2, rot_delay: 160, retake: 64 }.encode()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn pro_t_site_share() {
        let mut st = 1u64;
        let mut r = || { st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (st >> 11) as f64 / (1u64 << 53) as f64 };
        let a = (0..2000).filter(|_| matches!(pro_t(r(), r()), Strat::T(t) if t.site == 0)).count() as f64 / 2000.0;
        assert!((a - 0.573).abs() < 0.05, "{a}");
    }
    #[test] fn pro_t_vs_ct_band() {
        let stub = env!("CARGO_MANIFEST_DIR");
        let g = format!("{stub}/../data/derived/dust2_grid.json");
        if !std::path::Path::new(&g).exists() { return; } // stubs are not a real map
        let mut s = new_sim(&Paths { grid: g, combat: format!("{stub}/../data/derived/combat.json") });
        let (tr, w) = fit_travel(&mut s, 200);
        assert!((0.45..=0.60).contains(&w), "best travel {tr}s gives T win {w}");
    }
}
