use sim::{combat::Combat, map::Map, policy::*, sim::*};
use std::rc::Rc;

fn mk(seed: u64) -> Sim {
    let d = env!("CARGO_MANIFEST_DIR");
    Sim::new(Rc::new(Map::load(&format!("{d}/stubs/dust2_grid.json")).unwrap()), Rc::new(Combat::load(&format!("{d}/stubs/combat.json")).unwrap()), seed)
}
fn run(s: &mut Sim, t: Plan, c: Plan) {
    let mut a = [Action::None; 10];
    while !s.done { script(s, t, c, &mut a); s.step(&a, 1); assert!(s.tick <= ROUND_TICKS + FUSE_TICKS + 2000); }
}

#[test] fn round_terminates() { for seed in 0..20 { for &t in &T_PLANS { for &c in &CT_PLANS { let mut s = mk(seed); run(&mut s, t, c); assert!(s.winner.is_some()); } } } }

#[test] fn planted_bomb_explodes() {
    let mut s = mk(1);
    for i in 5..10 { s.p[i].alive = false; } // nobody to defuse; keep CT "alive" check off via bomb
    s.p[5].alive = true; s.p[5].x = s.map.ct_center.0; s.p[5].y = s.map.ct_center.1;
    let g = s.map.center(s.map.site_goal[0]);
    s.p[0].x = g.0; s.p[0].y = g.1;
    s.apply(0, Action::Plant);
    for _ in 0..(PLANT_TICKS as u32 + 2) { s.tick1(); }
    assert!(matches!(s.bomb, Bomb::Planted { .. }));
    s.p[5].x = 40.0; s.p[5].y = 40.0;
    let mut n = 0; while !s.done { s.tick1(); n += 1; assert!(n < FUSE_TICKS + 5); }
    assert_eq!(s.winner, Some(T));
}

#[test] fn los_blocked_by_wall_and_smoke() {
    let mut s = mk(2);
    let a = (s.map.cell * 5.5, s.map.cell * 14.5); // west of x=22 wall, y=14 closed
    let b = (s.map.cell * 30.5, s.map.cell * 14.5);
    assert!(!s.map.los(a, b));
    let (c, d) = ((s.map.cell * 25.5, s.map.cell * 14.5), (s.map.cell * 31.5, s.map.cell * 14.5));
    assert!(s.los(c, d));
    s.smokes.push(Smoke { x: s.map.cell * 28.5, y: s.map.cell * 14.5, end: 9999 });
    assert!(!s.los(c, d));
}

#[test] fn deterministic_replay() {
    let (mut a, mut b) = (mk(7), mk(7));
    run(&mut a, Plan::Default, Plan::CtStackA); run(&mut b, Plan::Default, Plan::CtStackA);
    assert_eq!((a.tick, a.winner, a.kills), (b.tick, b.winner, b.kills));
    for i in 0..10 { assert_eq!((a.p[i].x, a.p[i].hp), (b.p[i].x, b.p[i].hp)); }
}

#[test] fn loss_bonus_streak() {
    let mut s = mk(3);
    s.p[5].money = 0; s.finish(T);
    assert_eq!(s.p[5].money, 1400);
    s.next_round(); s.p[5].money = 0; s.finish(T);
    assert_eq!(s.p[5].money, 1900);
}

#[test] fn same_seed_identical_and_winner_varies() {
    let (mut a, mut b) = (mk(11), mk(11));
    run(&mut a, Plan::Default, Plan::CtHold); run(&mut b, Plan::Default, Plan::CtHold);
    assert_eq!((a.tick, a.winner, a.kills), (b.tick, b.winner, b.kills));
    let mut w = [0; 2];
    for seed in 0..200 { let mut s = mk(seed); run(&mut s, Plan::RushA, Plan::CtHold); w[s.winner.unwrap()] += 1; }
    assert!(w[0] > 0 && w[1] > 0, "{w:?}");
}

#[test] fn nan_rejected() {
    assert!(parse_action("hold", &[f32::NAN]).is_err());
    assert!(parse_action("move", &[f32::INFINITY, 1.0, 0.0]).is_err());
    assert!(matches!(parse_action("move", &[1e9, -5.0, 0.0]), Ok(Action::Move { x: 65535, y: 0, .. })));
}

#[test] fn step_after_done_is_inert() {
    let mut s = mk(5); run(&mut s, Plan::Default, Plan::CtHold);
    let (t, k, m) = (s.tick, s.kills, s.p[0].money);
    s.step(&[Action::None; 10], 10);
    assert_eq!((s.tick, s.kills, s.p[0].money), (t, k, m));
}

#[test] fn objective_win_economy() {
    let mut s = mk(3); s.p[5].money = 0; s.p[0].money = 0;
    s.bomb = Bomb::Planted { x: 0.0, y: 0.0, site: 0, at: 99999 };
    s.finish(CT);
    assert_eq!(s.p[5].money, 3500);
    assert_eq!(s.p[0].money, 1400 + 800);
}

use sim::learn::*;
#[test] fn net_gradient_check() {
    let mut rng = Rng::new(5); let net = Net::new(&mut rng);
    let mut x = [0f32; F]; for v in x.iter_mut() { *v = rng.norm(); }
    let a = 3; let mut g = vec![0.0; net.w.len()]; net.backward(&x, a, 1.0, 0.0, &mut g);
    for i in (0..net.w.len()).step_by(7) {
        let (mut p, mut m) = (net.clone(), net.clone()); p.w[i] += 1e-5; m.w[i] -= 1e-5;
        let fd = (p.logp(&x, a) - m.logp(&x, a)) / 2e-5;
        assert!((fd - g[i]).abs() < 1e-6, "param {i}: fd {fd} vs {}", g[i]);
    }
}
#[test] fn league_deterministic() {
    let d = env!("CARGO_MANIFEST_DIR");
    let map = std::rc::Rc::new(Map::load(&format!("{d}/stubs/dust2_grid.json")).unwrap()); let cb = std::rc::Rc::new(Combat::load(&format!("{d}/stubs/combat.json")).unwrap());
    let cfg = Cfg { seed: 3, minutes: 0.0, max_gens: 2, rounds: 10, eval_n: 4, print_every: 1, final_n: 4, ckpt: String::new() };
    let ev = |lg: &League| { let mut e = Env::new(map.clone(), cb.clone(), 7); let r = e.eval(&Ctrl::Net(&lg.t[0].net), &Ctrl::Net(&lg.ct[0].net), 4, 11); (r.0.to_bits(), r.1.map(f64::to_bits), e.how.map(f64::to_bits)) };
    let (la, lb) = (sim::learn::run(map.clone(), cb.clone(), &cfg, true), sim::learn::run(map.clone(), cb.clone(), &cfg, true));
    assert_eq!(la.checksum(), lb.checksum());
    assert_eq!(ev(&la), ev(&lb));
}
#[test] fn net_entropy_gradient_check() {
    let mut rng = Rng::new(6); let net = Net::new(&mut rng);
    let mut x = [0f32; F]; for v in x.iter_mut() { *v = rng.norm(); }
    let ent = |n: &Net| { let (mut h, mut p) = ([0.0; H], [0.0; NA]); n.forward(&x, &mut h, &mut p); -p.iter().map(|&q| q * q.ln()).sum::<f64>() };
    let mut g = vec![0.0; net.w.len()]; net.backward(&x, 2, 0.0, 1.0, &mut g);
    for i in (0..net.w.len()).step_by(7) {
        let (mut p, mut m) = (net.clone(), net.clone()); p.w[i] += 1e-5; m.w[i] -= 1e-5;
        let fd = (ent(&p) - ent(&m)) / 2e-5;
        assert!((fd - g[i]).abs() < 1e-6, "param {i}: fd {fd} vs {}", g[i]);
    }
}
#[test] fn bandit_learns_rewarded_action() {
    let mut rng = Rng::new(8); let mut net = Net::new(&mut rng); let x = [1f32; F];
    let p0 = |n: &Net| { let (mut h, mut p) = ([0.0; H], [0.0; NA]); n.forward(&x, &mut h, &mut p); p[0] / (p[0] + p[1]) };
    let before = p0(&net);
    for _ in 0..200 {
        let mut g = vec![0.0; net.w.len()];
        net.backward(&x, 0, 1.0, 0.0, &mut g); net.backward(&x, 1, -1.0, 0.0, &mut g);
        for (w, d) in net.w.iter_mut().zip(&g) { *w += 0.05 * d; }
    }
    assert!(p0(&net) > 0.95 && p0(&net) > before, "p0 {before} -> {}", p0(&net));
}

#[test]
fn div_reward_favors_target_site() {
    use sim::learn::{div_reward, TARGET};
    for t in TARGET.iter() { let m = (0..4).max_by(|&a, &b| t[a].partial_cmp(&t[b]).unwrap()).unwrap(); assert!(div_reward(t, m) > 0.0); assert!(div_reward(t, (m + 1) % 4) < 0.0); }
}

#[test]
fn warm_start_prefers_plan() {
    let mut rng = Rng::new(3);
    let n = Net::new(&mut rng).warm(12);
    let (mut h, mut p) = ([0.0; H], [0.0; NA]);
    n.forward(&[0.0; F], &mut h, &mut p);
    assert!(p[12] > 0.7, "{}", p[12]);
}

#[test] fn warm_team_matches_scripted_win_rate() {
    let n = Net::new(&mut Rng::new(3)).warm(11); // 11 = T_PLANS[0]
    let (mut wn, mut ws) = (0.0, 0.0); let k = 2000;
    for seed in 0..k {
        let mut r = Rng::new(seed + 1);
        wn += (play(&mut mk(seed), &Ctrl::Net(&n), &Ctrl::Plan(Plan::CtHold), &mut r, None).winner == 0) as u32 as f64;
        ws += (play(&mut mk(seed), &Ctrl::Plan(T_PLANS[0]), &Ctrl::Plan(Plan::CtHold), &mut r, None).winner == 0) as u32 as f64;
    }
    assert!((wn - ws).abs() / (k as f64) <= 0.03, "{wn} vs {ws}");
}

#[test] fn end_kind_labels() {
    // Ts dead, no bomb -> CT wins by t_elim; CTs dead -> T wins by ct_elim
    let mut s = mk(3); for i in 0..5 { s.p[i].alive = false; } s.step(&[Action::None; 10], 1);
    assert_eq!((s.winner, s.end_kind()), (Some(CT), "t_elim"));
    let mut s = mk(3); for i in 5..10 { s.p[i].alive = false; } s.step(&[Action::None; 10], 1);
    assert_eq!((s.winner, s.end_kind()), (Some(T), "ct_elim"));
    // planted and fuse burnt -> explode; planted and CT wins -> defuse; no plant at timeout -> timeout
    let mut s = mk(3); s.bomb = Bomb::Planted { x: 0., y: 0., site: 1, at: 1 }; s.step(&[Action::None; 10], 1);
    assert_eq!((s.winner, s.end_kind()), (Some(T), "explode"));
    let mut s = mk(3); s.bomb = Bomb::Planted { x: 0., y: 0., site: 1, at: 9999 }; s.finish(CT);
    assert_eq!(s.end_kind(), "defuse");
    let mut s = mk(3); s.tick = ROUND_TICKS; s.step(&[Action::None; 10], 1);
    assert_eq!((s.winner, s.end_kind()), (Some(CT), "timeout"));
}

#[test] fn calibrated_defaults_match_pro() {
    let d = env!("CARGO_MANIFEST_DIR");
    let pick = |f: &str| { let p = format!("{d}/../data/derived/{f}"); if std::path::Path::new(&p).exists() { p } else { format!("{d}/stubs/{f}") } };
    let (m, c) = (Rc::new(Map::load(&pick("dust2_grid.json")).unwrap()), Rc::new(Combat::load(&pick("combat.json")).unwrap()));
    let (mut w, mut pl, mut n) = (0.0, 0.0, 0.0);
    for (ti, &t) in T_PLANS.iter().enumerate() { for (ci, &cp) in CT_PLANS.iter().enumerate() {
        let wt = [0.03, 0.053, 0.917][ti]; let mut s = Sim::new(m.clone(), c.clone(), 77 + (ti * 4 + ci) as u64); let mut a = [Action::None; 10];
        for _ in 0..150 {
            while !s.done { script(&s, t, cp, &mut a); s.step(&a, 1); }
            w += wt * (s.winner == Some(T)) as u8 as f64; pl += wt * matches!(s.bomb, Bomb::Planted { .. }) as u8 as f64; n += wt; s.next_round();
        }
    }}
    let (w, pl) = (w / n, pl / n);
    assert!((0.40..=0.58).contains(&w), "t win {w}");
    assert!((pl - 0.527).abs() < 0.1, "plant rate {pl}");
}

#[test] fn ct_weighting_favors_losing_plans() {
    let mut wr = vec![0.5; 3 + 8]; wr[1] = 0.1; wr[0] = 0.9;
    let w = ct_weights(&wr, 8);
    assert!(w[1] > w[0] && w[1] > w[2] && w[1] > 3.0 * w[3], "{w:?}"); // (1-p)^2, scripted boosted
    assert!((pfsp_weight(0.1) / pfsp_weight(0.9) - 0.83f64.powi(0) * (0.81 + 0.02) / (0.01 + 0.02)).abs() < 1e-9);
}
#[test] fn diversity_penalty_hits_copied_plan_only() {
    assert!(plan_penalty(&[0.95, 0.02, 0.01, 0.01, 0.01], 0) > 0.0);
    assert_eq!(plan_penalty(&[0.95, 0.02, 0.01, 0.01, 0.01], 1), 0.0); // other slots untouched
    assert_eq!(plan_penalty(&[0.5, 0.3, 0.1, 0.05, 0.05], 0), 0.0);
    assert_eq!(plan_penalty(&[0.0, 0.0, 0.0, 0.0, 1.0], 4), 0.0); // free play is not a scripted copy
}
#[test] fn exploiters_exist_and_start_from_main() {
    let lg = League::new(3, 8.0);
    assert_eq!((lg.t.len(), lg.ct.len()), (N_T_MAIN + 4, 1 + 3));
    let cfg = Cfg { seed: 3, minutes: 0.0, max_gens: 2, rounds: 4, eval_n: 2, print_every: 9, final_n: 2, ckpt: String::new() };
    let d = env!("CARGO_MANIFEST_DIR");
    let map = std::rc::Rc::new(Map::load(&format!("{d}/stubs/dust2_grid.json")).unwrap()); let cb = std::rc::Rc::new(Combat::load(&format!("{d}/stubs/combat.json")).unwrap());
    let l2 = sim::learn::run(map, cb, &cfg, true); // gen 2 trains + distills exploiters
    assert!(l2.checksum().iter().all(|v| v.is_finite()));
}
