use counterslap_core::bot::Bot;
use counterslap_core::game::*;
use counterslap_core::init_bytes;
use sim::duel::{HB, NJ, NOWN};

fn table_v(ver: usize, hb: usize, fill: impl Fn(usize) -> (u8, u8)) -> Vec<u8> {
    let mut v = vec![];
    for d in 0..3 {
        v.extend_from_slice(b"CSLP");
        for x in [ver, hb, NOWN, d, NJ] { v.extend_from_slice(&(x as u32).to_le_bytes()); }
        for i in 0..NJ { let (a, b) = fill(i); v.push(a); v.push(b); if ver == 2 { v.push(255); v.push(0); } }
    }
    v
}
fn table(hb: usize, fill: impl Fn(usize) -> (u8, u8)) -> Vec<u8> { table_v(2, hb, fill) }
fn stub() -> Policy { Policy::new(table(HB, |_| (109, 1))).ok().unwrap() } // stand and fire everywhere
fn real() -> Policy { let p = std::env::var("CS_POLICY").expect("CS_POLICY is unset: point it at the v2 policy.bin"); Policy::new(std::fs::read(p).unwrap()).ok().expect("policy header") }
fn live(seed: u32, pol: Option<Policy>) -> Game { let mut g = Game::new(seed, pol); g.freeze = 0; g.pause = 0; g.new_round(); g }

#[test]
fn t1_hit_rate() {
    let p = Params::load().unwrap();
    for dist in [300.0f32, 900.0, 2000.0] {
        let mut g = live(7, Some(stub())); g.bots = [None, None];
        g.e[0].x = 100.0; g.e[0].y = 1325.0; g.e[0].yaw = 0.0; g.e[1].x = 100.0 + dist; g.e[1].y = 1325.0;
        let (mut shots, mut hits, mut t) = (0u32, 0u32, 0u32);
        while shots < 20000 {
            t += 1; let rd = g.rounds_done; g.e[1].hp = 100.0; g.e[0].ammo = MAG; g.e[0].x = 100.0; g.e[0].y = 1325.0; g.e[1].x = 100.0 + dist; g.e[1].y = 1325.0;
            let fire = t % 20 == 0;
            g.tick(Input { mx: 0.0, my: 0.0, aim: 0.0, btn: fire as u32 });
            if fire { shots += 1; if g.rounds_done != rd || g.e[1].hp < 100.0 { hits += 1; } }
        }
        let want = p.m.hit_p(0, dist as f64, 0.0, false, 0.0, false, 0); let got = hits as f64 / shots as f64;
        println!("T1 dist {} got {:.4} want {:.4}", dist, got, want);
        assert!((got - want).abs() < 0.01);
    }
}

#[test]
fn t2_stop_start() {
    let mut g = live(3, Some(stub())); g.bots = [None, None];
    g.e[0].x = 100.0; g.e[0].y = 1325.0; g.e[0].vx = 200.0;
    let mut n = 0; while g.e[0].speed() > 40.0 { g.tick(Input::default()); n += 1; }
    let stop = n as f64 / 64.0;
    g.e[0].vx = 20.0; g.e[0].x = 100.0; n = 0;
    while g.e[0].speed() < 200.0 { g.tick(Input { mx: 1.0, my: 0.0, aim: 0.0, btn: 0 }); n += 1; }
    let start = n as f64 / 64.0;
    println!("T2 stop {:.4} (K2 0.125) start {:.4} (K2 0.3906)", stop, start);
    assert!((stop / 0.125 - 1.0).abs() < 0.10 && (start / 0.390625 - 1.0).abs() < 0.10);
}

#[test]
fn t5_no_clipping() {
    for mode in 0..2 {
        let mut g = live(11 + mode, Some(stub())); if mode == 1 { g.bots[0] = Some(Bot::new(5)); }
        let mut r = counterslap_core_rng(9);
        let mut inp = Input::default(); let mut t = 0u32;
        while g.rounds_done < 100 && t < 64 * 3600 {
            t += 1; if t % 16 == 0 { inp = Input { mx: r() * 2.0 - 1.0, my: r() * 2.0 - 1.0, aim: r() * 6.28, btn: (r() * 4.0) as u32 & 1 }; }
            g.tick(inp);
            for e in &g.e { assert!(g.map.clear(e.x, e.y, R - 0.5), "entity inside wall at tick {} ({}, {})", t, e.x, e.y); }
        }
        println!("T5 mode {} rounds {}", mode, g.rounds_done);
        assert!(g.rounds_done >= 100);
    }
}
fn counterslap_core_rng(s: u64) -> impl FnMut() -> f32 { let mut r = sim::sim::Rng::new(s); move || r.f() }

#[test]
fn t6_hb_mismatch() {
    assert!(init_bytes(1, &table(HB + 1, |_| (0, 0))) < 0);
    assert!(init_bytes(1, &table(HB, |_| (0, 0))) == 0);
    assert!(init_bytes(1, &table_v(1, HB, |_| (0, 0))) < 0); // v1 table, 2-byte rows
    let mut t = table(HB, |_| (0, 0)); t.pop(); assert!(init_bytes(1, &t) < 0); // wrong size
    t.extend_from_slice(&[0, 0]); assert!(init_bytes(1, &t) < 0);
}

fn share(g: &Game, who: usize) -> f64 { g.score[who] as f64 / (g.score[0] + g.score[1]).max(1) as f64 }

type Stat = (u32, u32, Vec<String>); // sentinel-lookup counters: decisions, sentinel hits, first offenders
fn stat(g: &Game) -> Stat { let p = g.pol.as_ref().unwrap(); (p.looks.get(), p.misses.get(), p.first.borrow().clone()) }
fn run_t3(pol: Policy) -> (f64, Stat) {
    let mut g = live(21, Some(pol)); g.bots[0] = Some(Bot::new(33));
    while g.rounds_done < 2000 { g.tick(Input::default()); }
    let s = share(&g, 0); println!("T3 share {:.4} wins {:?} draws {}", s, g.score, g.draws); (s, stat(&g))
}
#[test]
#[ignore = "needs CS_POLICY"]
fn t3_bot_v_bot() {
    let pol = real();
    assert!((run_t3(pol).0 - 0.5).abs() <= 0.03);
}

fn script(kind: usize, g: &Game, t: u32) -> Input {
    let (me, foe) = (&g.e[0], &g.e[1]); let aim = (foe.y - me.y).atan2(foe.x - me.x); let (ux, uy) = (aim.cos(), aim.sin());
    match kind {
        0 => Input { mx: 0.0, my: 0.0, aim, btn: 1 },
        1 => Input { mx: 0.0, my: 0.0, aim, btn: 1 | 2 },
        2 => { let ph = t % 64; if ph < 30 { let s = if (t / 64) % 2 == 0 { 1.0 } else { -1.0 }; Input { mx: -uy * s, my: ux * s, aim, btn: 0 } } else { Input { mx: 0.0, my: 0.0, aim, btn: 1 } } }
        _ => { let s = if (t / 32) % 2 == 0 { 0.5 } else { -0.5 }; Input { mx: ux - uy * s, my: uy + ux * s, aim, btn: 1 } }
    }
}

fn run_t4(bytes: &[u8]) -> (f64, Stat) {
    let (mut worst, mut st) = (1.0f64, (0, 0, vec![]));
    for kind in 0..4 {
        let mut g = live(40 + kind as u32, Some(Policy::new(bytes.to_vec()).ok().unwrap())); let mut t = 0u32;
        while g.rounds_done < 2000 { t += 1; let mut i = script(kind, &g, t); if g.e[0].seen < SIGHT_DELAY { i.btn &= !1; } g.tick(i); } // same sight delay as the bot
        let s = share(&g, 1); worst = worst.min(s);
        println!("T4 kind {} bot share {:.4} wins {:?} draws {}", kind, s, g.score, g.draws);
        let k = stat(&g); st.0 += k.0; st.1 += k.1; for f in k.2 { if st.2.len() < 5 { st.2.push(f); } }
    }
    (worst, st)
}
#[test]
#[ignore = "needs CS_POLICY"]
fn t4_scripted() {
    let pol = real();
    assert!(run_t4(&pol.data).0 >= 0.47);
}

#[test]
#[ignore = "needs CS_POLICY"]
fn t7_sentinel_share() { // line: sentinel lookups <= 0.5% of bot decisions across the T3 and T4 runs
    let pol = real();
    let (_, a) = run_t4(&pol.data.clone()); let (_, b) = run_t3(pol);
    let (n, m) = (a.0 + b.0, a.1 + b.1); let sh = m as f64 / n.max(1) as f64;
    println!("T7 sentinel {} of {} decisions, share {:.5} (line 0.005)", m, n, sh);
    for f in a.2.iter().chain(b.2.iter()).take(5) { println!("T7 offender {}", f); }
    assert!(sh <= 0.005);
}

// T8: perfect-aim hit rate vs hit_p at 900 units. The shooter taps: one fire tick, then 20 idle ticks so the burst count is back to 0 (the game resets it after 16).
// Both fighters get the same Input, so the target's velocity is set by the same command.
fn t8(label: &str, inp: Input, setup: impl Fn(&mut Game), want: impl Fn(&Params) -> f64) {
    let p = Params::load().unwrap();
    let mut g = live(8, Some(stub())); g.bots = [None, None];
    let (mut shots, mut hits, mut n, mut o) = (0u32, 0u32, 0u32, vec![0f32; STATE_LEN]);
    while shots < 40000 {
        let rd = g.rounds_done; g.e[1].hp = 100.0; g.e[0].hp = 100.0; g.e[0].ammo = MAG; g.e[1].ammo = MAG;
        g.e[0].x = 100.0; g.e[0].y = 1325.0; g.e[1].x = 1000.0; g.e[1].y = 1325.0; setup(&mut g);
        let tap = n % 21 == 0; n += 1;
        g.write_state(&mut o); let bc = o[8 + 11];
        g.tick(Input { btn: inp.btn | tap as u32, ..inp });
        if g.e[0].ammo < MAG {
            assert!(tap && bc == 0.0, "shot with burst count {} (tap {})", bc, tap);
            shots += 1; if g.rounds_done != rd || g.e[1].hp < 100.0 { hits += 1; }
        }
    }
    let (got, w) = (hits as f64 / shots as f64, want(&p));
    println!("T8{} got {:.4} want {:.4} ({} shots)", label, got, w, shots);
    assert!((got - w).abs() < 0.01);
}
fn fire(mx: f32, my: f32, btn: u32) -> Input { Input { mx, my, aim: 0.0, btn: btn | 1 } }
fn mv(mx: f32, my: f32, btn: u32) -> Input { Input { mx, my, aim: 0.0, btn } }
#[test]
fn t8a_moving_shooter() { // along the line of fire so the target's cross speed stays 0
    t8("a", mv(143.0 / TOP_RUN, 0.0, 0), |g| { g.e[0].vx = 143.0; g.e[1].vx = 143.0; }, |p| p.m.hit_p(0, 900.0, 143.0, false, 0.0, false, 0));
}
#[test]
fn t8b_crouched_shooter() {
    t8("b", mv(0.0, 0.0, 2), |g| { for e in &mut g.e { e.crouch = true; e.want = true; } }, |p| p.m.hit_p(0, 900.0, 0.0, true, 0.0, true, 0));
}
#[test]
fn t8c_spray() { // shots 5 onwards of a held spray; reset hp/ammo each tick keeps the burst counter running
    let p = Params::load().unwrap(); let mut g = live(9, Some(stub())); g.bots = [None, None];
    let (mut shots, mut hits, mut sum) = (0u32, 0u32, 0.0f64);
    while shots < 20000 {
        let rd = g.rounds_done; g.e[1].hp = 100.0; g.e[0].hp = 100.0; g.e[0].ammo = MAG; g.e[0].x = 100.0; g.e[0].y = 1325.0; g.e[1].x = 1000.0; g.e[1].y = 1325.0;
        g.tick(fire(0.0, 0.0, 0));
        if g.e[0].ammo < MAG && g.e[0].bc >= 5 { shots += 1; sum += p.m.hit_p(0, 900.0, 0.0, false, 0.0, false, bin_of(g.e[0].bc)); if g.rounds_done != rd || g.e[1].hp < 100.0 { hits += 1; } }
    }
    let (got, w) = (hits as f64 / shots as f64, sum / shots as f64);
    println!("T8c got {:.4} want {:.4}", got, w);
    assert!((got - w).abs() < 0.01);
}
#[test]
fn t8d_crossing_target_shooter_also_moving() { // the harness gives both fighters one Input, so the shooter moves at 143 too; the line includes that speed
    t8("d (shooter also moving)", mv(0.0, -143.0 / TOP_RUN, 0), |g| { g.e[0].vy = -143.0; g.e[1].vy = -143.0; }, |p| p.m.hit_p(0, 900.0, 143.0, false, 143.0, false, 0));
}
#[test]
fn t11_crouch_8_ticks() {
    for crouch in [true, false] { for off in 0..8u32 {
        let mut g = live(11, Some(stub())); g.bots = [None, None];
        let mut o = vec![0f32; STATE_LEN];
        if !crouch { g.e[0].crouch = true; g.e[0].want = true; g.e[1].crouch = true; g.e[1].want = true; }
        for _ in 0..off + 3 { g.e[0].x = 100.0; g.e[1].x = 1000.0; g.tick(mv(0.0, 0.0, if crouch { 0 } else { 2 })); }
        let was = if crouch { 0.0 } else { 1.0 };
        for k in 1..=9 {
            g.tick(mv(0.0, 0.0, if crouch { 2 } else { 0 }));
            g.write_state(&mut o);
            assert_eq!(o[14], if k == 9 { 1.0 - was } else { was }, "crouch {} off {} k {}", crouch, off, k);
        }
    } }
}

#[test]
fn t9_fire_rate() { // 10 s holding fire, unlimited ammo, aimed at the wall so no round ends
    let gap = Params::load().unwrap().gap as f64; let mut g = live(10, Some(stub())); g.bots = [None, None];
    let mut n = 0u32;
    for _ in 0..640 { g.e[0].ammo = MAG; g.tick(Input { mx: 0.0, my: 0.0, aim: std::f32::consts::PI, btn: 1 }); if g.e[0].ammo < MAG { n += 1; } }
    println!("T9 shots {} want {:.2}", n, 640.0 / gap);
    assert!((n as f64 - 640.0 / gap).abs() <= 1.0);
}

#[test]
fn t10_cover_bins() { // hand-placed on the real map against a foe at (2000, 300); python-checked distances 28 / 109 / 246
    let g = live(1, Some(stub()));
    for (p, want) in [((161.0f32, 1121.0f32), 0), ((181.0, 1201.0), 1), ((1861.0, 161.0), 2)] {
        let cv = counterslap_core::bot::cover_bin(&g, p, (2000.0, 300.0));
        println!("T10 {:?} cv {} want {}", p, cv, want);
        assert_eq!(cv, want);
    }
}

// T12: hidden information. Entity 0 is a scripted player that never fires; entity 1 is the bot. Same seed and policy in both games, so any difference in the bot's
// x, y, yaw or crouch bit comes from what it was told about the player. Spots are found at run time: hidden (no line of sight) from every bot position of a dry run.
fn t12_game(pol: &[u8]) -> Game { live(5, Some(Policy::new(pol.to_vec()).ok().unwrap())) }
fn t12_spots(pol: &[u8]) -> ((f32, f32), (f32, f32)) {
    let mut g = t12_game(pol); let start = (g.e[1].x, g.e[1].y);
    let q = (0..GX * GY).map(|i| ((i % GX) as f32 * GC + GC / 2.0, (i / GX) as f32 * GC + GC / 2.0)).filter(|&p| g.map.clear(p.0, p.1, R + 4.0) && !g.map.los(p, start))
        .max_by(|a, b| (a.0 - start.0).hypot(a.1 - start.1).total_cmp(&(b.0 - start.0).hypot(b.1 - start.1))).unwrap();
    g.e[0].x = q.0; g.e[0].y = q.1; let mut tr = vec![start];
    for _ in 0..700 { // dry run: the player is re-hidden every tick, so the bot's no-information route is recorded to the end
        let b = (g.e[1].x, g.e[1].y);
        let h = (0..GX * GY).map(|i| ((i % GX) as f32 * GC + GC / 2.0, (i / GX) as f32 * GC + GC / 2.0)).filter(|&p| g.map.clear(p.0, p.1, R + 4.0) && !g.map.los(p, b))
            .max_by(|a, c| (a.0 - b.0).hypot(a.1 - b.1).total_cmp(&(c.0 - b.0).hypot(c.1 - b.1))).unwrap();
        g.e[0].x = h.0; g.e[0].y = h.1; g.e[0].vx = 0.0; g.e[0].vy = 0.0;
        g.tick(Input::default()); tr.push((g.e[1].x, g.e[1].y));
    }
    for i in 0..GX * GY {
        let p = ((i % GX) as f32 * GC + GC / 2.0, (i / GX) as f32 * GC + GC / 2.0);
        if (p.0 - start.0).hypot(p.1 - start.1) > 800.0 { continue; }
        for (dx, dy) in [(1.0f32, 0.0f32), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let ok = (0..=8).all(|k| { let m = (p.0 + dx * 20.0 * k as f32, p.1 + dy * 20.0 * k as f32); g.map.clear(m.0, m.1, R + 4.0) && tr.iter().step_by(2).all(|&t| !g.map.los(m, t)) });
            if ok { return (p, (p.0 + dx * 140.0, p.1 + dy * 140.0)); }
        }
    }
    panic!("no hidden spot pair");
}
// returns (ticks compared, mismatches, player separation); A: player stands at p1, B: player goes to p2 at `btn` (4 = walk, 0 = run)
fn t12_run(pol: &[u8], btn: u32, stop_on_heard: bool) -> (u32, u32, f32) {
    let (p1, p2) = t12_spots(pol);
    let (mut a, mut b) = (t12_game(pol), t12_game(pol));
    for g in [&mut a, &mut b] { g.e[0].x = p1.0; g.e[0].y = p1.1; }
    let (mut n, mut bad) = (0u32, 0u32);
    for _ in 0..700 {
        let seen = a.e.iter().chain(b.e.iter()).any(|e| e.sees); let heard = a.e[0].heard || b.e[0].heard; // only the player being heard informs the bot; the bot's own steps tell it nothing
        if seen || (stop_on_heard && heard) || a.phase != 1 || b.phase != 1 { println!("T12 stop at tick {}: sees {:?} {:?} player heard {} {} phase {} {}", n, [a.e[0].sees, a.e[1].sees], [b.e[0].sees, b.e[1].sees], a.e[0].heard, b.e[0].heard, a.phase, b.phase); break; }
        let (dx, dy) = (p2.0 - b.e[0].x, p2.1 - b.e[0].y); let d = dx.hypot(dy);
        a.tick(Input::default());
        b.tick(if d > 4.0 { Input { mx: dx / d, my: dy / d, aim: 0.0, btn } } else { Input::default() });
        let (x, y) = (&a.e[1], &b.e[1]);
        n += 1; if (x.x.to_bits(), x.y.to_bits(), x.yaw.to_bits(), x.crouch) != (y.x.to_bits(), y.y.to_bits(), y.yaw.to_bits(), y.crouch) { bad += 1; }
    }
    (n, bad, (a.e[0].x - b.e[0].x).hypot(a.e[0].y - b.e[0].y))
}
#[test]
#[ignore = "needs CS_POLICY"]
fn t12_no_hidden_info() {
    let pol = real().data; let (n, bad, sep) = t12_run(&pol, 4, true);
    println!("T12 ticks compared {} (line >= 256) separation {:.1} (line >= 100) mismatches {} (line 0)", n, sep, bad);
    assert!(n >= 256 && sep >= 100.0 && bad == 0);
}
#[test]
#[ignore = "needs CS_POLICY"]
fn t12b_control() {
    let pol = real().data; let (n, bad, sep) = t12_run(&pol, 0, false);
    println!("T12b ticks compared {} separation {:.1} mismatches {} (line >= 1)", n, sep, bad);
    assert!(bad >= 1);
}

#[test]
fn t13_hearing() {
    let heard = |p0: (f32, f32), p1: (f32, f32), v: f32, btn: u32, aim: f32| {
        let mut g = live(13, Some(stub())); g.bots = [None, None];
        g.e[0].x = p0.0; g.e[0].y = p0.1; g.e[0].vx = v; g.e[1].x = p1.0; g.e[1].y = p1.1; g.e[1].vx = v;
        g.tick(Input { mx: 1.0, my: 0.0, aim, btn }); g.e[0].heard
    };
    let a = (400.0, 1200.0); assert!(!Map::new().los(a, (1400.0, 1200.0))); // wall between
    let (run, walk, far, shot) = (heard(a, (1400.0, 1200.0), TOP_RUN, 0, 0.0), heard(a, (1400.0, 1200.0), TOP_WALK, 4, 0.0), heard(a, (1600.0, 1200.0), TOP_RUN, 0, 0.0),
        heard((100.0, 1325.0), (2100.0, 1325.0), 0.0, 1, std::f32::consts::PI));
    println!("T13 runner 1000 {} walker 1000 {} runner 1200 {} shot 2000 {}", run, walk, far, shot);
    assert!(run && !walk && !far && shot);
}

// T12d: the T12 comparison over 8 seeds (copies of the T12 helpers with a seed argument).
fn t12s_game(pol: &[u8], seed: u32) -> Game { live(seed, Some(Policy::new(pol.to_vec()).ok().unwrap())) }
fn t12s_spots(pol: &[u8], seed: u32) -> ((f32, f32), (f32, f32)) { let pairs = t12s_pairs(pol, seed); println!("T12d valid pairs {}", pairs.len()); pairs[(seed as usize * 7919) % pairs.len()] }
fn t12s_pairs(pol: &[u8], seed: u32) -> Vec<((f32, f32), (f32, f32))> {
    let mut g = t12s_game(pol, seed); let start = (g.e[1].x, g.e[1].y);
    let q = (0..GX * GY).map(|i| ((i % GX) as f32 * GC + GC / 2.0, (i / GX) as f32 * GC + GC / 2.0)).filter(|&p| g.map.clear(p.0, p.1, R + 4.0) && !g.map.los(p, start))
        .max_by(|a, b| (a.0 - start.0).hypot(a.1 - start.1).total_cmp(&(b.0 - start.0).hypot(b.1 - start.1))).unwrap();
    g.e[0].x = q.0; g.e[0].y = q.1; let mut tr = vec![start];
    for _ in 0..700 { // dry run: the player is re-hidden every tick, so the bot's no-information route is recorded to the end
        let b = (g.e[1].x, g.e[1].y);
        let h = (0..GX * GY).map(|i| ((i % GX) as f32 * GC + GC / 2.0, (i / GX) as f32 * GC + GC / 2.0)).filter(|&p| g.map.clear(p.0, p.1, R + 4.0) && !g.map.los(p, b))
            .max_by(|a, c| (a.0 - b.0).hypot(a.1 - b.1).total_cmp(&(c.0 - b.0).hypot(c.1 - b.1))).unwrap();
        g.e[0].x = h.0; g.e[0].y = h.1; g.e[0].vx = 0.0; g.e[0].vy = 0.0;
        g.tick(Input::default()); tr.push((g.e[1].x, g.e[1].y));
    }
    let mut pairs = vec![]; // every valid pair in scan order; the seed picks one so the player's spots vary
    for i in 0..GX * GY {
        let p = ((i % GX) as f32 * GC + GC / 2.0, (i / GX) as f32 * GC + GC / 2.0);
        for (dx, dy) in [(1.0f32, 0.0f32), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let ok = (0..=8).all(|k| { let m = (p.0 + dx * 20.0 * k as f32, p.1 + dy * 20.0 * k as f32); g.map.clear(m.0, m.1, R + 4.0) && tr.iter().step_by(2).all(|&t| !g.map.los(m, t)) });
            if ok { pairs.push((p, (p.0 + dx * 140.0, p.1 + dy * 140.0))); }
        }
    }
    assert!(!pairs.is_empty(), "no hidden spot pair"); pairs
}
// returns (ticks compared, mismatches, player separation, p1, checksum of A's bot route); A: player stands at p1, B: player goes to p2 at `btn` (4 = walk, 0 = run)
fn t12s_run(pol: &[u8], seed: u32, btn: u32, stop_on_heard: bool) -> (u32, u32, f32, (f32, f32), u32) {
    let (p1, p2) = t12s_spots(pol, seed);
    let (mut a, mut b) = (t12s_game(pol, seed), t12s_game(pol, seed));
    for g in [&mut a, &mut b] { g.e[0].x = p1.0; g.e[0].y = p1.1; }
    let (mut n, mut bad, mut ck) = (0u32, 0u32, 0u32);
    for _ in 0..700 {
        let seen = a.e.iter().chain(b.e.iter()).any(|e| e.sees); let heard = a.e[0].heard || b.e[0].heard; // only the player being heard informs the bot; the bot's own steps tell it nothing
        if seen || (stop_on_heard && heard) || a.phase != 1 || b.phase != 1 { println!("T12d stop at tick {}: sees {:?} {:?} player heard {} {} phase {} {}", n, [a.e[0].sees, a.e[1].sees], [b.e[0].sees, b.e[1].sees], a.e[0].heard, b.e[0].heard, a.phase, b.phase); break; }
        let (dx, dy) = (p2.0 - b.e[0].x, p2.1 - b.e[0].y); let d = dx.hypot(dy);
        a.tick(Input::default());
        b.tick(if d > 4.0 { Input { mx: dx / d, my: dy / d, aim: 0.0, btn } } else { Input::default() });
        let (x, y) = (&a.e[1], &b.e[1]); ck = ck.wrapping_add(x.x.to_bits()).wrapping_add(x.y.to_bits());
        n += 1; if (x.x.to_bits(), x.y.to_bits(), x.yaw.to_bits(), x.crouch) != (y.x.to_bits(), y.y.to_bits(), y.yaw.to_bits(), y.crouch) { bad += 1; }
    }
    (n, bad, (a.e[0].x - b.e[0].x).hypot(a.e[0].y - b.e[0].y), p1, ck)
}
#[test]
#[ignore = "needs CS_POLICY"]
fn t12d_seeds() {
    let pol = real().data; let (mut good, mut leaks) = (0, 0); let (mut p1s, mut cks) = (std::collections::HashSet::new(), std::collections::HashSet::new());
    for seed in 101..109u32 {
        let (n, bad, sep, p1, ck) = t12s_run(&pol, seed, 4, true);
        println!("T12d seed {} p1 {:?} route checksum {} ticks compared {} separation {:.1} mismatches {}", seed, p1, ck, n, sep, bad);
        p1s.insert((p1.0.to_bits(), p1.1.to_bits())); cks.insert(ck); leaks += bad; if n >= 256 && sep >= 100.0 { good += 1; }
    }
    println!("T12d seeds reaching 256 ticks and 100 units: {} of 8 (line >= 6), mismatches {} (line 0)", good, leaks);
    println!("T12d distinct p1 {} (line >= 4), distinct route checksums {}", p1s.len(), cks.len());
    assert!(leaks == 0 && good >= 6 && p1s.len() >= 4);
}

// T12c: the bot sees the player for 20+ ticks, the player (kept alive by hp reset, identically in A and B) walks out of sight, then A stands and B walks 100+ units to another hidden spot.
#[test]
#[ignore = "needs CS_POLICY"]
fn t12c_seen_then_hides() {
    let pol = real().data; let cellc = |i: usize| ((i % GX) as f32 * GC + GC / 2.0, (i / GX) as f32 * GC + GC / 2.0);
    let (mut a, mut b) = (t12s_game(&pol, 7), t12s_game(&pol, 7)); let start = (a.e[1].x, a.e[1].y);
    let cnt = |p: (f32, f32)| (0..GX * GY).map(cellc).filter(|&c| (c.0 - p.0).hypot(c.1 - p.1) < 350.0 && a.map.clear(c.0, c.1, R + 4.0) && !a.map.los(c, start) && a.map.los(c, p)).count();
    let dst = |p: (f32, f32)| (p.0 - start.0).hypot(p.1 - start.1);
    let p0 = (0..GX * GY).map(cellc).filter(|&p| a.map.clear(p.0, p.1, R + 4.0) && a.map.los(p, start) && dst(p) > 500.0 && dst(p) < 800.0).max_by(|&x, &y| cnt(x).cmp(&cnt(y)).then(dst(x).total_cmp(&dst(y)))).expect("no spot in sight of the bot");
    println!("T12c p0 {:?} with {} candidate hide cells", p0, cnt(p0));
    for g in [&mut a, &mut b] { g.e[0].x = p0.0; g.e[0].y = p0.1; }
    let mut last_seen = p0;
    for t in 0..1500 { // phase 1: stand in sight
        for g in [&mut a, &mut b] { g.e[0].hp = 1e9; g.tick(Input::default()); }
        assert!(a.phase == 1 && a.e[0].alive, "round ended in phase 1 at tick {}", t);
        if a.e[1].sees { last_seen = (a.e[0].x, a.e[0].y); }
        if a.e[1].seen >= 20 && b.e[1].seen >= 20 { break; }
    }
    assert!(a.e[1].seen >= 20, "bot never saw the player for 20 ticks");
    println!("T12c phase 1 done at tick {} with the bot seeing for {} ticks, player at {:?}", a.tk, a.e[1].seen, last_seen);
    let (bp, pp) = ((a.e[1].x, a.e[1].y), (a.e[0].x, a.e[0].y));
    // unseen(m, bp, q): m is clear and out of sight of every point sampled every 20 units on the segment bp -> q
    let unseen = |g: &Game, m: (f32, f32), bp: (f32, f32), q: (f32, f32)| { let l = (q.0 - bp.0).hypot(q.1 - bp.1); g.map.clear(m.0, m.1, R + 4.0) && (0..=(l / 20.0) as u32).all(|i| { let f = (i as f32 * 20.0 / l).min(1.0); !g.map.los(m, (bp.0 + (q.0 - bp.0) * f, bp.1 + (q.1 - bp.1) * f)) }) };
    let ks: Vec<_> = (0..GX * GY).map(cellc).filter(|&c| (c.0 - pp.0).hypot(c.1 - pp.1) < 350.0 && a.map.clear(c.0, c.1, R + 4.0) && a.map.los(pp, c)).collect();
    let mut hs: Vec<_> = (0..GX * GY).map(cellc).filter(|&c| (c.0 - pp.0).hypot(c.1 - pp.1) < 700.0 && !a.map.los(c, pp) && unseen(&a, c, bp, pp)).collect();
    hs.sort_by(|x, y| (y.0 - bp.0).hypot(y.1 - bp.1).total_cmp(&(x.0 - bp.0).hypot(x.1 - bp.1)));
    let (kk, h) = hs.iter().find_map(|&h| ks.iter().find(|&&k| (k.0 - h.0).hypot(k.1 - h.1) < 350.0 && a.map.los(k, h)).map(|&k| (k, h))).expect("no corner/hide pair");
    println!("T12c corner {:?} hide {:?} ({} corners, {} hide cells)", kk, h, ks.len(), hs.len());
    let (mut hh, mut leg) = (false, 0);
    for _ in 0..600 { // phase 2: walk pp -> corner -> hide in both games; once at the hide spot, wait until nobody sees anybody in either game
        if leg == 0 && (a.e[0].x - kk.0).hypot(a.e[0].y - kk.1) <= 4.0 { leg = 1; } let t = if leg == 0 { kk } else { h };
        let at = (a.e[0].x - h.0).hypot(a.e[0].y - h.1) <= 4.0;
        if at && a.e.iter().chain(b.e.iter()).all(|e| !e.sees) { hh = true; break; }
        let (dx, dy) = (t.0 - a.e[0].x, t.1 - a.e[0].y); let d = dx.hypot(dy).max(1.0);
        let i = if at { Input::default() } else { Input { mx: dx / d, my: dy / d, aim: 0.0, btn: 4 } };
        for g in [&mut a, &mut b] { g.e[0].hp = 1e9; g.tick(i); }
    }
    assert!(hh, "never hidden in both games: player {:?} sees A {:?} B {:?}", (a.e[0].x, a.e[0].y), [a.e[0].sees, a.e[1].sees], [b.e[0].sees, b.e[1].sees]); assert!(a.phase == 1 && b.phase == 1);
    let (bp, pp) = ((a.e[1].x, a.e[1].y), (a.e[0].x, a.e[0].y));
    let ok = |m: (f32, f32)| a.map.clear(m.0, m.1, R + 4.0) && !a.map.los(m, bp); // hidden from the bot's position at H
    let mut p2: Vec<_> = (0..GX * GY).map(cellc).filter(|&c| { let d = (c.0 - pp.0).hypot(c.1 - pp.1); d >= 140.0 && d <= 350.0 && (0..=10).all(|i| ok((pp.0 + (c.0 - pp.0) * i as f32 / 10.0, pp.1 + (c.1 - pp.1) * i as f32 / 10.0))) }).collect();
    p2.sort_by(|x, y| (x.0 - pp.0).hypot(x.1 - pp.1).total_cmp(&(y.0 - pp.0).hypot(y.1 - pp.1))); let p2 = p2.first().copied();
    let p2 = p2.expect("no hidden spot 140 units from the player at tick H");
    println!("T12c H = tick {}, player {:?} -> B walks to {:?}", a.tk, pp, p2);
    let (mut n, mut bad, mut first, mut why) = (0u32, 0u32, None, String::from("ran out of ticks"));
    for _ in 0..900 {
        if a.e.iter().chain(b.e.iter()).any(|e| e.sees) { why = format!("sight: A {:?} B {:?}", [a.e[0].sees, a.e[1].sees], [b.e[0].sees, b.e[1].sees]); break; }
        if a.e[0].heard || b.e[0].heard { why = "player heard".into(); break; }
        if a.phase != 1 || b.phase != 1 { why = "phase change".into(); break; }
        let (dx, dy) = (p2.0 - b.e[0].x, p2.1 - b.e[0].y); let d = dx.hypot(dy);
        for g in [&mut a, &mut b] { g.e[0].hp = 1e9; }
        a.tick(Input::default()); b.tick(if d > 4.0 { Input { mx: dx / d, my: dy / d, aim: 0.0, btn: 4 } } else { Input::default() });
        let (x, y) = (&a.e[1], &b.e[1]); n += 1;
        let f = [x.x.to_bits() != y.x.to_bits(), x.y.to_bits() != y.y.to_bits(), x.yaw.to_bits() != y.yaw.to_bits(), x.crouch != y.crouch];
        if f.iter().any(|&q| q) { bad += 1; if first.is_none() { first = Some((a.tk, f)); } }
    }
    let sep = (a.e[0].x - b.e[0].x).hypot(a.e[0].y - b.e[0].y);
    println!("T12c ticks compared {} separation {:.1} mismatches {} stop reason {} first mismatch (tick, [x,y,yaw,crouch]) {:?}", n, sep, bad, why, first);
    assert!(n >= 128 && sep >= 100.0 && bad == 0);
}

// T12e: the bot's route must not depend on where the player stands: 8 hidden spots spread over the map, same seed, player standing still.
#[test]
#[ignore = "needs CS_POLICY"]
fn t12e_route_same_for_all_spots() {
    let pol = real().data; let pairs = t12s_pairs(&pol, 5); let mut traces = vec![]; let mut p1s = vec![];
    for i in 0..8 {
        let p1 = pairs[i * pairs.len() / 8].0; let mut g = t12s_game(&pol, 5); g.e[0].x = p1.0; g.e[0].y = p1.1;
        let (mut tr, mut why) = (vec![], String::from("ran out of ticks"));
        for _ in 0..700 {
            if g.e.iter().any(|e| e.sees) { why = "sight".into(); break; } if g.e[0].heard { why = "player heard".into(); break; } if g.phase != 1 { why = "phase change".into(); break; }
            g.tick(Input::default()); let x = &g.e[1]; tr.push((x.x.to_bits(), x.y.to_bits(), x.yaw.to_bits(), x.crouch));
        }
        println!("T12e spot {:?} ticks {} stop reason {}", p1, tr.len(), why); traces.push(tr); p1s.push(p1);
    }
    let dist = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).hypot(a.1 - b.1);
    let far = p1s.iter().flat_map(|&a| p1s.iter().map(move |&b| dist(a, b))).fold(0.0f32, f32::max);
    let distinct = p1s.iter().map(|p| (p.0.to_bits(), p.1.to_bits())).collect::<std::collections::HashSet<_>>().len();
    let short = traces.iter().map(|t| t.len()).min().unwrap(); let (mut bad, mut first) = (0, None);
    for (si, t) in traces.iter().enumerate().skip(1) { for k in 0..t.len().min(traces[0].len()) { let (x, y) = (t[k], traces[0][k]);
        let f = [x.0 != y.0, x.1 != y.1, x.2 != y.2, x.3 != y.3]; if f.iter().any(|&q| q) { bad += 1; if first.is_none() { first = Some((si, k, f)); } } } }
    println!("T12e distinct p1 {} largest distance {:.1} shortest trace {} mismatches {} first (spot, tick, [x,y,yaw,crouch]) {:?}", distinct, far, short, bad, first);
    assert!(distinct >= 6 && far >= 1000.0 && short >= 256 && bad == 0);
}

// T15: the route-finder reaches every goal on the open map and never returns garbage for a goal inside a wall.
fn t15_walk(g: &Game, p: &mut (f32, f32), goal: (f32, f32)) -> (f32, bool) { // one tick of walking along nav at run speed through the game's own slide; (step length, landed in a wall)
    let d = counterslap_core::bot::nav(g, *p, goal); let mut v = (d.0 * TOP_RUN, d.1 * TOP_RUN); let q = *p;
    p.0 += v.0 * DT; p.1 += v.1 * DT; g.map.slide(p, &mut v);
    ((p.0 - q.0).hypot(p.1 - q.1), !p.0.is_finite() || !p.1.is_finite() || !g.map.clear(p.0, p.1, R - 0.5))
}
#[test]
fn t15_nav_reaches_goal() {
    let g = Game::new(1, None); let open: Vec<(f32, f32)> = (0..GX * GY).filter(|&i| g.map.pass[i]).map(|i| ((i % GX) as f32 * GC + GC / 2.0, (i / GX) as f32 * GC + GC / 2.0)).collect();
    let mut s = 0x2545F491u32; let mut rnd = |n: usize| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s as usize % n };
    let (mut ok, mut wall, mut worst, mut first) = (0, 0, 0.0f32, None);
    for _ in 0..200 {
        let (a, goal) = (open[rnd(open.len())], open[rnd(open.len())]); let mut p = a; let (mut len, mut arrived) = (0.0f32, false);
        for _ in 0..64 * 60 { if (p.0 - goal.0).hypot(p.1 - goal.1) <= GC { arrived = true; break; } let (l, w) = t15_walk(&g, &mut p, goal); len += l; wall += w as u32; }
        if arrived { ok += 1; let st = (a.0 - goal.0).hypot(a.1 - goal.1); if st > 1.0 { worst = worst.max(len / st); } } else if first.is_none() { first = Some((a, goal, p)); }
    }
    println!("T15 reach: pairs 200 arrived {} wall steps {} longest walked/straight ratio {:.2} first failing (start, goal, stuck at) {:?}", ok, wall, worst, first);
    assert!(ok == 200 && wall == 0);
}
#[test]
fn t15_nav_blocked_goal() {
    let g = Game::new(1, None); let open: Vec<(f32, f32)> = (0..GX * GY).filter(|&i| g.map.pass[i]).map(|i| ((i % GX) as f32 * GC + GC / 2.0, (i / GX) as f32 * GC + GC / 2.0)).collect();
    let (mut calls, mut bad, mut wall) = (0, 0, 0);
    for k in 0..20 {
        let b = g.map.blocks[k % g.map.blocks.len()]; let f = 0.2 + 0.6 * ((k / g.map.blocks.len()) as f32 / 2.0); let goal = (b[0] + (b[2] - b[0]) * f, b[1] + (b[3] - b[1]) * 0.5);
        let mut p = open[k * 37 % open.len()];
        for _ in 0..600 { let d = counterslap_core::bot::nav(&g, p, goal); calls += 1; if !d.0.is_finite() || !d.1.is_finite() { bad += 1; }
            let (_, w) = t15_walk(&g, &mut p, goal); wall += w as u32; if p.0 < 0.0 || p.0 > W || p.1 < 0.0 || p.1 > H { bad += 1; } }
    }
    println!("T15 blocked: calls {} non-finite or outside map {} wall steps {} completed", calls, bad, wall);
    assert!(bad == 0 && wall == 0);
}

// T14: the wasm build must play the same game as the native build (state hash per tick over 2000 ticks, 3 seeds).
fn fnv(f: &[f32]) -> u32 { f.iter().flat_map(|v| v.to_le_bytes()).fold(0x811c9dc5u32, |h, c| (h ^ c as u32).wrapping_mul(0x01000193)) }
#[test]
#[ignore = "needs CS_POLICY, node and web/core.wasm"]
fn t14_wasm_matches_native() {
    let pp = std::env::var("CS_POLICY").expect("CS_POLICY"); let pol = std::fs::read(&pp).unwrap(); let m = env!("CARGO_MANIFEST_DIR"); let (wasm, mjs) = (format!("{}/../web/core.wasm", m), format!("{}/../parity.mjs", m));
    let node = |seed: u32, extra: &[&str]| { let o = std::process::Command::new("node").args([&mjs, &wasm, &pp, &seed.to_string(), "2000"]).args(extra).output().expect("node"); assert!(o.status.success(), "node failed: {}", String::from_utf8_lossy(&o.stderr)); String::from_utf8(o.stdout).unwrap() };
    let mut clean = 0;
    for seed in [5u32, 101, 102] {
        assert_eq!(init_bytes(seed, &pol), 0); let g = counterslap_core::game().unwrap(); let (mut hs, mut states) = (vec![], vec![]);
        for i in 0..2000u32 { g.tick(Input { mx: ((i / 40 % 3) as f32) - 1.0, my: ((i / 70 % 3) as f32) - 1.0, aim: (i % 400) as f32 / 64.0, btn: (i % 9 == 0) as u32 });
            let mut st = [0.0f32; STATE_LEN]; g.write_state(&mut st); hs.push(fnv(&st)); states.push(st); }
        let js: Vec<u32> = node(seed, &[]).lines().map(|l| u32::from_str_radix(l.split(' ').nth(1).unwrap(), 16).unwrap()).collect();
        let first = (0..hs.len().min(js.len())).find(|&i| hs[i] != js[i]); let distinct = hs.iter().collect::<std::collections::HashSet<_>>().len();
        let mut detail = String::new();
        if let Some(i) = first { let d = node(seed, &["--dump", &i.to_string()]); let hex = d.trim().trim_start_matches("dump ");
            let w: Vec<f32> = (0..hex.len() / 8).map(|k| f32::from_le_bytes(std::array::from_fn(|j| u8::from_str_radix(&hex[k * 8 + j * 2..k * 8 + j * 2 + 2], 16).unwrap()))).collect();
            for (k, (a, b)) in states[i].iter().zip(&w).enumerate() { if a.to_bits() != b.to_bits() { detail += &format!(" [{} native {} wasm {}]", k, a, b); } } }
        let diff = (0..hs.len().min(js.len())).filter(|&i| hs[i] != js[i]).count() + hs.len().abs_diff(js.len());
        println!("T14 seed {} ticks compared {} first differing tick {:?} distinct hashes {} differing ticks {}{}", seed, hs.len().min(js.len()), first, distinct, diff, detail);
        assert!(distinct >= 100 && js.len() == 2000); if diff == 0 { clean += 1; }
    }
    println!("T14 seeds with zero differing ticks {} of 3", clean); assert_eq!(clean, 3);
}
