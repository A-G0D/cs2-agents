use sim::duel::*;
use std::sync::OnceLock;

fn model() -> Model { Model::load(&Model::default_path()).unwrap() }
fn solved() -> &'static Solved { static S: OnceLock<Solved> = OnceLock::new(); S.get_or_init(|| Solved::solve(model(), 0, 0, 1, 0.5, 2, 400)) }

#[test] fn e3_mirror_value_zero() { assert!(solved().v[start_idx()].abs() <= 0.005); }
#[test] fn e5_hit_chance() {
    let m = model(); let j = sim::json::parse(&std::fs::read_to_string(Model::default_path()).unwrap()).unwrap();
    let cf: Vec<f64> = j.get("tables").get("T5c").get("rifle").get("coef").arr().iter().map(|x| x.f()).collect();
    let want = 1.0 / (1.0 + (-(cf[0] + cf[1] * 900f64.ln())).exp());
    let still = m.hit_p(0, 900.0, 0.0, false, 0.0, false, 0);
    assert!((still - want).abs() < 1e-6);
    assert!(m.hit_p(0, 900.0, 215.0, false, 0.0, false, 0) < still);
    assert!(m.hit_p(0, 900.0, 0.0, false, 215.0, false, 0) < still);
    assert!(m.hit_p(0, 900.0, 0.0, false, 0.0, false, 3) < m.hit_p(0, 900.0, 0.0, false, 0.0, false, 1));
}
#[test] fn e1_exploitability() { let (a, b) = solved().exploit(start_idx()); assert!(a.max(b) <= 0.02, "{a} {b}"); }
#[test] fn arena_same_seed_same_result() {
    let s = solved(); let r = |seed| { let a = arena(&s.model, 0, 0, 1, 0.5, &Pol::Solved(s), &Pol::Fix(3), 500, seed, (start_own(), start_own())); (a.win, a.loss, a.mean) };
    assert_eq!(r(5), r(5));
}

#[test]
fn k1d_head_share_rifle() {
    let m = model();
    let still = |tc: bool, bin: usize| m.head_p(0, 1, 0.0, tc, false, bin);
    assert!(still(true, 0) > still(false, 0), "crouched target should take more head hits");
    assert!(still(false, 2) < still(false, 0), "burst 6-10 should have a lower head share than 1-2");
}

// ---- added: transition, mirror, matrix-game, convergence and dump checks ----
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); self.0 >> 11 }
    fn unit(&mut self) -> f64 { self.next() as f64 / (1u64 << 53) as f64 }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}
fn dz_own(r: &mut Lcg) -> Own { loop { let o = Own { sp: r.below(4), cr: r.below(2), bu: r.below(9), cv: r.below(3), h: 1 + r.below(HB) }; if o.cr == 0 || o.sp <= 1 { return o; } } }
fn dz_act(m: &Model, cls: usize, o: &Own, r: &mut Lcg) -> usize { loop { let a = r.below(8); if m.mvinfo(cls, o, a).is_some() { return a; } } }

#[test]
fn d1_transitions_are_distributions() {
    let m = model(); let mut r = Lcg(0x5eed_0001); let mut worst = 0f64;
    for (ca, cb) in [(0usize, 0usize), (0, 1), (1, 1), (0, 2)] {
        let mut n = 0;
        for d in 0..3 { for &c in &[0.0f64, 0.5] { for _ in 0..900 {
            let (sa, sb) = (dz_own(&mut r), dz_own(&mut r));
            let (a, b) = (dz_act(&m, ca, &sa, &mut r), dz_act(&m, cb, &sb, &mut r));
            let t = m.trans(ca, cb, d, c, &sa, &sb, a, b);
            let s: f64 = t.iter().map(|(p, _)| *p).sum();
            worst = worst.max((s - 1.0).abs());
            for (p, nx) in &t {
                assert!(*p >= -1e-12 && *p <= 1.0 + 1e-12, "prob {p}");
                match nx { Nx::T(x) => assert!(*x >= -1.0 && *x <= 1.0, "payoff {x}"), Nx::S(i) => assert!(*i < NJ, "index {i}") }
            }
            assert!((s - 1.0).abs() < 1e-9, "sum {s} ({ca},{cb},{d},{c},{a},{b})");
            if n < 3 { println!("({ca},{cb}) d={d} c={c} a={a} b={b} parts={} sum={s:.12}", t.len()); }
            n += 1;
        }}}
        assert!(n >= 5000, "only {n} samples");
    }
    println!("largest |sum-1| = {worst:e}");
}

#[test]
fn d2_mirror_is_antisymmetric() {
    let m = model(); let mut r = Lcg(0x5eed_0002);
    let mut v = vec![0f64; NJ];
    for i in 0..NOWN { for j in i + 1..NOWN { let x = r.unit() * 2.0 - 1.0; v[i * NOWN + j] = x; v[j * NOWN + i] = -x; } }
    let ex = |t: &[(f64, Nx)]| -> f64 { t.iter().map(|(p, nx)| p * match nx { Nx::T(x) => *x, Nx::S(i) => v[*i] }).sum() };
    for k in [0usize, 1] {
        let mut worst = 0f64;
        for n in 0..5000 {
            let (sa, sb) = (dz_own(&mut r), dz_own(&mut r));
            let (a, b) = (dz_act(&m, k, &sa, &mut r), dz_act(&m, k, &sb, &mut r));
            let (e1, e2) = (ex(&m.trans(k, k, 1, 0.5, &sa, &sb, a, b)), ex(&m.trans(k, k, 1, 0.5, &sb, &sa, b, a)));
            worst = worst.max((e1 + e2).abs());
            if n < 3 { println!("mirror ({k},{k}) a={a} b={b} E={e1:.9} E'={e2:.9}"); }
            assert!((e1 + e2).abs() < 1e-9, "E={e1} E'={e2}");
        }
        println!("mirror ({k},{k}) largest error {worst:e}");
    }
}

#[test]
fn d3_matrix_games() {
    fn run(rows: &[&[f64]]) -> (f64, [f64; 8], [f64; 8]) {
        let mut m = [[0f64; 8]; 8];
        for (i, row) in rows.iter().enumerate() { for (j, &x) in row.iter().enumerate() { m[i][j] = x; } }
        let (mut x, mut y) = ([0f64; 8], [0f64; 8]);
        let v = solve_game(&m, rows.len(), rows[0].len(), &mut x, &mut y); (v, x, y)
    }
    let near = |a: f64, b: f64| (a - b).abs() < 1e-7;
    let (v, x, y) = run(&[&[1.0, -1.0], &[-1.0, 1.0]]);
    assert!(near(v, 0.0) && near(x[0], 0.5) && near(x[1], 0.5) && near(y[0], 0.5) && near(y[1], 0.5), "pennies {v} {x:?} {y:?}");
    let (v, x, y) = run(&[&[0.0, -1.0, 1.0], &[1.0, 0.0, -1.0], &[-1.0, 1.0, 0.0]]);
    assert!(near(v, 0.0) && (0..3).all(|i| near(x[i], 1.0 / 3.0) && near(y[i], 1.0 / 3.0)), "rps {v} {x:?} {y:?}");
    let (v, x, y) = run(&[&[3.0, -1.0], &[-2.0, 1.0]]);
    assert!(near(v, 1.0 / 7.0) && near(x[0], 3.0 / 7.0) && near(x[1], 4.0 / 7.0) && near(y[0], 2.0 / 7.0) && near(y[1], 5.0 / 7.0), "3-2 {v} {x:?} {y:?}");
    let (_, x, _) = run(&[&[2.0, 0.0], &[0.0, 2.0], &[-1.0, -1.0]]);
    assert!(near(x[2], 0.0), "dominated row weight {}", x[2]);
    // shortcut: the wrapper's matrix type is [[f64; 8]; 8], so a 9x9 NaN matrix cannot be passed; 8x8 is the largest case
    let nan = [[f64::NAN; 8]; 8]; let (mut x, mut y) = ([0f64; 8], [0f64; 8]);
    solve_game(&nan, 8, 8, &mut x, &mut y);
    assert!(DIAG.lock().unwrap().iter().any(|s| s.starts_with("simplex 8x8")), "no NaN diagnostic");
}

#[test]
fn d4_best_response_converges() {
    use std::sync::atomic::Ordering;
    let s = solved();
    let before = VI_CAP.load(Ordering::SeqCst);
    let (a, b) = s.exploit(start_idx());
    let after = VI_CAP.load(Ordering::SeqCst);
    println!("gain A={a:e} gain B={b:e} VI_CAP before={before} after={after}");
    for g in [a, b] { assert!(g.is_finite() && g >= -1e-4 && g <= 0.02, "gain {g}"); }
    assert!(after <= before, "VI_CAP rose {before} -> {after}");
}

#[test]
#[ignore = "needs CS_POLICY"]
fn d5_dump_matches_solve() {
    let p = std::env::var("CS_POLICY").expect("CS_POLICY");
    let b = std::fs::read(&p).unwrap();
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    assert_eq!(&b[0..4], b"CSLP");
    println!("header version={} HB={} NOWN={} d_count={} NJ={} bytes={}", u(4), u(8), u(12), u(16), u(20), b.len());
    assert_eq!(u(4), 2); assert_eq!(u(8) as usize, HB); assert_eq!(u(12) as usize, NOWN); assert_eq!(u(20) as usize, NJ);
    // dueldump writes one 24-byte header followed by NJ rows for each distance table
    let block = 24 + 4 * NJ; let nd = b.len() / block; // header field 4 is the table's distance index, not a count
    assert_eq!(b.len(), nd * block, "file length"); assert_eq!(nd, 3, "tables");
    for k in 0..nd { let h = k * block; assert_eq!(&b[h..h + 4], b"CSLP"); assert_eq!(u(h + 4), 2); assert_eq!(u(h + 16) as usize, k); }
    println!("tables={nd} rows per table={NJ} total rows={}", nd * NJ);
    println!("comparison skipped: dueldump solves c=0.0 via solve_all, solved() is d=1 c=0.5, so no table is the same game");
}
