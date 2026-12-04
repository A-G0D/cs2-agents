// Plan engine eval: segment real tracks into waypoints, follow them with the fitted movement engine. usage: segment [data/mv]
use sim::movement::*;
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Row { tick: u32, pid: u8, rnd: u8, hp: u8, flags: u16, wid: u16, duck: f64, p: [f64; 3], v: [f64; 3], yaw: f64, hit: bool }
impl Row { fn f(&self, b: u16) -> bool { self.flags >> b & 1 == 1 } }

fn load(path: &str) -> Vec<Row> {
    let b = std::fs::read(path).unwrap();
    let f = |c: &[u8], o: usize| f32::from_le_bytes(c[o..o + 4].try_into().unwrap()) as f64;
    let mut rows: Vec<Row> = b.chunks_exact(52).map(|c| Row {
        tick: u32::from_le_bytes(c[0..4].try_into().unwrap()), pid: c[4], rnd: c[5], hp: c[10], flags: u16::from_le_bytes([c[6], c[7]]),
        wid: u16::from_le_bytes([c[8], c[9]]), duck: c[11] as f64 / 255.0,
        p: [f(c, 12), f(c, 16), f(c, 20)], v: [f(c, 24), f(c, 28), f(c, 32)], yaw: f(c, 36), hit: false }).collect();
    // hit recently: health dropped between consecutive ticks within the last 32 ticks
    let hp: Vec<u8> = b.chunks_exact(52).map(|c| c[10]).collect();
    let mut last = i64::MIN / 2;
    for i in 0..rows.len() {
        if i > 0 && rows[i - 1].pid == rows[i].pid && rows[i - 1].tick + 1 == rows[i].tick && hp[i] < hp[i - 1] { last = rows[i].tick as i64; }
        else if i == 0 || rows[i - 1].pid != rows[i].pid { last = i64::MIN / 2; }
        rows[i].hit = rows[i].tick as i64 - last <= 32;
    }
    rows
}
fn load_grid(dir: &str, ms: &[String]) -> Grid {
    let mut g = Grid::default();
    for m in ms {
        for l in std::fs::read_to_string(format!("{dir}/{m}.grid")).unwrap().lines() {
            let x: Vec<&str> = l.split(',').collect();
            g.add(x[0].parse().unwrap(), x[1].parse().unwrap(), x[2].parse().unwrap(), x[4].parse().unwrap(), x[5].parse().unwrap());
        }
    }
    g
}
fn pct(v: &mut Vec<f64>, q: f64) -> f64 { if v.is_empty() { return f64::NAN; } v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * q) as usize] }
fn contiguous(r: &[Row], i: usize, n: usize) -> bool { i + n < r.len() && r[i + n].pid == r[i].pid && r[i + n].tick == r[i].tick + n as u32 }

fn mode_wid(r: &[Row]) -> u16 { let mut c: HashMap<u16, usize> = HashMap::new(); for x in r { *c.entry(x.wid).or_default() += 1; } c.into_iter().max_by_key(|x| (x.1, x.0)).map(|x| x.0).unwrap_or(0) }

fn dense(s: &[Row]) -> Vec<Wp> {
    s.iter().enumerate().map(|(t, x)| Wp { p: x.p, arrive: t as u32, dwell: 0, mode: if x.f(8) { Mode::Walk } else if x.duck > 0.5 { Mode::Crouch } else { Mode::Run }, yaw: x.yaw }).collect()
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or("data/mv".into());
    let mut ms: Vec<String> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.unwrap().file_name().to_str()?.strip_suffix(".bin").map(String::from)).collect();
    ms.sort();
    let (test, train): (Vec<_>, Vec<_>) = ms.iter().cloned().enumerate().partition(|(i, _)| i % 4 == 3);
    let (test, train): (Vec<String>, Vec<String>) = (test.into_iter().map(|x| x.1).collect(), train.into_iter().map(|x| x.1).collect());
    println!("matches: train {} test {}", train.len(), test.len());
    let tr: Vec<Vec<Row>> = train.iter().map(|m| load(&format!("{dir}/{m}.bin"))).collect();
    let te: Vec<Vec<Row>> = test.iter().map(|m| load(&format!("{dir}/{m}.bin"))).collect();
    let mut by: HashMap<u16, Vec<f64>> = HashMap::new();
    for r in tr.iter().flatten().filter(|r| r.f(0) && !r.f(8) && !r.f(1) && r.duck < 0.05) { by.entry(r.wid).or_default().push(r.v[0].hypot(r.v[1])); }
    let mut maxs: HashMap<u16, f64> = HashMap::new();
    for (w, mut v) in by { if v.len() >= 500 { maxs.insert(w, pct(&mut v, 0.99)); } }
    let mut g = load_grid(&dir, &train); g.fill_holes(); g.ztol = 26.0;
    // fitted params from moverr_result.txt
    let mut gf = g.clone(); gf.block = false;
    let p = Params::from_vec(&[2.2736, 29.2435, 1.9381, 58.6085, 0.5199, 0.3398, 0.5, 264.0352, 767.9955, 30.0]);
    let mut out = String::new(); let mut trace_s = String::new();
    // ablation (name, grid=None, no blocking, dense plan, window-start reseed)
    let abl = [("A as-is", false, false, false, false), ("B grid=None", true, false, false, false), ("C no blocking", false, true, false, false), ("D dense plan", false, false, true, false), ("E B+C+D", true, true, true, false), ("F E+window reseed", true, true, true, true)];
    for (ai, &(an, ng, nb, dn, wn)) in abl.iter().enumerate() {
    out += &format!("=== {an} ===\n");
    let gr: Option<&Grid> = if ng { None } else { Some(&gf) }; // follower: floor-following only, no cell walls
    let gp: Option<&Grid> = if ng { None } else { Some(&g) };
    for eps in [24.0, 64.0] {
        if ai > 0 && eps != 24.0 { continue; }
        let (mut nwp, mut e5, mut e10, mut e20, mut ew) = (vec![], vec![], vec![], vec![], vec![]);
        let (mut nr, mut reach, mut nreach, mut stuck, mut nticks) = (0, 0usize, 0usize, 0usize, 0usize);
        let mut byk: Vec<(f64, usize)> = vec![(0.0, 0); 12];
        let (mut yn, mut ym) = (vec![], vec![]);
        for r in &te {
            let mut oth: HashMap<(u8, u32), Vec<(u8, [f64; 3])>> = HashMap::new();
            for x in r.iter() { oth.entry((x.rnd, x.tick)).or_default().push((x.pid, x.p)); }
            // freeze end per round = first tick any player's xy moves >0.5u (skip each player's first tick)
            let mut fend: HashMap<u8, u32> = HashMap::new();
            for k in 2..r.len() { let (a, b) = (&r[k - 1], &r[k]);
                if a.pid == b.pid && a.rnd == b.rnd && b.tick == a.tick + 1 && r[k - 2].pid == a.pid && r[k - 2].rnd == a.rnd && (b.p[0] - a.p[0]).hypot(b.p[1] - a.p[1]) > 0.5 { let e = fend.entry(b.rnd).or_insert(b.tick); *e = (*e).min(b.tick); } }
            if eps == 24.0 && ai == 0 { // parity with moverr: same windows, seed, per-tick maxspeed, keys lag 0 / yaw lag 1, freeze, blocking
                for i in (0..r.len()).step_by(64) {
                    if !(0..320).all(|k| i + k + 1 < r.len() && r[i + k + 1].pid == r[i].pid && r[i + k + 1].rnd == r[i].rnd && r[i + k + 1].tick == r[i + k].tick + 1) { continue; }
                    let mut s = start_state(r[i].p, r[i].v, r[i].f(0));
                    for k in 0..320 { let (a, b) = (&r[i + k], &r[i + k + 1]);
                        let inp = input_from(a.flags, a.flags, b.yaw, a.duck, *maxs.get(&a.wid).unwrap_or(&250.0));
                        let fz = fend.get(&a.rnd).map_or(false, |&f| b.tick < f);
                        s = roll_step(&p, Some(&g), &s, &inp, fz, a.pid, oth.get(&(a.rnd, b.tick))); }
                    ym.push((s.pos[0] - r[i + 320].p[0]).hypot(s.pos[1] - r[i + 320].p[1]));
                }
            }
            let mut i = 0;
            while i < r.len() {
                let mut j = i; while j < r.len() && r[j].pid == r[i].pid && r[j].rnd == r[i].rnd { j += 1; }
                if let Some(&f) = fend.get(&r[i].rnd) {
                    if let Some(a) = (i..j).find(|&k| r[k].tick == f) {
                        let mut b = a + 1; while b < j && r[b].tick == r[b - 1].tick + 1 { b += 1; }
                        let seg = &r[a..b];
                        if seg.len() >= 64 {
                            let tk: Vec<Pt> = seg.iter().map(|x| Pt { p: x.p, speed: x.v[0].hypot(x.v[1]), yaw: x.yaw, walk: x.f(8), duck: x.duck }).collect();
                            let plan = if dn { dense(seg) } else { segment_g(&tk, eps, gp) };
                            nwp.push(plan.len() as f64); nr += 1;
                            let mx = *maxs.get(&mode_wid(seg)).unwrap_or(&250.0);
                            if wn { // F: each 320-tick window reseeded from the real state at window start
                                let (mut sum, mut cnt) = (0.0, 0);
                                for w0 in (0..seg.len() - 1).step_by(320) {
                                    let end = (w0 + 320).min(seg.len() - 1);
                                    let mut fo = Follower2::new(dense(&seg[w0..=end]));
                                    let mut s = start_state(seg[w0].p, seg[w0].v, seg[w0].f(0));
                                    let mut e = 0.0;
                                    for t in 0..end - w0 {
                                        let inp = fo.input(t as u32, &s, &p, mx, gr);
                                        s = roll_step(&p, gr, &s, &inp, false, seg[0].pid, if nb { None } else { oth.get(&(seg[0].rnd, seg[w0 + t + 1].tick)) });
                                        e = (s.pos[0] - seg[w0 + t + 1].p[0]).hypot(s.pos[1] - seg[w0 + t + 1].p[1]); sum += e; cnt += 1;
                                    }
                                    if end - w0 == 320 { e5.push(e); }
                                }
                                ew.push(sum / cnt.max(1) as f64);
                            } else {
                            let wps = plan.clone();
                            let mut fo = Follower2::new(plan);
                            let mut s = start_state(seg[0].p, seg[0].v, seg[0].f(0));
                            let (mut sum, mut cnt) = (0.0, 0);
                            let mut trace = vec![];
                            for t in 0..seg.len() - 1 {
                                let inp = fo.input(t as u32, &s, &p, mx, gr);
                                s = roll_step(&p, gr, &s, &inp, false, seg[0].pid, if nb { None } else { oth.get(&(seg[0].rnd, seg[t + 1].tick)) });
                                if eps == 24.0 && ai == 0 && nr == 1 && t < 64 { let w = wps.get(fo.k).map_or([0.0; 2], |w| [w.p[0], w.p[1]]); trace_s += &format!("  t{t} pos({:.0},{:.0}) wp{} ({:.0},{:.0}) yaw {:.0} fm {} sm {} walk {} duck {:.2} vel({:.0},{:.0}) real({:.0},{:.0})\n", s.pos[0], s.pos[1], fo.k, w[0], w[1], inp.yaw_deg, inp.fm, inp.sm, inp.walk, inp.duck_amt, s.vel[0], s.vel[1], seg[t + 1].p[0], seg[t + 1].p[1]); }
                                let e = (s.pos[0] - seg[t + 1].p[0]).hypot(s.pos[1] - seg[t + 1].p[1]);
                                sum += e; cnt += 1;
                                trace.push(s.pos);
                                let kk = fo.k.min(11); byk[kk].0 += e; byk[kk].1 += 1;
                                if let Some(w) = wps.get(fo.k) { nticks += 1; if s.vel[0].hypot(s.vel[1]) < 1.0 && (w.p[0] - s.pos[0]).hypot(w.p[1] - s.pos[1]) > 64.0 { stuck += 1; } }
                                if t + 1 == 320 { e5.push(e); } if t + 1 == 640 { e10.push(e); } if t + 1 == 1280 { e20.push(e); }
                            }
                            ew.push(sum / cnt as f64);
                            for w in wps.iter().skip(1) {
                                nreach += 1;
                                if (0..=((w.arrive + 32) as usize).min(trace.len() - 1)).any(|t| (trace[t][0] - w.p[0]).hypot(trace[t][1] - w.p[1]) <= 32.0) { reach += 1; }
                            }
                            // contrast: old start-at-rest replay from the freeze-end tick, real keys, no lag
                            if seg.len() > 320 {
                                let mut s = St { pos: seg[0].p, vel: [0.0; 3], grounded: true };
                                for t in 0..320 { s = advance(&p, Some(&g), &s, &input_from(seg[t].flags, seg[t].flags, seg[t].yaw, seg[t].duck, mx)); }
                                yn.push((s.pos[0] - seg[320].p[0]).hypot(s.pos[1] - seg[320].p[1]));
                            }
                            }
                        }
                    }
                }
                i = j;
            }
        }
        out += &format!("eps={eps}u rounds(player-rounds)={nr}\n  waypoints/round: median {:.0} p90 {:.0}\n", pct(&mut nwp, 0.5), pct(&mut nwp, 0.9));
        for (n, v) in [("5s", &mut e5), ("10s", &mut e10), ("20s", &mut e20), ("whole-round mean", &mut ew)] {
            out += &format!("  xy err {n}: n {} med {:.1}u p90 {:.1}u\n", v.len(), pct(v, 0.5), pct(v, 0.9));
        }
        out += &format!("  diag: waypoint reach (32u by arrive+32 ticks) {}/{} = {:.3}; stuck (model speed<1 & next wp>64u) {}/{} ticks = {:.3}\n", reach, nreach, reach as f64 / nreach.max(1) as f64, stuck, nticks, stuck as f64 / nticks.max(1) as f64);
        out += "  diag: mean err by waypoint index (0..10, 11=11+): ";
        for (k, (sm, n)) in byk.iter().enumerate() { out += &format!("{k}:{:.0}({n}) ", sm / (*n).max(1) as f64); }
        out += &format!("\n  diag: real-key replay 5s err med: old start-at-rest {:.1}u (n {}); moverr-parity windows {:.1}u (n {}) vs moverr 28.4u\n", pct(&mut yn, 0.5), yn.len(), pct(&mut ym, 0.5), ym.len());
    }
    }
    print!("{out}first-round first 64 ticks (eps=24):\n{trace_s}");
}
