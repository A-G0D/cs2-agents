// dueldump OUT.bin [--threads 2]: solve rifle v rifle (c=0) at the three distances, all cover pairs, and write the v2 top-3 policy tables.
// Row (4 bytes): u16 LE = a1 | a2<<3 | a3<<6; byte 2 = 255*p1, byte 3 = 255*p2 (renormalised over the three), p3 is the remainder; bytes 2,3 both 0xFF = unsolved.
// Side B's policy is read as A's at gidx(b,a): this relies on the mirror game having value 0, so both sides share one table.
use sim::duel::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = a.get(1).expect("usage: dueldump OUT.bin [--threads N]");
    let th = a.iter().position(|s| s == "--threads").and_then(|i| a.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(2usize);
    let m = Model::load(&Model::default_path()).unwrap();
    let mut file: Vec<u8> = vec![];
    let mut zero_all = 0usize;
    for d in 0..3 {
        let s = Solved::solve_all(m.clone(), 0, 0, d, 0.0, th, 400);
        let (mut lost, mut over, mut zero, mut buf) = (0f64, 0usize, 0usize, Vec::with_capacity(4 * NJ));
        for gi in 0..NJ {
            let x = &s.x[gi];
            if x.iter().map(|&v| v as f64).sum::<f64>() <= 0.0 { zero += 1; buf.extend_from_slice(&[0, 0, 0xFF, 0xFF]); continue; }
            let mut ix: Vec<usize> = (0..8).collect(); ix.sort_by(|&p, &q| x[q].partial_cmp(&x[p]).unwrap());
            let p: Vec<f64> = ix[..3].iter().map(|&i| x[i] as f64).collect(); let t3: f64 = p.iter().sum();
            let dropped = 1.0 - t3; lost = lost.max(dropped); if dropped > 0.01 { over += 1; }
            let b2 = (255.0 * p[0] / t3).round() as u32; let b3 = ((255.0 * p[1] / t3).round() as u32).min(255 - b2);
            let w = (ix[0] | ix[1] << 3 | ix[2] << 6) as u16; buf.extend_from_slice(&w.to_le_bytes()); buf.push(b2 as u8); buf.push(b3 as u8); assert!(!(b2 == 255 && b3 == 255), "solved row collides with the unsolved sentinel");
        }
        let solved = (NJ - zero) as f64;
        println!("table d={} secs={:.1} sweeps={} delta={:.2e} zero_rows={} zero_share={:.4} max_dropped_mass={:.4} dropping_over_0.01={:.4}", d, s.secs, s.sweeps, s.delta, zero, zero as f64 / NJ as f64, lost, over as f64 / solved);
        assert!(s.delta < 1e-5 && s.sweeps < 400, "table d={} did not converge: delta {:.2e} sweeps {}", d, s.delta, s.sweeps); // solver tolerance 1e-5, cap 400
        zero_all += zero;
        file.extend_from_slice(b"CSLP");
        for v in [2u32, HB as u32, NOWN as u32, d as u32, NJ as u32] { file.extend_from_slice(&v.to_le_bytes()); }
        file.extend_from_slice(&buf);
    }
    let sh = zero_all as f64 / (3 * NJ) as f64;
    if (sh - 0.4375).abs() > 0.001 { eprintln!("unsolved share {:.4} not within 0.001 of 0.4375", sh); std::process::exit(1); }
    let tmp = format!("{}.tmp", out); std::fs::write(&tmp, &file).unwrap(); std::fs::rename(&tmp, out).unwrap();
    println!("wrote {} bytes", file.len());
}
