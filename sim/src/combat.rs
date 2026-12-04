use crate::json;

/// Fire-to-kill model: P(instant) then lognormal(mu, sg) tail.
#[derive(Clone, Copy)]
struct Fire { pi: f32, mu: f32, sg: f32, fb: bool }
const Z90: f32 = 1.2816;
fn fit(med: f32, p90: f32) -> Fire {
    let fb = Fire { pi: 0.0, mu: 0.6f32.ln(), sg: (1.5f32 / 0.6).ln() / Z90, fb: true };
    if !p90.is_finite() || p90 <= 0.0 { return fb; }
    if med.is_finite() && med <= 0.0 { let tm = (p90 / 2.5).max(0.05); return if p90 <= tm { fb } else { Fire { pi: 0.55, mu: tm.ln(), sg: (p90 / tm).ln() / Z90, fb: false } }; }
    if !med.is_finite() { return fb; }
    let m = med.max(0.05);
    if p90 <= m { fb } else { Fire { pi: 0.0, mu: m.ln(), sg: (p90 / m).ln() / Z90, fb: false } }
}

pub struct Combat {
    pub names: Vec<String>, pub bins: Vec<f32>, fire: Vec<Vec<Fire>>,
    pub first_seen_win: f32, pub prices: Vec<i32>,
    pub t_rifle: usize, pub ct_rifle: usize, pub t_pistol: usize, pub ct_pistol: usize,
    pub smoke_price: i32, pub flash_price: i32, pub armor_price: i32, pub kit_price: i32,
}
impl Combat {
    pub fn load(path: &str) -> Result<Combat, String> {
        let j = json::parse(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)?;
        let names: Vec<String> = j.get("weapons").arr().iter().map(|s| s.s().to_string()).collect();
        if names.is_empty() { return Err("no weapons".into()); }
        let bins: Vec<f32> = j.get("dist_bins").arr().iter().map(|x| x.f() as f32).collect();
        let n = bins.len().saturating_sub(1).max(1);
        let cell = |k: &str, w: &str, b: usize| { let v = j.get(k).get(w).arr(); if b < v.len() { v[b].f() as f32 } else { f32::NAN } };
        let fire: Vec<Vec<Fire>> = names.iter().map(|w| (0..n).map(|b| fit(cell("ttk_fire_s", w, b), cell("ttk_fire_p90", w, b))).collect()).collect();
        let prices: Vec<i32> = names.iter().map(|w| { let p = j.get("prices").get(w).f(); if p.is_finite() { p as i32 } else { 0 } }).collect();
        let find = |c: &[&str]| c.iter().find_map(|n| names.iter().position(|x| x == n));
        let rifle = (0..names.len()).max_by_key(|&i| prices[i]).unwrap();
        let pistol = (0..names.len()).min_by_key(|&i| prices[i]).unwrap();
        let fsw = j.get("first_seen_win").f() as f32;
        Ok(Combat {
            t_rifle: find(&["ak47"]).unwrap_or(rifle),
            ct_rifle: find(&["m4a1_s", "m4a4", "m4a1", "m4a1_silencer"]).unwrap_or(rifle),
            t_pistol: find(&["glock"]).unwrap_or(pistol),
            ct_pistol: find(&["usp_s", "usp_silencer", "usp", "hkp2000"]).unwrap_or(pistol),
            first_seen_win: if fsw > 0.5 && fsw < 0.99 { fsw } else { 0.7 },
            smoke_price: 300, flash_price: 200, armor_price: 650, kit_price: 400,
            names, bins, fire, prices,
        })
    }
    fn bin(&self, d: f32, w: usize) -> usize { self.bins.partition_point(|&b| b <= d).saturating_sub(1).min(self.fire[w].len() - 1) }
    /// True when weapon `w` at distance `d` uses the fallback fit (cell missing or degenerate in combat.json).
    pub fn is_fb(&self, w: usize, d: f32) -> bool { self.fire[w][self.bin(d, w)].fb }
    /// Fire-to-kill seconds for weapon `w` at distance `d`; `z` ~ N(0,1), `u` ~ U[0,1).
    pub fn fire(&self, w: usize, d: f32, z: f32, u: f32) -> f32 {
        let f = self.fire[w][self.bin(d, w)];
        if u < f.pi { 0.05 } else { (f.mu + f.sg * z).exp().max(0.05) }
    }
}
