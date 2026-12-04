//! CS2 .nav (v36) reader. Layout from awpy crates/awpy/src/nav.rs (ValveResourceFormat docs).
//! The file carries NO place ids/names: places are attached from an external id->place table.
use std::collections::{HashMap, HashSet, VecDeque};

pub struct Area { pub id: u32, pub poly: Vec<[f32; 3]>, pub conn: Vec<u32>, pub lad_above: Vec<u32>, pub lad_below: Vec<u32> }
pub struct Nav { pub areas: Vec<Area>, pub index: HashMap<u32, usize> }

struct R<'a> { d: &'a [u8], p: usize }
impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self.d.get(self.p..self.p + n).ok_or("eof")?; self.p += n; Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn f32(&mut self) -> Result<f32, String> { Ok(f32::from_bits(self.u32()?)) }
    fn skip(&mut self, n: usize) -> Result<(), String> { self.take(n).map(|_| ()) }
    fn kv3(&mut self) -> Result<(), String> {
        self.p = (self.p + 7) / 8 * 8;
        let m = self.u32()?; let v = m & 0xFF;
        if m & 0xFFFF_FF00 != 0x4B56_3300 || !(2..=5).contains(&v) { return Err(format!("kv3 sig {m:#x}")); }
        self.skip(16)?; let meth = self.u32()?; self.skip(4 + 16 + 4)?;
        let (unc, cmp, nb, nbl) = (self.u32()? as i32, self.u32()? as i32, self.u32()?, self.u32()?);
        let mut sbc = 0i64;
        if v >= 4 { self.skip(4)?; sbc = self.u32()? as i32 as i64; }
        let (u1, c1, u2, c2) = if v >= 5 {
            let r = (self.u32()? as i32, self.u32()? as i32, self.u32()? as i32, self.u32()? as i32); self.skip(32)?; r
        } else { (unc, cmp, 0, 0) };
        if nb != 0 || nbl != 0 || meth > 2 { return Err("kv3 with blocks".into()); }
        let f = |u: i32, c: i32| (if meth == 0 { u } else { c }) as i64;
        self.skip((f(u1, c1) + f(u2, c2) + sbc) as usize)
    }
    fn ids(&mut self) -> Result<Vec<u32>, String> { let n = self.u32()?; (0..n).map(|_| self.u32()).collect() }
}

impl Nav {
    pub fn from_bytes(d: &[u8]) -> Result<Nav, String> {
        let mut r = R { d, p: 0 };
        if r.u32()? != 0xFEEDFACE { return Err("bad magic".into()); }
        let ver = r.u32()?; if ver != 36 { return Err(format!("version {ver} unsupported (36 only)")); }
        r.skip(8)?; r.kv3()?;
        let nc = r.u32()?; let mut cs = Vec::new();
        for _ in 0..nc { cs.push([r.f32()?, r.f32()?, r.f32()?]); }
        let np = r.u32()?; let mut polys = Vec::new();
        for _ in 0..np {
            let n = r.take(1)?[0]; let mut p = Vec::new();
            for _ in 0..n { let i = r.u32()? as usize; p.push(*cs.get(i).ok_or("corner idx")?); }
            r.skip(4)?; polys.push(p);
        }
        r.skip(4)?;
        let nm = r.u32()?;
        for _ in 0..nm { while r.take(1)?[0] != 0 {} r.skip(48)?; }
        r.kv3()?;
        let na = r.u32()?; let mut areas = Vec::new(); let mut index = HashMap::new();
        for _ in 0..na {
            let id = r.u32()?; r.skip(9)?;
            let poly = polys.get(r.u32()? as usize).ok_or("poly idx")?.clone(); r.skip(4)?;
            let mut conn = Vec::new();
            for _ in 0..poly.len() { for _ in 0..r.u32()? { conn.push(r.u32()?); r.skip(4)?; } }
            r.skip(5)?;
            let (lad_above, lad_below) = (r.ids()?, r.ids()?);
            index.insert(id, areas.len());
            areas.push(Area { id, poly, conn, lad_above, lad_below });
        }
        Ok(Nav { areas, index })
    }
    /// Area containing (x,y) with z within 80u of the polygon's z range; closest to mid-z wins.
    pub fn find_area(&self, x: f32, y: f32, z: f32) -> Option<u32> {
        let mut best: Option<(f32, u32)> = None;
        for a in &self.areas { // shortcut: linear scan, fine for 2k areas x 5k queries; index if used per tick
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            for p in &a.poly { lo = lo.min(p[2]); hi = hi.max(p[2]); }
            if z < lo - 80.0 || z > hi + 80.0 || !inside(&a.poly, x, y) { continue; }
            let d = (z - (lo + hi) / 2.0).abs();
            if best.map_or(true, |b| d < b.0) { best = Some((d, a.id)); }
        }
        best.map(|b| b.1)
    }
    pub fn reachable(&self, from: u32, to: u32) -> bool {
        let (mut seen, mut q) = (HashSet::new(), VecDeque::from([from]));
        while let Some(a) = q.pop_front() {
            if a == to { return true; }
            if !seen.insert(a) { continue; }
            if let Some(&i) = self.index.get(&a) { q.extend(self.areas[i].conn.iter().copied()); }
        }
        false
    }
}

fn inside(p: &[[f32; 3]], x: f32, y: f32) -> bool {
    let mut c = false; let n = p.len();
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        if (a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] { c = !c; }
    }
    c
}

/// Full dust2 report. `root` = repo root (data/valve/de_dust2.nav, sim/stubs/navpos|navplace|navspawn_dust2.txt).
pub fn report(root: &str) -> Result<String, String> {
    let rd = |p: String| std::fs::read_to_string(format!("{root}/{p}")).map_err(|e| format!("{p}: {e}"));
    let nav = Nav::from_bytes(&std::fs::read(format!("{root}/data/valve/de_dust2.nav")).map_err(|e| e.to_string())?)?;
    let places: HashMap<u32, String> = rd("sim/stubs/navplace_dust2.txt".into())?.lines()
        .filter_map(|l| { let (a, b) = l.split_once(' ')?; Some((a.parse().ok()?, b.to_string())) }).collect();
    let mut s = format!("areas {} conn {}\n", nav.areas.len(), nav.areas.iter().map(|a| a.conn.len()).sum::<usize>());
    let sp: Vec<(String, Option<u32>)> = rd("sim/stubs/navspawn_dust2.txt".into())?.lines().map(|l| {
        let v: Vec<&str> = l.split(' ').collect();
        (v[0].to_string(), nav.find_area(v[1].parse().unwrap(), v[2].parse().unwrap(), v[3].parse().unwrap()))
    }).collect();
    if let [(_, Some(t)), (_, Some(c))] = sp[..] { s += &format!("spawns T={t} CT={c} T->CT {} CT->T {}\n", nav.reachable(t, c), nav.reachable(c, t)); }
    else { s += "spawns: not inside any area\n"; }
    let (mut n, mut inn, mut m) = (0, 0, 0);
    for l in rd("sim/stubs/navpos_dust2.txt".into())?.lines() {
        let v: Vec<&str> = l.split(' ').collect(); n += 1;
        if let Some(a) = nav.find_area(v[0].parse().unwrap(), v[1].parse().unwrap(), v[2].parse().unwrap()) {
            inn += 1; if places.get(&a).map(|p| p.as_str()) == Some(v[3]) { m += 1; }
        }
    }
    s += &format!("inside {inn}/{n}; place_match {m}/{inn} (places are data-learned, not in nav file)\n");
    let nav_places: HashSet<&str> = places.values().map(|p| p.as_str()).collect();
    let hdr = rd("data/derived/intent_model.txt".into())?;
    let model: Vec<&str> = hdr.split("PLACES ").nth(1).and_then(|t| t.split(" |").next()).unwrap_or("").split(',').map(|x| x.trim()).filter(|x| !x.is_empty() && *x != "<none>").collect();
    let miss: Vec<&&str> = model.iter().filter(|p| !nav_places.contains(**p)).collect();
    s += &format!("model places {} missing {:?}; nav place list {}\n", model.len(), miss, nav_places.len());
    Ok(s)
}

#[cfg(test)]
mod tests {
    #[test]
    fn dust2() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
        if !std::path::Path::new(&format!("{root}/data/valve/de_dust2.nav")).exists() { return; }
        let r = super::report(root).unwrap(); println!("{r}");
        assert!(r.contains("T->CT true"));
        let a: usize = r.split(' ').nth(1).unwrap().lines().next().unwrap().parse().unwrap();
        assert!(a > 0);
    }
}
