use crate::sim::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Plan { RushA, RushB, Default, CtHold, CtStackA, CtStackB, CtDeep }
impl Plan {
    pub fn parse(s: &str) -> Option<Plan> {
        Some(match s { "rush_a" => Plan::RushA, "rush_b" => Plan::RushB, "default" => Plan::Default, "ct_hold" => Plan::CtHold, "ct_stack_a" => Plan::CtStackA, "ct_stack_b" => Plan::CtStackB, "ct_deep" => Plan::CtDeep, _ => return None })
    }
}
pub const T_PLANS: [Plan; 3] = [Plan::RushA, Plan::RushB, Plan::Default];
pub const CT_PLANS: [Plan; 4] = [Plan::CtHold, Plan::CtStackA, Plan::CtStackB, Plan::CtDeep];

fn go(s: &Sim, c: usize, walk: bool) -> Action { Action::Move { x: (c % s.map.w) as u16, y: (c / s.map.w) as u16, walk } }

/// Scripted action for global player slot `i` (0..5 = T side, 5..10 = CT side). Call every ~8 ticks.
pub fn act(s: &Sim, plan: Plan, i: usize) -> Action {
    let p = &s.p[i];
    if !p.alive { return Action::None; }
    let m = &s.map;
    let me = s.cell_xy(i).unwrap_or(0);
    let k = i % 5;
    let face = |t: (f32, f32)| Action::Hold((t.1 - p.y).atan2(t.0 - p.x));
    let at = |c: usize| { let q = m.center(c); (q.0 - p.x).abs() < 20.0 && (q.1 - p.y).abs() < 20.0 };
    if i < 5 {
        let site = match plan { Plan::RushA => 0, Plan::RushB => 1, _ => s.t_site as usize };
        if let Bomb::Planted { site: ps, x: bx, y: by, .. } = s.bomb {
            let si = (ps as usize).saturating_sub(1).min(1);
            // post-plant: hold only cells with line of sight to the bomb, facing it, so the defuser is always visible
            // cells within 900u that see the bomb, 300u+ off it, ranked farthest from the CT entry; each T takes a distinct one
            let r = (900.0 / m.cell) as i32;
            let (bc, br) = m.cell_of(bx, by).map(|(a, b)| (a as i32, b as i32)).unwrap_or((0, 0));
            let mut cs: Vec<(f32, usize)> = vec![];
            for dy in (-r..=r).step_by(2) { for dx in (-r..=r).step_by(2) {
                let (x, y) = (bc + dx, br + dy);
                if x < 0 || y < 0 || x >= m.w as i32 || y >= m.h as i32 { continue; }
                let c = y as usize * m.w + x as usize;
                let q = m.center(c);
                let d = ((q.0 - bx).powi(2) + (q.1 - by).powi(2)).sqrt();
                if !m.walk[c] || d > 900.0 || d < 300.0 || !s.los(q, (bx, by)) { continue; }
                cs.push((-((q.0 - m.ct_center.0).powi(2) + (q.1 - m.ct_center.1).powi(2)), c));
            } }
            cs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut cs: Vec<usize> = cs.into_iter().map(|t| t.1).collect();
            if cs.is_empty() { cs.push(m.site_goal[si]); }
            let c = cs[(k * (cs.len() / 5).max(1)).min(cs.len() - 1)];
            return if at(c) { face((bx, by)) } else { go(s, c, false) };
        }
        if let Bomb::Dropped(bx, by) = s.bomb {
            if let Some(c) = m.idx_of(bx, by) { if k == nearest_t(s, bx, by) { return go(s, c, false); } }
        }
        let commit = if plan == Plan::Default { s.tune.commit } else { 0 };
        if s.tick < commit {
            let c = m.waypoint[k % 2];
            if k < 2 && plan == Plan::Default && s.tick >= 320 { // Ts peek: run toward the CT holds
                let q = m.center(m.waypoint[k % 2]);
                let c = m.nearest_walkable(((q.0 * 0.4 + m.ct_center.0 * 0.6), (q.1 * 0.4 + m.ct_center.1 * 0.6)));
                return if at(c) { face(m.ct_center) } else { go(s, c, false) };
            }
            return if at(c) { face(m.ct_center) } else { go(s, c, true) };
        }
        // group execute: wait at staging until 3 Ts are near it, or 20 s pass
        if s.tick < commit + 320 {
            let near = (0..5).filter(|&j| s.p[j].alive && { let q = m.center(m.waypoint[j % 2]); (q.0 - s.p[j].x).abs() < 120.0 && (q.1 - s.p[j].y).abs() < 120.0 }).count();
            if near < 3.min(s.alive_count(T)) { let c = m.waypoint[k % 2]; return if at(c) { face(m.ct_center) } else { go(s, c, true) }; }
        }
        let fr = &m.site_front[site];
        if s.bomb == Bomb::Carried(i) {
            let g = m.site_goal[site];
            return if m.site[me] != 0 { Action::Plant } else { go(s, g, false) };
        }
        let t = s.tick - commit;
        if k == 1 && (96..112).contains(&t) { let g = m.site_goal[site]; return Action::Smoke((g % m.w) as u16, (g / m.w) as u16); }
        if k == 2 && (150..166).contains(&t) { let g = m.site_goal[site]; return Action::Flash((g % m.w) as u16, (g / m.w) as u16); }
        let c = fr[k % fr.len()];
        return if at(c) { face(m.ct_center) } else { go(s, c, false) };
    }
    // CT
    if let Bomb::Planted { x, y, at: boom, .. } = s.bomb {
        let (nt, nc) = (s.alive_count(T), s.alive_count(CT));
        // save when the retake is hopeless (unless already defusing)
        if p.prog == 0 && (nc < nt || (nc == nt && nc > 1 && k % 2 == 0) || s.tick + 160 > boom) { let c = m.nearest_walkable(m.ct_center); return if at(c) { face(m.t_center) } else { go(s, c, true) }; }
        if let Some(c) = m.idx_of(x, y) {
            let d = ((x - p.x).powi(2) + (y - p.y).powi(2)).sqrt();
            return if d <= 60.0 { Action::Defuse } else { go(s, c, false) };
        }
    }
    if s.ct_agg && k < 2 && s.tick < 480 { // early contact at mid / long
        let w = m.waypoint[k % 2]; let q = m.center(w);
        let c = m.nearest_walkable((q.0 * 0.65 + m.ct_center.0 * 0.35, q.1 * 0.65 + m.ct_center.1 * 0.35));
        return if at(c) { face(m.t_center) } else { go(s, c, false) };
    }
    let site = match (plan, k) { (Plan::CtStackA, 0..=2) | (Plan::CtStackB, 3..=4) => 0, (Plan::CtStackB, 0..=2) | (Plan::CtStackA, 3..=4) => 1, _ => k % 2 };
    // rotate 3 s after an enemy was seen at the other site, or >=3 Ts last seen on one site
    let mut cnt = [0u32; 3]; let mut other = false;
    for &(x, y, t) in s.mem[CT].iter() {
        if t == 0 || s.tick < t + s.tune.rot_delay { continue; }
        if let Some(c) = m.idx_of(x, y) { let z = m.site[c] as usize; cnt[z] += 1; if z != 0 && z - 1 != site { other = true; } }
    }
    let site = if other || cnt[1] >= 3 || cnt[2] >= 3 { if cnt[1] >= cnt[2] && cnt[1] > 0 { 0 } else { 1 } } else { site };
    let fr = &m.site_front[site];
    let c = if plan == Plan::CtDeep { m.site_goal[site] } else { fr[(k / 2) % fr.len()] };
    if at(c) { face(m.t_center) } else { go(s, c, true) }
}

fn nearest_t(s: &Sim, bx: f32, by: f32) -> usize {
    (0..5).filter(|&i| s.p[i].alive).min_by(|&a, &b| {
        let d = |i: usize| (s.p[i].x - bx).powi(2) + (s.p[i].y - by).powi(2);
        d(a).partial_cmp(&d(b)).unwrap()
    }).unwrap_or(0)
}

/// Fill `out` with scripted actions for both sides (decision every 8 ticks, else None).
pub fn script(s: &Sim, t: Plan, ct: Plan, out: &mut [Action; 10]) {
    for i in 0..10 { out[i] = if s.tick % 8 == 0 { act(s, if i < 5 { t } else { ct }, i) } else { Action::None }; }
}
