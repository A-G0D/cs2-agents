// Needs navigation and collision files extracted from a local game install (Valve's, not in the repo): cargo test --release --features valve-maps
#![cfg(feature = "valve-maps")]
use sim::{combat::Combat, map::Map, realworld::*, sim::*};
use std::rc::Rc;
fn pt(f: &str, place: &str) -> (f32, f32) { let t = std::fs::read_to_string(format!("{}/stubs/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let l = t.lines().find(|l| l.split_whitespace().nth(3) == Some(place)).unwrap(); let v: Vec<f32> = l.split_whitespace().take(2).map(|x| x.parse().unwrap()).collect(); (v[0], v[1]) }
#[test] fn nav_area_count_2242() { assert_eq!(global().n(), 2242); }
#[test] fn astar_t_to_b_and_ct_to_a() { let w = global();
    assert!(w.path(w.spawn_t, (-1884.06, 1814.06)).is_some()); assert!(w.path(w.spawn_ct, pt("navpos_dust2.txt", "BombsiteA")).is_some()); }
#[test] fn los_blocked_spawns_clear_long_a() { let w = global();
    assert!(!w.los_xy(w.spawn_t, w.spawn_ct)); assert!(w.los_xy((1252.06, 1620.91), (1296.26, 2049.11))); }
#[test] fn weapons_parse_16_rows() { let t = std::fs::read_to_string(format!("{}/../data/derived/weapons_real.csv", env!("CARGO_MANIFEST_DIR"))).unwrap(); assert_eq!(parse_weapons(&t).len(), 16); }
#[test] fn real_smoke_round_valid_outcome() { let d = format!("{}/stubs", env!("CARGO_MANIFEST_DIR"));
    let mut s = Sim::new_real(Rc::new(Map::load(&format!("{d}/dust2_grid_full.json")).unwrap()), Rc::new(Combat::load(&format!("{d}/combat.json")).unwrap()), 1, global());
    let a = [Action::None; 10]; while !s.done && s.tick < 6000 { s.step(&a, 1); }
    assert!(["explode", "ct_elim", "defuse", "t_elim", "timeout"].contains(&s.end_kind())); }

#[test]
fn coords_world_to_expected_place() { // grid<->world assumed identity; checks real navpos samples map to their labelled place
    let rw = global();
    let t = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/stubs/navpos_dust2.txt")).unwrap();
    let rows: Vec<Vec<&str>> = t.lines().map(|l| l.split_whitespace().collect::<Vec<_>>()).filter(|w| w.len() >= 4).collect();
    let step = (rows.len() / 5).max(1); let mut ok = 0;
    for w in rows.iter().step_by(step).take(5) {
        let (x, y): (f32, f32) = (w[0].parse().unwrap(), w[1].parse().unwrap());
        if rw.place_names.get(rw.place_at(x, y).wrapping_sub(1)).map(|s| s.as_str()) == Some(w[3]) { ok += 1; }
    }
    assert!(ok >= 4, "only {ok}/5 positions matched their place");
}
