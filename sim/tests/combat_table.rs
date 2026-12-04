use sim::combat::Combat;
fn fb(path: &str, w: &str, d: f32) -> bool { let c = Combat::load(&format!("{}/{path}", env!("CARGO_MANIFEST_DIR"))).unwrap(); c.is_fb(c.names.iter().position(|n| n == w).unwrap(), d) }
#[test] fn derived_table_has_cells() { for (w, ds) in [("ak47", &[100., 400., 800., 1200.][..]), ("m4a1_s", &[100., 400., 800., 1200.][..]), ("glock", &[100., 400., 800.][..]), ("usp_s", &[100., 400., 800.][..])] { for &d in ds { assert!(!fb("../data/derived/combat.json", w, d), "{w} {d}"); } } }
#[test] fn stub_table_is_all_fallback() { assert!(fb("stubs/combat.json", "ak47", 800.)); }
