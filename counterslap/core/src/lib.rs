// Counterslap core: raw extern "C" ABI over one static Game.
pub mod bot;
pub mod game;
use game::*;
use std::cell::UnsafeCell;

struct Cell(UnsafeCell<Option<Game>>); // wasm is single threaded
unsafe impl Sync for Cell {}
static G: Cell = Cell(UnsafeCell::new(None));
static mut STATE: [f32; STATE_LEN] = [0.0; STATE_LEN];
static mut MAP: Vec<f32> = Vec::new();

/// Native entry: build a game from a policy table. 0 ok, negative = bad header or HB mismatch.
pub fn init_bytes(seed: u32, pol: &[u8]) -> i32 {
    match Policy::new(pol.to_vec()) { Ok(p) => { unsafe { *G.0.get() = Some(Game::new(seed, Some(p))); } 0 } Err(e) => e }
}
pub fn game() -> Option<&'static mut Game> { unsafe { (*G.0.get()).as_mut() } }

#[no_mangle] pub extern "C" fn cs_alloc(n: u32) -> u32 { Box::leak(vec![0u8; n as usize].into_boxed_slice()).as_mut_ptr() as u32 }
#[no_mangle] pub extern "C" fn cs_init(seed: u32, ptr: u32, len: u32) -> i32 {
    let b = unsafe { std::slice::from_raw_parts(ptr as usize as *const u8, len as usize) }; init_bytes(seed, b)
}
#[no_mangle] pub extern "C" fn cs_map() -> u32 {
    let m = Map::new(); let mut v = vec![W, H, m.blocks.len() as f32]; for b in &m.blocks { v.extend_from_slice(b); }
    unsafe { let p = &raw mut MAP; *p = v; (*p).as_ptr() as u32 }
}
#[no_mangle] pub extern "C" fn cs_tick(mx: f32, my: f32, aim: f32, buttons: u32) {
    if let Some(g) = game() { g.tick(Input { mx, my, aim, btn: buttons }); }
}
#[no_mangle] pub extern "C" fn cs_state() -> u32 {
    unsafe { let p = &raw mut STATE; if let Some(g) = game() { g.write_state(&mut *p); } (*p).as_ptr() as u32 }
}
