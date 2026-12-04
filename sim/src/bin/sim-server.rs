use sim::{combat::Combat, json::{parse, J}, map::Map, policy::*, sim::*};
use std::io::{BufRead, Write};
use std::rc::Rc;

fn act_of(j: &J) -> Result<Action, String> {
    let a = j.arr(); let name = a.first().map(|v| v.s()).unwrap_or("");
    if name == "buy" { return Ok(Action::Buy(match a.get(1).map(|v| v.s()).unwrap_or("") { "rifle" => Item::Rifle, "armor" => Item::Armor, "kit" => Item::Kit, "smoke" => Item::Smoke, "flash" => Item::Flash, _ => return Err("bad buy".into()) })); }
    let n: Vec<f32> = a.iter().skip(1).map(|v| v.f() as f32).collect();
    parse_action(name, &n)
}
fn obs(s: &Sim, i: usize, out: &mut String) {
    use std::fmt::Write;
    let me = &s.p[i]; let side = i / 5;
    let _ = write!(out, "{{\"me\":[{:.0},{:.0},{},{:.2},{}],\"tick\":{},\"team\":[", me.x, me.y, me.hp, me.face, me.money, s.tick);
    for j in side * 5..side * 5 + 5 { let p = &s.p[j]; let _ = write!(out, "[{:.0},{:.0},{},{}]{}", p.x, p.y, p.alive as u8, p.hp, if j % 5 == 4 { "" } else { "," }); }
    out.push_str("],\"enemy\":[");
    for j in 0..5 {
        let (x, y, t) = s.mem[side][j];
        let _ = write!(out, "{}", if t == 0 { "null".to_string() } else { format!("[{x:.0},{y:.0},{}]", s.tick - t) });
        if j < 4 { out.push(','); }
    }
    let _ = write!(out, "],\"smokes\":{},\"bomb\":{}}}", s.smokes.len(), match s.bomb { Bomb::Carried(_) => "\"carried\"", Bomb::Dropped(..) => "\"dropped\"", Bomb::Planted { .. } => "\"planted\"" });
}
fn main() {
    let d = env!("CARGO_MANIFEST_DIR");
    let pick = |f: &str| { let p = format!("{d}/../data/derived/{f}"); if std::path::Path::new(&p).exists() { p } else { format!("{d}/stubs/{f}") } };
    let map = Rc::new(Map::load(&pick("dust2_grid.json")).expect("grid"));
    let cb = Rc::new(Combat::load(&pick("combat.json")).expect("combat"));
    let mut envs: Vec<(Sim, Plan, Plan)> = vec![];
    let (stdin, mut out) = (std::io::stdin(), std::io::stdout().lock());
    let mut acts = [Action::None; 10]; let mut buf = String::new();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let j = match parse(&line) { Ok(j) => j, Err(e) => { let _ = writeln!(out, "{{\"error\":\"{}\"}}", e.replace('"', "'")); continue } };
        let op = j.get("op").s().to_string();
        let plan = |k: &str, d: Plan| Plan::parse(j.get(k).s()).unwrap_or(d);
        let mut rew: Vec<[f32; 2]> = vec![];
        match op.as_str() {
            "reset" => {
                envs.clear();
                for sd in j.get("seeds").arr() { envs.push((Sim::new(map.clone(), cb.clone(), sd.f() as u64), plan("t_plan", Plan::Default), plan("ct_plan", Plan::CtHold))); }
            }
            "next" => { for e in envs.iter_mut() { e.0.next_round(); } }
            "step" => {
                let tk = j.get("ticks").f();
                let ticks = if tk.is_finite() { tk.clamp(1.0, 1000.0) as u32 } else { 8 };
                let mut bad = None;
                for (k, e) in envs.iter_mut().enumerate() {
                    let s = &mut e.0;
                    if s.done { rew.push([0.0; 2]); continue; } // no repeated terminal reward
                    let k0 = s.kills;
                    script(s, e.1, e.2, &mut acts);
                    if s.tick % 8 != 0 { acts = [Action::None; 10]; }
                    if let Some(a) = j.get("actions").arr().get(k) { for (i, x) in a.arr().iter().enumerate().take(10) { match act_of(x) { Ok(ac) => acts[i] = ac, Err(e) => bad = Some(e) } } }
                    if bad.is_some() { break; }
                    s.step(&acts, ticks);
                    let w = s.winner.map_or(0.0, |w| if w == T { 1.0 } else { -1.0 });
                    let dk = [(s.kills[0] - k0[0]) as f32 * 0.05, (s.kills[1] - k0[1]) as f32 * 0.05];
                    rew.push([w + dk[0] - dk[1], -w + dk[1] - dk[0]]);
                }
                if let Some(e) = bad { let _ = writeln!(out, "{{\"error\":\"{e}\"}}"); continue }
            }
            _ => { let _ = writeln!(out, "{{\"error\":\"unknown op\"}}"); continue }
        }
        buf.clear(); buf.push_str("{\"envs\":[");
        for (k, e) in envs.iter().enumerate() {
            let s = &e.0;
            if k > 0 { buf.push(','); }
            buf.push_str("{\"obs\":[");
            for i in 0..10 { if i > 0 { buf.push(','); } obs(s, i, &mut buf); }
            let mut r = rew.get(k).copied().unwrap_or([0.0; 2]); for v in r.iter_mut() { if !v.is_finite() { *v = 0.0; } }
            buf.push_str(&format!("],\"rewards\":[{},{}],\"done\":{},\"winner\":{}}}", r[0], r[1], s.done, s.winner.map_or("null", |w| if w == T { "\"T\"" } else { "\"CT\"" })));
        }
        buf.push_str("]}");
        let _ = writeln!(out, "{buf}"); let _ = out.flush();
    }
}
