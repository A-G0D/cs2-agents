fn main() {
    let root = std::env::args().nth(1).unwrap_or_else(|| "..".into());
    match sim::nav::report(&root) { Ok(s) => print!("{s}"), Err(e) => { eprintln!("{e}"); std::process::exit(1) } }
}
