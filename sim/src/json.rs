#[derive(Clone, Debug)]
pub enum J { Null, Bool(bool), Num(f64), Str(String), Arr(Vec<J>), Obj(Vec<(String, J)>) }
impl J {
    pub fn get(&self, k: &str) -> &J {
        if let J::Obj(v) = self { for (a, b) in v { if a == k { return b; } } }
        &J::Null
    }
    pub fn f(&self) -> f64 { if let J::Num(n) = self { *n } else { f64::NAN } }
    pub fn arr(&self) -> &[J] { if let J::Arr(a) = self { a } else { &[] } }
    pub fn s(&self) -> &str { if let J::Str(s) = self { s } else { "" } }
    pub fn obj(&self) -> &[(String, J)] { if let J::Obj(a) = self { a } else { &[] } }
}
pub fn parse(s: &str) -> Result<J, String> { let mut i = 0; val(s.as_bytes(), &mut i) }
fn ws(b: &[u8], i: &mut usize) { while *i < b.len() && b[*i].is_ascii_whitespace() { *i += 1; } }
fn expect(b: &[u8], i: &mut usize, c: u8) -> Result<(), String> {
    ws(b, i);
    if b.get(*i) == Some(&c) { *i += 1; Ok(()) } else { Err(format!("expected {} at {}", c as char, i)) }
}
fn val(b: &[u8], i: &mut usize) -> Result<J, String> {
    ws(b, i);
    match b.get(*i) {
        None => Err("eof".into()),
        Some(b'{') => {
            *i += 1; let mut o = vec![];
            loop {
                ws(b, i);
                match b.get(*i) { Some(b'}') => { *i += 1; break; } Some(b',') => { *i += 1; continue; } None => return Err("eof".into()), _ => {} }
                let k = string(b, i)?; expect(b, i, b':')?; o.push((k, val(b, i)?));
            }
            Ok(J::Obj(o))
        }
        Some(b'[') => {
            *i += 1; let mut o = vec![];
            loop {
                ws(b, i);
                match b.get(*i) { Some(b']') => { *i += 1; break; } Some(b',') => { *i += 1; continue; } None => return Err("eof".into()), _ => {} }
                o.push(val(b, i)?);
            }
            Ok(J::Arr(o))
        }
        Some(b'"') => Ok(J::Str(string(b, i)?)),
        Some(b't') => { *i += 4; Ok(J::Bool(true)) }
        Some(b'f') => { *i += 5; Ok(J::Bool(false)) }
        Some(b'n') => { *i += 4; Ok(J::Null) }
        Some(_) => {
            let s = *i;
            while *i < b.len() && b"+-.eE0123456789".contains(&b[*i]) { *i += 1; }
            std::str::from_utf8(&b[s..*i]).unwrap().parse::<f64>().map(J::Num).map_err(|e| format!("num at {}: {}", s, e))
        }
    }
}
fn string(b: &[u8], i: &mut usize) -> Result<String, String> {
    ws(b, i);
    if b.get(*i) != Some(&b'"') { return Err(format!("expected string at {}", i)); }
    *i += 1; let mut o = Vec::new();
    while *i < b.len() {
        match b[*i] {
            b'"' => { *i += 1; return String::from_utf8(o).map_err(|e| e.to_string()); }
            b'\\' => { *i += 1; match b.get(*i) { Some(b'n') => o.push(b'\n'), Some(b'u') => { *i += 4; o.push(b'?') } Some(&c) => o.push(c), None => break } *i += 1; }
            c => { o.push(c); *i += 1; }
        }
    }
    Err("unterminated string".into())
}
