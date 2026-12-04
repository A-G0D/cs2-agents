"""Minimal Valve KeyValues parser. Duplicate scalar keys: last wins; duplicate blocks merge (shortcut)."""
import re, sys
_TOK = re.compile(r'"((?:[^"\\]|\\.)*)"|([{}])|//[^\n]*|[^\s{}"]+')

def parse(text):
    toks = [m.group(1) if m.group(1) is not None else m.group(2)
            for m in _TOK.finditer(text) if m.group(0)[:2] != '//']
    # bare tokens kept as strings; '{'/'}' only structural when unquoted -> rescan
    toks = []
    for m in _TOK.finditer(text):
        if m.group(0).startswith('//'): continue
        if m.group(1) is not None: toks.append(('s', m.group(1)))
        elif m.group(2): toks.append(('b', m.group(2)))
        else: toks.append(('s', m.group(0)))
    pos = 0
    def block():
        nonlocal pos
        d = {}
        while pos < len(toks):
            k = toks[pos]; pos += 1
            if k == ('b', '}'): return d
            if k[0] == 'b': continue
            if pos < len(toks) and toks[pos] == ('b', '{'):
                pos += 1; v = block(); (d[k[1]].update(v) if isinstance(d.get(k[1]), dict) else d.__setitem__(k[1], v))
            elif pos < len(toks):
                d[k[1]] = toks[pos][1]; pos += 1
        return d
    return block()

def _selftest():
    s = '''"root" // c
{
  "a" "1"
  "sub"
  {
    "b" "two words"  // x
    "deep" { "c" "3" }
  }
}'''
    d = parse(s)
    assert d["root"]["a"] == "1" and d["root"]["sub"]["b"] == "two words"
    assert d["root"]["sub"]["deep"]["c"] == "3"
    print("selftest ok")

if __name__ == "__main__":
    _selftest()
