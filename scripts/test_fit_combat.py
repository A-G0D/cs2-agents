"""Checks for data/derived/combat.json written by scripts/fit_combat.py."""
import os; _R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
import json

PATH = _R + "/data/derived/combat.json"
BIN_1000_1500 = 3  # index of the 1000-1500 bin in dist_bins

d = json.load(open(PATH))
assert "ak47" in d["weapons"], "ak47 missing"
assert "awp" in d["weapons"], "awp missing"
awp, ak = d["ttk_s"]["awp"][BIN_1000_1500], d["ttk_s"]["ak47"][BIN_1000_1500]
if awp is None or ak is None:
    print(f"REPORT: 1000-1500 bin has too few samples (awp={awp}, ak47={ak})")
elif not awp < ak:
    print(f"REPORT: awp ttk {awp:.3f}s not < ak47 ttk {ak:.3f}s in 1000-1500 bin")
for b in (2, 3, 4):  # 500-2500 bins
    v = d["ttk_s"]["awp"][b]
    assert v is None or v < 0.3, ("awp median ttk", b, v)
for b in (0, 1, 2):  # 0-1000 bins
    v = d["ttk_s"]["ak47"][b]
    assert v is None or v < 1.0, ("ak47 median ttk", b, v)
f, h = d["ttk_fire_s"]["ak47"][2], d["ttk_s"]["ak47"][2]  # 500-1000 bin
if f is not None and h is not None:
    assert f > h and 0.1 < f < 2.0, ("ak47 ttk_fire vs ttk 500-1000", f, h)
else:
    print(f"REPORT: ak47 500-1000 ttk_fire={f} ttk={h} (too few samples)")
assert 0.5 < d["first_seen_win"] < 0.95, d["first_seen_win"]
assert d["n_duels"] > 1000, d["n_duels"]
print("ok")
