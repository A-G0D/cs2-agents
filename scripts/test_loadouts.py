# usage: [CS1K=<dir>] python3 -I scripts/test_loadouts.py  (exit 0 = pass)
import pathlib, json, os
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
ROOT = pathlib.Path(__file__).resolve().parent.parent
D = pathlib.Path(os.environ.get("CS1K") or ROOT / "data/cs1k/de_dust2")
P = ROOT / "data/derived/loadouts.json"; o = json.load(open(P))
assert P.stat().st_size < 300_000
nw = len(o["meta"]["weapons"]); R = o["rows"] if "rows" in o else o["rounds"]; S = o["summary"]
assert len(R) == S["n_rounds"] > 0
for r in R:
    assert len(r) == 9 and len(r[0]) == 5 and len(r[1]) == 5 and all(0 <= i < nw for i in r[0] + r[1]), r
    assert all(0 <= x <= 5 for x in r[2:5]) and all(x >= 0 for x in r[5:])
def leaves(x):
    if isinstance(x, dict):
        if "k" in x and "lo" in x: yield x
        else:
            for v in x.values(): yield from leaves(v)
for s in leaves(S): assert 0 <= s["lo"] <= s["v"] <= s["hi"] <= 1 and s["n"] > 0
for side in ("T", "CT"):
    assert abs(sum(v["v"] for v in S["class_share_by_side"][side].values()) - 1) < 1e-9
    assert abs(sum(v["v"] for v in S["buy_type_share_by_side"][side].values()) - 1) < 1e-9
# pistol rounds (round_idx 0 and 12) recomputed from the raw inventories: all ten pistol-class in >= 90%
HEAVY = {7, 16, 60, 13, 10, 8, 39, 9, 40, 11, 38, 17, 19, 23, 24, 26, 33, 34, 25, 27, 28, 29, 35, 14}
ok = tot = 0
for d in sorted(D.iterdir())[:8]:
    ev = pq.read_table(d / "events.parquet", columns=["tick", "round_idx", "event"]).to_pylist()
    fe = {e["round_idx"]: e["tick"] for e in ev if e["event"] == "round_freeze_end" and e["round_idx"] in (0, 12)}
    st = pq.read_table(d / "states.parquet", columns=["tick", "round_idx", "team_num", "inventory_ids"])
    st = st.filter(pc.is_in(st["tick"], pa.array(list(fe.values()), st.schema.field("tick").type))).to_pylist()
    for r, f in fe.items():
        rows = [s for s in st if s["round_idx"] == r and s["tick"] == f and s["team_num"] in (2, 3)]
        if len(rows) == 10: tot += 1; ok += not any(set(s["inventory_ids"] or []) & HEAVY for s in rows)
assert tot >= 8 and ok / tot >= .9, (ok, tot)
print("ok", len(R), ok, tot)
