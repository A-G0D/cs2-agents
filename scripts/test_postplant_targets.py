# usage: python3 scripts/test_postplant_targets.py  (exit 0 = pass)
import pathlib, json, os
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
ROOT = pathlib.Path(__file__).resolve().parent.parent
D = pathlib.Path(os.environ.get("CS1K") or ROOT / "data/cs1k/de_dust2")  # CS1K=<dir> overrides the match folder
n = tw = nt = 0
for d in sorted(D.iterdir()):
    ev = pq.read_table(d / "events.parquet", columns=["tick", "round_idx", "event", "player_id", "winner", "reason"]).to_pylist()
    fe = {}
    for e in ev:
        if e["event"] == "round_freeze_end": fe[e["round_idx"]] = min(fe.get(e["round_idx"], e["tick"]), e["tick"])
    st = pq.read_table(d / "states.parquet", columns=["tick", "round_idx", "player_id", "team_num"])
    ticks = pa.array([t + i for t in fe.values() for i in range(4)], st.schema.field("tick").type)
    team = {(s["round_idx"], s["player_id"]): s["team_num"] for s in st.filter(pc.is_in(st["tick"], ticks)).to_pylist() if s["team_num"] in (2, 3)}
    for r, f in fe.items():
        es = [e for e in ev if e["round_idx"] == r]
        end = [e for e in es if e["event"] == "round_end"]; pl = [e for e in es if e["event"] == "bomb_planted"]
        if not end or not pl or end[0]["reason"] is None or end[0]["winner"] is None: continue
        n += 1; tw += end[0]["winner"] == "T"
        dead = sum(team.get((r, e["player_id"])) == 3 for e in es if e["event"] == "player_death" and e["tick"] <= end[0]["tick"])
        nt += end[0]["reason"] == "bomb_exploded" and 5 - dead > 0
ref = json.load(open(ROOT / "data/derived/pro_targets.json")); o = json.load(open(ROOT / "data/derived/postplant_targets.json"))
assert n == ref["postplant_t_win"]["n"] == o["pro_targets_def"]["postplant_n"] == o["meta"]["postplant_rounds"], (n, ref["postplant_t_win"]["n"])
assert abs(tw / n - ref["postplant_t_win"]["v"]) < .005 and abs(nt / n - ref["ct_no_touch"]["v"]) < .005, (tw / n, nt / n)
assert abs(o["pro_targets_def"]["postplant_t_win"]["v"] - tw / n) < .005 and abs(o["pro_targets_def"]["ct_no_touch"]["v"] - nt / n) < .005
def walk(x, path):
    assert x is not None and x != "" and x != [] and x != {}, "empty " + path
    if isinstance(x, dict):
        if "n" in x: assert x["n"] > 0, "n=0 " + path
        for k, v in x.items(): walk(v, path + "/" + k)
    elif isinstance(x, list):
        for i, v in enumerate(x): walk(v, f"{path}[{i}]")
for k in [k for k in o if k[0] in "abcdefg"]:
    assert o[k], k; walk(o[k], k)
walk(o["ci_table"], "ci_table")
h = o["h_plant_moment"]; walk({k: v for k, v in h.items() if k != "plant_start_event"}, "h"); assert "plant_start_event" in h
assert h["h1_n_plants_all"] == 665 == n
def leaves(x):
    if isinstance(x, dict):
        if "k" in x and "lo" in x: yield x
        else:
            for v in x.values(): yield from leaves(v)
for s_ in leaves(h): assert 0 <= s_["lo"] <= s_["v"] <= s_["hi"] <= 1
for k_ in h:
    if k_.startswith(("h2_share", "h3_share")): assert h[k_]["n"] == 665, k_
for qq in (h["h1_last_kill_to_plant_seconds"], h["h3_nearest_alive_ct_dist_at_plant"], o["b_first_kill"]["seconds"]) + tuple(v["seconds"] for v in h["h6_plant_seconds_by_site"].values()):
    assert qq["q25"]["v"] <= qq["q50"]["v"] <= qq["q75"]["v"]
w = [h[f"h2_share_first_kill_within_{i}s_of_all_planted_rounds"]["v"] for i in (1, 2, 3, 5)]
assert w == sorted(w) and w[-1] * 665 / o["b_first_kill"]["n_with_kill"] > 0.25
assert [h[f"h1_share_no_kill_in_{i}s_before"]["v"] for i in (3, 5, 10)] == sorted(h[f"h1_share_no_kill_in_{i}s_before"]["v"] for i in (3, 5, 10))[::-1]
assert h["plant_start_event"] == "bomb_beginplant" and h["h5_share_plant_starts_unfinished"]["n"] > 0
assert (ROOT / "data/derived/postplant_targets.json").stat().st_size < 200_000
import subprocess
old = json.loads(subprocess.run(["git", "show", "HEAD:data/derived/postplant_targets.json"], capture_output=True, text=True, check=True, cwd=ROOT).stdout)
assert "h_plant_moment" in old and all(o[k] == old[k] for k in old), [k for k in old if o[k] != old[k]]  # sections a-h, meta, ci_table unchanged
f = o["i_fights"]; walk(f, "i")
for s_ in leaves(f): assert 0 <= s_["lo"] <= s_["v"] <= s_["hi"] <= 1
for kd_ in f["kill_distance"].values():
    assert abs(sum(v["v"] for v in kd_["bin_share"].values()) - 1) < 1e-9 and all(v["n"] == kd_["n"] for v in kd_["bin_share"].values())
assert f["engagements"]["all_damage"]["n"] >= f["engagements"]["all_damage"]["n_kills_killer_hurt_victim"] > 0
for blk in [f["engagements_by_distance"]["all"]] + list(f["engagements_by_distance"]["by_first_hit_class"].values()):
    for b in blk.values():
        if b["n"]: assert 0 <= b["share_either_dies_within_3s_of_last_hurt"]["v"] <= 1 and b["share_either_dies_within_3s_of_last_hurt"]["n"] == b["n"]
assert sum(b["n"] for b in f["engagements_by_distance"]["all"].values()) <= f["engagements"]["gun_damage_only"]["n"]
dt = f["deaths_over_time"]; tot = sum(v["v"] for k_ in ("T_deaths", "CT_deaths") for v in dt[k_].values())
assert abs(tot - f["per_round"]["mean_deaths_total"]["v"]) < .05, tot
assert f["per_round"]["mean_kills_by_T"]["v"] + f["per_round"]["mean_kills_by_CT"]["v"] <= tot + .05
print("ok", n, tw / n, nt / n)
