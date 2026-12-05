# usage: python3 scripts/test_fit_shooting.py   (rc 0 = pass). Pass lines 1-5; line 6 is reported only.
import json, pathlib, re
R = pathlib.Path(__file__).resolve().parent.parent
S = json.load(open(R / "data/derived/shooting.json")); pp = json.load(open(R / "data/derived/postplant_targets.json"))["i_fights"]["engagements"]["gun_damage_only"]
O = ["victim_killed_by_attacker", "attacker_killed_by_victim", "victim_killed_by_other", "attacker_killed_by_other", "nobody_dies"]
n_all = S["overall"]["n"]
assert n_all == pp["n"], (n_all, pp["n"])                                                          # 1
anyd = 1 - S["overall"]["outcome_share"]["nobody_dies"]; ref = pp["share_either_dies_within_3s_of_last_hurt"]["v"]
assert abs(anyd - ref) <= 0.01, (anyd, ref)                                                         # 2
allc = [S["overall"]] + list(S["by_class"].values()) + list(S["cell"].values())
for c in allc: assert abs(sum(c["outcome_share"][o] for o in O) - 1) < 1e-6, c                      # 3
sts = [v for d in S["by_state"].values() for g in d.values() for v in g.values()]
for v in sts:
    if v["n"]: assert abs(sum(v["outcome_share"].values()) - 1) < 1e-6
assert all(isinstance(c["n"], int) for c in allc + sts)                                                   # 4
assert sum(c["n"] for c in S["cell"].values()) == n_all == sum(c["n"] for c in S["by_class"].values())
bad = re.compile(r"player|steam|hltv|76561", re.I)                                                  # 5
def walk(x):
    if isinstance(x, dict):
        for k, v in x.items(): assert not bad.search(str(k)), k; walk(v)
    elif isinstance(x, list): [walk(v) for v in x]
    elif isinstance(x, str): assert not bad.search(x), x
walk(S)
print("pass; n", n_all, "either-dies", round(anyd, 4), "vs", round(ref, 4), "split-half max/median instant", S["split_half"]["instant_kill_max"], S["split_half"]["instant_kill_median"], "nobody_dies", S["split_half"]["nobody_dies_max"], S["split_half"]["nobody_dies_median"])
