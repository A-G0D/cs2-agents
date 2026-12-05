# Checks data/derived/shots.json (stdlib only). rc 0 = structure ok; a failed validity line is reported, not an error.
import json, pathlib
O = json.load(open(pathlib.Path(__file__).resolve().parent.parent / "data/derived/shots.json"))
THR = dict(V1=0.95, V2=0.85, V3a=0.85, V3b=0.80)
for k, t in THR.items():
    v = O["validity"][k]; assert v["threshold"] == t and isinstance(v["n"], int) and v["n"] > 0 and 0 <= v["value"] <= 1, k
    assert v["pass"] == (v["value"] >= t), k
    assert v["pass"], k
    print(k, "PASS" if v["pass"] else "FAIL", round(v["value"], 4), "need", t, "n", v["n"])
v = O["validity"]["V4"]; assert v["threshold"] == 0.05 and v["n"] > 0 and v["pass"] and v["value"] <= 0.05, "V4"; print("V4 PASS", round(v["value"], 4), "n", v["n"])
cells = [0]
def walk(o, path=""):
    if isinstance(o, dict):
        if "p" in o:
            assert isinstance(o["n"], int) and o["sparse"] == (o["n"] < 30), path; assert (o["p"] is None) == (o["n"] == 0), path; cells[0] += 1
        for k, v in o.items(): walk(v, path + "/" + k)
    elif isinstance(o, list):
        for i, v in enumerate(o): walk(v, f"{path}[{i}]")
walk(O["tables"]); walk(O["tables_simple_rule"])
assert cells[0] > 200, cells
for t in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10"): assert O["tables"][t], t
assert O["tables"]["T9"]["by_end"] and O["tables"]["T8"]["by_response"]
print("ok", cells[0], "cells all carry n")
# ---- stage 2 (K tables) checks, appended
import subprocess, sys
def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items(): yield from flat(v, p + "/" + k)
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from flat(v, f"{p}[{i}]")
    else: yield p, o
K = O["tables"]; a1 = {c: sum(x["hit"]["n"] for x in K["K1a"][c]["all"].values()) for c in K["K1a"]}
for c in a1: t5 = K["T5"][c]; assert abs(a1[c] - (t5["n_train"] + t5["n_test"])) <= 0.01 * max(1, t5["n_train"] + t5["n_test"]), ("W2", c); print("W2", c, a1[c], t5["n_train"] + t5["n_test"])
sr = K["K2"]["top_speed_p95_by_class_held"]["rifle"]["standing"]["p95"]; print("W3 rifle standing p95", sr); assert 200 <= sr <= 260, "W3 speed column misread"
for c, r in K["K3"].items():
    n3 = 0
    for d_ in r.values():
        for x in d_.values(): assert x["p"] is None or 0 <= x["p"] <= 1, "W4"; n3 += x["n"]
    assert n3 == a1[c], ("W4", c, n3, a1[c]); print("W4", c, n3)
print("stage 2 ok")
# M1/K1d/M2/M3
for k in ("M1", "K1d", "M2", "M3"): assert k in K, k
for k, v in K["M3"].items(): assert v["n"] == sum(v["counts"].values()) and (v["n"] == 0 or abs(sum(v["shares"].values()) - 1) < 1e-6), ("M3", k)
assert sum(K["M2"][k]["n"] for k in K["M2"]) == K["K5"]["a"]["n_gaps"] == 1767, "M2 total"
for a_ in ("moved", "stayed"):
    g_ = [K["M2"][f"{a_}_sight_{b_}"] for b_ in ("broken", "kept")]; k5_ = K["K5"]["b"][a_]
    assert sum(x["n"] for x in g_) == k5_["n"] and sum(x["hits_taken_per_s"]["hits"] for x in g_) == k5_["hits_taken_per_s"]["hits"] and sum(x["next_first_shot_hit"]["k"] for x in g_) == k5_["next_first_shot_hit"]["k"], ("M2 margin", a_)
assert K["K1d"]["rifle"]["n_train"] > 0 and "T5c" in K and "K1c" in K
print("M stage ok")
# M2b / M3_fixed
for k in ("M2b", "M3_fixed", "M3_kills"): assert k in K, k
for k, v in K["M3_fixed"].items(): assert v["n"] == sum(v["counts"].values()) and (v["n"] == 0 or abs(sum(v["shares"].values()) - 1) < 1e-6), ("M3_fixed", k)
for a_ in ("moved", "stayed"):
    r_ = K["M2b"]["k5_hit_sources"][a_]; assert r_["k5_hits"] == K["K5"]["b"][a_]["hits_taken_per_s"]["hits"] and r_["k5_hits"] == sum(v for k, v in r_.items() if k != "k5_hits"), ("M2b", a_)
    assert K["M2b"]["all_pauses"][a_]["n_pauses"] == K["K5"]["b"][a_]["n"] and K["M2b"]["pre_fight_pauses"][a_]["n_pauses"] <= K["M2b"]["all_pauses"][a_]["n_pauses"]
print("M2b stage ok")
