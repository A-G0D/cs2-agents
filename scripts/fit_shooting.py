# Shot-level gun-fight fit. usage: uv run -q --with duckdb --with numpy --with pandas python -I scripts/fit_shooting.py
# writes data/derived/shooting.json + results/shooting_result.txt. Fight definition is imported from postplant_targets.py.
import sys, types, json, pathlib, bisect, time, statistics
import duckdb, numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent
# postplant_targets needs pyarrow (not installed, no new libraries): tiny duckdb-backed stand-in for the 4 calls fights() makes
class T:
    def __init__(s, c): s.c = c; s.schema = s
    def field(s, k): return s
    type = None
    def __getitem__(s, k): return s.c[k]
    def filter(s, m): return T({k: [x for x, y in zip(v, m) if y] for k, v in s.c.items()})
    def to_pylist(s): return [dict(zip(s.c, r)) for r in zip(*s.c.values())]
def read_table(p, columns): 
    r = duckdb.connect().execute(f"select {','.join(columns)} from '{p}'"); return T(dict(zip(columns, map(list, zip(*r.fetchall())))))
pa = types.ModuleType("pyarrow"); pa.array = lambda v, t=None: v; pq = types.ModuleType("pyarrow.parquet"); pq.read_table = read_table
pc = types.ModuleType("pyarrow.compute"); pc.is_in = lambda col, vals: (lambda S: [x in S for x in col])(set(vals))
pa.parquet, pa.compute = pq, pc
sys.modules.update({"pyarrow": pa, "pyarrow.parquet": pq, "pyarrow.compute": pc})
sys.path.insert(0, str(ROOT / "scripts"))
# postplant_targets calls main() at import (rewrites its own json), so exec it without that last line
P = types.ModuleType("P"); P.__dict__["__file__"] = str(ROOT / "scripts/postplant_targets.py")
exec((ROOT / "scripts/postplant_targets.py").read_text().rstrip().removesuffix("main()"), P.__dict__)
D = ROOT / "data/cs1k/de_dust2"; TICK = 64; DB = P.DB; LEAD = 8; STILL = 8.0
OUTS = ["victim_killed_by_attacker", "attacker_killed_by_victim", "victim_killed_by_other", "attacker_killed_by_other", "nobody_dies"]

def match_fights(d):
    con = duckdb.connect(); con.execute("set threads=2")
    st = con.sql(f"select tick,player_id p,pos_x x,pos_y y,duck_amount du,is_scoped sc,ammo_clip am,active_weapon_id w from '{d}/states.parquet' where player_alive").fetchall()
    S = {(p, t): (x, y, du, sc, am, w) for t, p, x, y, du, sc, am, w in st}
    out = []
    for x in P.fights(d):
        want = P.engs([x], True); mine = []
        g = {}
        for h in sorted(x["hurts"], key=lambda h: h[0]):
            if not h[4]: g.setdefault(frozenset((h[1], h[2])), []).append(h)
        for pair, hs in g.items():
            cs = [[hs[0]]]
            for h in hs[1:]: (cs[-1].append(h) if h[0] - cs[-1][-1][0] <= 3 * TICK else cs.append([h]))
            for c in cs:
                t0, tl = c[0][0], c[-1][0]; A, V = c[0][1], c[0][2]
                dd = sorted((e for e in x["deaths"] if t0 <= e[0] <= tl + 3 * TICK and e[1] in pair), key=lambda e: e[0])
                if not dd: oc, tk = "nobody_dies", None
                elif dd[0][1] == V: oc, tk = ("victim_killed_by_attacker" if dd[0][2] == A else "victim_killed_by_other"), dd[0][0]
                else: oc, tk = ("attacker_killed_by_victim" if dd[0][2] == V else "attacker_killed_by_other"), dd[0][0]
                a1, a0 = S.get((A, t0)), S.get((A, t0 - LEAD));
                shots = sum(max(0, S[A, t - 1][4] - S[A, t][4]) for t in range(t0 - LEAD + 1, tl + 1) if (A, t) in S and (A, t - 1) in S and S[A, t][5] == S[A, t - 1][5] and None not in (S[A, t][4], S[A, t - 1][4]))
                mine.append(dict(cls=P.WCLS.get(c[0][6], "other"), bin=P.DBL[bisect.bisect_right(DB, c[0][5]) - 1] if c[0][5] is not None else "na",
                    moving=bool(a1 and a0 and np.hypot(a1[0] - a0[0], a1[1] - a0[1]) > STILL), crouch=bool(a1 and a1[2] > 0.5), scoped=bool(a1 and a1[3]),
                    d1=c[0][3], hits=len(c), ahits=sum(h[1] == A for h in c), shots=shots, secs=(tl - t0) / TICK, out=oc, tk=None if tk is None else (tk - t0) / TICK,
                    both=len({h[1] for h in c}) == 2, hp=sum(h[3] for h in c if h[1] == A), back=any(h[1] == V for h in c)))
                mine[-1]["dist"] = c[0][5]; mine[-1]["hpall"] = sum(h[3] for h in c)
        assert [(m["dist"], m["hpall"], m["secs"]) for m in mine] == [(w["dist"], w["hp"], w["secs"]) for w in want], "fight mismatch vs engs()"
        out += mine
    return out

def sh(F, k=None): return {o: sum(f["out"] == o for f in F) / len(F) for o in OUTS}
def stats(F):
    n = len(F)
    if not n: return dict(n=0, sparse=True)
    ks = [f["tk"] for f in F if f["out"] == OUTS[0]]; bo = [f for f in F if f["both"]]; nd = [f for f in F if f["out"] == "nobody_dies"]
    sp = sum(f["shots"] for f in F)
    return dict(n=n, sparse=n < 30, outcome_share=sh(F), instant_kill_share=sum(f["out"] == OUTS[0] and f["tk"] == 0 for f in F) / n,
        first_hit_dmg_mean=float(np.mean([f["d1"] for f in F])), hits_per_fight_mean=float(np.mean([f["hits"] for f in F])),
        hit_rate=sum(f["ahits"] for f in F) / sp if sp else None, secs_to_kill_median=float(np.median(ks)) if ks else None,
        secs_to_kill_p90=float(np.percentile(ks, 90)) if ks else None, n_both_hit=len(bo),
        first_hitter_win_share_both_hit=sum(f["out"] == OUTS[0] for f in bo) / len(bo) if bo else None,
        nobody_dies_victim_hp_lost_mean=float(np.mean([f["hp"] for f in nd])) if nd else None,
        nobody_dies_victim_hit_back_share=sum(f["back"] for f in nd) / len(nd) if nd else None)
def cells(F):
    cl = sorted({f["cls"] for f in F}); bins = sorted({f["bin"] for f in F}, key=str); o = dict(overall=stats(F), by_class={}, cell={}, by_state={})
    for c in cl:
        Fc = [f for f in F if f["cls"] == c]; o["by_class"][c] = stats(Fc)
        o["by_state"][c] = {nm: {("yes" if v else "no"): dict(n=len(G), sparse=len(G) < 30, outcome_share=sh(G) if G else None) for v in (False, True) for G in [[f for f in Fc if f[k] == v]]} for nm, k in (("moving", "moving"), ("crouched", "crouch"), ("scoped", "scoped"))}
        for b in bins:
            G = [f for f in Fc if f["bin"] == b]
            if G: o["cell"][f"{c}|{b}"] = stats(G)
    return o
def smoke(d):
    F = match_fights(d); assert F and all(f["shots"] >= 0 for f in F)
    for k in ("cls", "bin", "d1", "hits", "secs", "out"): assert all(f[k] is not None for f in F), k
    assert {f["out"] for f in F} >= {OUTS[0], OUTS[4]} and any(f["shots"] for f in F) and any(f["moving"] for f in F) and any(f["tk"] for f in F), "parsers empty"
    print("smoke ok", d.name, len(F), file=sys.stderr)

def main():
    t = time.time(); ms = sorted(p for p in D.iterdir() if (p / "events.parquet").exists()); assert len(ms) == 64
    if "--smoke" in sys.argv: return smoke(ms[0])
    smoke(ms[0]); per = [match_fights(d) for d in ms]; F = [f for m in per for f in m]
    o = cells(F); half = [cells([f for i, m in enumerate(per) if i % 2 == h for f in m]) for h in (0, 1)]
    dif = {}
    for k, c in o["cell"].items():
        if c["sparse"]: continue
        a, b = (h["cell"].get(k) for h in half)
        if a and b: dif[k] = dict(instant_kill_abs_diff=abs(a["instant_kill_share"] - b["instant_kill_share"]), nobody_dies_abs_diff=abs(a["outcome_share"]["nobody_dies"] - b["outcome_share"]["nobody_dies"]), n_even=a["n"], n_odd=b["n"])
    ik = [v["instant_kill_abs_diff"] for v in dif.values()]; nb = [v["nobody_dies_abs_diff"] for v in dif.values()]
    o["split_half"] = dict(cells=dif, instant_kill_max=max(ik), instant_kill_median=float(np.median(ik)), nobody_dies_max=max(nb), nobody_dies_median=float(np.median(nb)))
    o["meta"] = dict(matches=len(ms), dist_bins=DB, note=(
        "Fight = postplant_targets.engs(gun_damage_only): hurts between one opposing pair, gaps <= 3 s, grenade damage dropped; checked equal to engs() per round. "
        "Attacker = first hitter. Weapon class of the first hit's weapon (WCLS from postplant_targets; knife and others = 'other'); bin 'na' = no logged distance. "
        "Outcome = the earliest death of either fighter in [first hit, last hit + 3 s]; killer not the other fighter = by_other. "
        f"SHOT = one round leaving the shooter's clip: sum of per-tick drops of ammo_clip from {LEAD} ticks before the first hit to the last hit, only between ticks with the same active weapon (increases = reloads/switches ignored); fire action not used. "
        "hit_rate = sum of hits by the first hitter / sum of shots. "
        f"Moving = shooter moved > {STILL:g} units over the 8 ticks before the first hit; crouched = duck_amount > 0.5; scoped = is_scoped. "
        "Instant kill = victim_killed_by_attacker with the death on the first-hit tick. hit_rate numerator = hits by the first hitter only. Missing state at first hit or 8 ticks earlier counts as still/standing/unscoped. Win share = victim_killed_by_attacker / fights where both hit. cell n < 30 = sparse."))
    (ROOT / "data/derived").mkdir(exist_ok=True); (ROOT / "results").mkdir(exist_ok=True)
    json.dump(o, open(ROOT / "data/derived/shooting.json", "w"), indent=1)
    fm = lambda v: "  -  " if v is None else f"{v:.3f}"
    L = [o["meta"]["note"], "", "cell                     n  sparse  " + " ".join(x[:9] for x in OUTS) + "  instant  hit_rate  kill_s_med  kill_s_p90"]
    for nm, c in [("OVERALL", o["overall"])] + [(k, v) for k, v in o["by_class"].items()] + list(o["cell"].items()):
        L.append(f"{nm:22s}{c['n']:6d}  {'SPARSE' if c['sparse'] else '      '}  " + " ".join(f"{c['outcome_share'][x]:9.3f}" for x in OUTS) + f"  {c['instant_kill_share']:.3f}  {fm(c['hit_rate'])}  {fm(c['secs_to_kill_median'])}  {fm(c['secs_to_kill_p90'])}")
    L += ["", "state splits (share victim_killed_by_attacker, n) per class"]
    for c, d in o["by_state"].items():
        L.append(c + ": " + "; ".join(f"{k} {y}: {v['outcome_share'][OUTS[0]]:.3f} (n={v['n']})" for k, s in d.items() for y, v in s.items() if v["n"]))
    s = o["split_half"]; L += ["", f"split-half instant-kill abs diff max {s['instant_kill_max']:.4f} median {s['instant_kill_median']:.4f}; nobody_dies max {s['nobody_dies_max']:.4f} median {s['nobody_dies_median']:.4f} over {len(dif)} cells", f"wall seconds {time.time() - t:.0f}"]
    (ROOT / "results/shooting_result.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
main()
