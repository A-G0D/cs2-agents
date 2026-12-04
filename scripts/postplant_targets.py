# Post-plant (and pre-plant) behaviour targets from raw pro matches. usage: python3 scripts/postplant_targets.py
# writes data/derived/postplant_targets.json. Pure pyarrow + stdlib. Round/side/plant parsing mirrors scripts/pro_targets.py.
import pathlib, json, math, random, sys, os
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
ROOT = pathlib.Path(__file__).resolve().parent.parent
D = pathlib.Path(os.environ.get("CS1K") or ROOT / "data/cs1k/de_dust2")  # CS1K=<dir> overrides the match folder
TICK, STEP, ROUND_S, NB = 64, 16, 115, 300  # states sampled every 16 ticks (0.25 s); round clock 115 s from freeze end
EVC = ["tick", "round_idx", "event", "player_id", "attacker_id", "winner", "reason", "site", "has_defuser", "player_x", "player_y"]
STC = ["tick", "round_idx", "player_id", "team_num", "player_alive", "pos_x", "pos_y", "has_defuser"]
RNG = random.Random(0)

def wilson(k, n):
    p = k / n; z = 1.96; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return dict(v=p, n=n, k=k, lo=max(0.0, c - h), hi=min(1.0, c + h))
def share(xs):
    xs = list(xs); return wilson(sum(bool(x) for x in xs), len(xs))
def q(xs, p):
    xs = sorted(xs); i = (len(xs) - 1) * p; a = int(i); b = min(a + 1, len(xs) - 1)
    return xs[a] + (xs[b] - xs[a]) * (i - a)
def quart(groups):  # groups: list (per round) of value lists; bootstrap over rounds
    groups = [g for g in groups if g]
    flat = [x for g in groups for x in g]
    out = dict(n=len(flat), n_rounds=len(groups))
    boots = {p: [] for p in (.25, .5, .75)}
    for _ in range(NB):
        s = [x for g in (RNG.choice(groups) for _ in groups) for x in g]
        for p in boots: boots[p].append(q(s, p))
    for nm, p in (("q25", .25), ("q50", .5), ("q75", .75)):
        b = sorted(boots[p]); out[nm] = dict(v=q(flat, p), lo=b[int(.025 * NB)], hi=b[int(.975 * NB) - 1])
    return out
def mean_ci(xs):
    m = sum(xs) / len(xs); b = sorted(sum(RNG.choice(xs) for _ in xs) / len(xs) for _ in range(NB))
    return dict(v=m, n=len(xs), lo=b[int(.025 * NB)], hi=b[int(.975 * NB) - 1])

def match(d):
    ev = pq.read_table(d / "events.parquet", columns=EVC).to_pylist()
    fe = {}
    for e in ev:
        if e["event"] == "round_freeze_end": fe[e["round_idx"]] = min(fe.get(e["round_idx"], e["tick"]), e["tick"])
    by = {}
    for e in ev: by.setdefault(e["round_idx"], []).append(e)
    rounds, want = {}, set()
    for r, f in fe.items():
        es = by[r]; end = [e for e in es if e["event"] == "round_end"]
        if not end or end[0]["reason"] is None or end[0]["winner"] is None: continue
        pl = [e for e in es if e["event"] == "bomb_planted"]
        rounds[r] = dict(f=f, end=end[0], pl=pl[0] if pl else None, deaths=sorted((e for e in es if e["event"] == "player_death"), key=lambda e: e["tick"]),
                         defuse=[e for e in es if e["event"] == "bomb_defused"])
        want.update(range(f, f + 4))
        if pl: want.update(range(pl[0]["tick"], end[0]["tick"] + 1, STEP))
        want.update(e["tick"] for e in rounds[r]["defuse"][:1])
    st = pq.read_table(d / "states.parquet", columns=STC)
    st = st.filter(pc.is_in(st["tick"], pa.array(sorted(want), st.schema.field("tick").type))).to_pylist()
    team, snap = {}, {}
    for s in st:
        R = rounds.get(s["round_idx"])
        if R is None: continue
        if R["f"] <= s["tick"] <= R["f"] + 3 and s["team_num"] in (2, 3): team[(s["round_idx"], s["player_id"])] = s["team_num"]
        snap.setdefault((s["round_idx"], s["tick"]), []).append(s)
    out = []
    for r, R in rounds.items():
        end, pl, f = R["end"], R["pl"], R["f"]
        tm = lambda p: team.get((r, p))
        row = dict(m=d.name, r=r, tw=end["winner"] == "T", reason=end["reason"], planted=pl is not None)
        if pl:
            pt = pl["tick"]; bx, by_ = pl["player_x"], pl["player_y"]
            dsb = [e for e in R["deaths"] if e["tick"] < pt]
            ta = 5 - sum(tm(e["player_id"]) == 2 for e in dsb); ca = 5 - sum(tm(e["player_id"]) == 3 for e in dsb)
            ca_end = 5 - sum(tm(e["player_id"]) == 3 for e in R["deaths"] if e["tick"] <= end["tick"])
            row.update(pt=pt, ptime=(pt - f) / TICK, ta=ta, ca=ca, ca_end=ca_end, bx=bx, by=by_, site=pl["site"],
                       pre_deaths=[(e["tick"], tm(e["player_id"])) for e in dsb], f=f, endt=end["tick"])
            post = [e for e in R["deaths"] if pt < e["tick"] <= end["tick"]]
            row["fk"] = ((post[0]["tick"] - pt) / TICK, tm(post[0]["player_id"])) if post else None
            t400 = t500 = None
            for t in range(pt, end["tick"] + 1, STEP):
                ds = [math.hypot(s["pos_x"] - bx, s["pos_y"] - by_) for s in snap.get((r, t), []) if s["team_num"] == 3 and s["player_alive"]]
                if ds:
                    if t400 is None and min(ds) < 400: t400 = (t - pt) / TICK
                    if t500 is None and min(ds) < 500: t500 = (t - pt) / TICK
            row.update(t400=t400, t500=t500)
            row["tdist"] = {k: [math.hypot(s["pos_x"] - bx, s["pos_y"] - by_) for s in snap.get((r, pt + k * TICK), []) if s["team_num"] == 2 and s["player_alive"]] for k in (5, 10, 20)}
            if R["defuse"]:
                dfe = R["defuse"][0]; kit = dfe["has_defuser"]
                if kit is None:  # event lacks the flag: read the defuser's state at the defuse tick
                    ss = [s for s in snap.get((r, dfe["tick"]), []) if s["player_id"] == dfe["player_id"]]
                    kit = ss[0]["has_defuser"] if ss else None
                row["defuse"] = ((dfe["tick"] - pt) / TICK, kit)
        out.append(row)
    return out

def smoke(d):  # one match through every parser; key fields must be non-empty
    rs = match(d); p = [x for x in rs if x["planted"]]
    assert rs and p, "no rounds/plants"
    for k in ("ta", "ca", "ca_end", "bx", "by", "site", "ptime", "pre_deaths"): assert all(x[k] is not None for x in p), k
    assert any(x["fk"] for x in p) and any(x["t500"] is not None for x in p), "kill/CT-distance parsers empty"
    assert any(x["tdist"][5] for x in p), "T positions empty"
    print("smoke ok", d.name, len(rs), len(p), file=sys.stderr)

def clipd(x): return max(-3, min(3, x["ta"] - x["ca"]))
def split(rows, key):
    g = {}
    for x in rows: g.setdefault(key(x), []).append(x)
    return dict(sorted(g.items()))
def bins_left(x):
    s = ROUND_S - x["ptime"]
    return "<20" if s < 20 else "20-40" if s < 40 else "40-60" if s < 60 else "60+"

def main():
    ms = sorted(p for p in D.iterdir() if (p / "events.parquet").exists()); assert len(ms) == 64
    smoke(ms[0])
    rows = [x for d in ms for x in match(d)]
    pp = [x for x in rows if x["planted"]]
    o = dict(meta=dict(matches=len(ms), rounds=len(rows), postplant_rounds=len(pp), state_step_ticks=STEP, round_clock_s=ROUND_S, bootstrap=NB,
        notes="T/CT = team_num 2/3 at freeze end; diff = alive T - alive CT at plant, clipped to [-3,3]; 'touch' uses states every 0.25 s and alive CTs only; (a) only rounds with >=1 CT alive at plant"))
    o["pro_targets_def"] = dict(postplant_n=len(pp), postplant_t_win=share(x["tw"] for x in pp),
                                ct_no_touch=share(x["reason"] == "bomb_exploded" and x["ca_end"] > 0 for x in pp))
    # a
    a = [x for x in pp if x["ca"] >= 1]; nt = lambda x: x["t400"] is None
    o["a_ct_no_touch400"] = dict(all=share(map(nt, a)),
        by_diff={str(k): share(map(nt, g)) for k, g in split(a, clipd).items()},
        by_ct_alive={str(k): share(map(nt, g)) for k, g in split(a, lambda x: x["ca"]).items()},
        by_seconds_left={k: share(map(nt, g)) for k, g in split(a, bins_left).items()})
    # b
    k = [x for x in pp if x["fk"]]
    o["b_first_kill"] = dict(n_rounds_postplant=len(pp), n_with_kill=len(k), seconds=quart([[x["fk"][0]] for x in k]),
        t_dies_first_all=share(x["fk"][1] == 2 for x in k),
        t_dies_first_by_diff={str(d): share(x["fk"][1] == 2 for x in g) for d, g in split(k, clipd).items()},
        seconds_by_diff={str(d): quart([[x["fk"][0]] for x in g]) for d, g in split(k, clipd).items()})
    # c
    o["c_t_dist_to_bomb"] = {f"+{s}s": quart([x["tdist"][s] for x in pp]) for s in (5, 10, 20)}
    # d
    o["d_first_ct_within_500"] = dict(share_ever=share(x["t500"] is not None for x in pp),
        seconds=quart([[x["t500"]] for x in pp if x["t500"] is not None]),
        by_diff={str(d): dict(share_ever=share(x["t500"] is not None for x in g), seconds=quart([[x["t500"]] for x in g if x["t500"] is not None]))
                 for d, g in split(pp, clipd).items() if any(x["t500"] is not None for x in g)})
    # e
    de = [x["defuse"] for x in pp if "defuse" in x]
    o["e_defuse"] = dict(n_postplant=len(pp), seconds=quart([[s] for s, _ in de]), with_kit=share(kit for _, kit in de if kit is not None))
    assert all(kit is not None for _, kit in de)
    # f
    rs = sorted({x["reason"] for x in pp})
    o["f_reason_by_diff"] = {str(d): {r: share(x["reason"] == r for x in g) for r in rs} for d, g in split(pp, clipd).items()}
    o["f_reason_all"] = {r: share(x["reason"] == r for x in pp) for r in rs}
    # g
    g = {}
    for side, nm in ((2, "alive_T"), (3, "alive_CT")):
        g[nm] = {}
        for s in range(0, 120, 10):
            v = [5 - sum(1 for t, tm_ in x["pre_deaths"] if tm_ == side and t <= x["f"] + s * TICK) for x in pp if x["pt"] >= x["f"] + s * TICK]
            if v: g[nm][f"{s}s"] = mean_ci(v)
    g["deaths_before_plant_T"] = mean_ci([sum(1 for _, t in x["pre_deaths"] if t == 2) for x in pp])
    g["deaths_before_plant_CT"] = mean_ci([sum(1 for _, t in x["pre_deaths"] if t == 3) for x in pp])
    g["seconds_freeze_end_to_plant"] = quart([[x["ptime"]] for x in pp])
    o["g_preplant"] = g
    # item 3 table
    leaves = []
    def walk(n, path):
        if isinstance(n, dict):
            if "q50" in n: leaves.append((path + "/q50", dict(n["q50"], n=n["n"]))); return
            if "lo" in n and "hi" in n and "n" in n: leaves.append((path, n)); return
            for kk, v in n.items(): walk(v, path + "/" + kk)
    for sec in ("a_ct_no_touch400", "b_first_kill", "d_first_ct_within_500", "f_reason_by_diff"): walk(o[sec], sec)
    o["ci_table"] = [dict(stat=p, n=n["n"], width=n["hi"] - n["lo"], width_at_2526=(n["hi"] - n["lo"]) / math.sqrt(39.5), kind="share" if "k" in n else "median_s") for p, n in leaves
                     if p.endswith("/q50") or "k" in n]
    pathlib.Path(ROOT / "data/derived/postplant_targets.json").write_text(json.dumps(o, indent=0, default=float))
    print(len(json.dumps(o)), "bytes", len(o["ci_table"]), "ci rows")
main()
