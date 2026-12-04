# usage: nice uv run --with duckdb --with pandas --with numpy scripts/plan_route.py
# Planner: predict even-round opening route of a (match,slot,side) from its odd-round routes.
import pathlib, collections, math, duckdb, numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC, W, A, CELL = ROOT / "data/cs1k/de_dust2", 1280, 2.0, 128
def routes(m):
    c = duckdb.connect(); c.execute("SET memory_limit='1GB'; SET threads=2")
    d = SRC / m
    fe = dict(c.execute(f"select round_idx,min(tick) from '{d}/events.parquet' where event='round_freeze_end' group by 1").fetchall())
    df = c.execute(f"""select s.round_idx r,s.player_id p,s.team_num t,s.tick,s.pos_x x,s.pos_y y,s.last_place_name n
        from '{d}/states.parquet' s where s.player_alive order by 2,1,4""").fetchdf()
    rank = {r: i for i, r in enumerate(sorted(fe))}
    out = {}
    for (r, p, t), g in df.groupby(["r", "p", "t"], sort=False):
        if r not in fe: continue
        g = g[(g.tick >= fe[r]) & (g.tick < fe[r] + W)]
        if len(g) < 64: continue
        pl = []
        for n in g.n:
            if n and (not pl or pl[-1] != n) and n not in pl: pl.append(n)
        sp = np.hypot(np.diff(g.x.values), np.diff(g.y.values)) * 64
        hold, run = "none", 0
        for i, s in enumerate(sp):
            run = run + 1 if s < 30 else 0
            if run >= 32: j = i - 31; hold = (int(g.x.values[j] // CELL), int(g.y.values[j] // CELL)); break
        out[(int(p), int(t)), rank[r]] = (tuple(pl[:4]), hold)
    return out
def smooth(cnt, prior, V):
    n = sum(cnt.values()); return lambda r: (cnt.get(r, 0) + A * prior(r)) / (n + A)
def main():
    R = {m.name: routes(m.name) for m in sorted(SRC.iterdir()) if m.is_dir()}
    allc = collections.Counter(v for d in R.values() for (u, k), v in d.items() if k % 2 == 0)  # odd-numbered rounds (0-based even = 1st,3rd..)
    V = len(set(v for d in R.values() for v in d.values())) + 1
    N = sum(allc.values()); prior = lambda r: (allc.get(r, 0) + .5) / (N + .5 * V)
    vocab = list(allc)
    global A  # alpha by leave-one-out CV over each unit's odd (train) rounds only; even rounds untouched
    loo = {}
    for a in (.25, .5, 1, 2, 4, 8, 16, 32):
        A = a; t = 0.0
        for d in R.values():
            us = collections.defaultdict(list)
            for ((p, tm), k), v in d.items():
                if k % 2 == 0: us[(p, tm)].append(v)
            for h in us.values():
                for i, r in enumerate(h):
                    if len(h) > 1: t -= math.log(smooth(collections.Counter(h[:i] + h[i+1:]), prior, V)(r))
        loo[a] = t
    A = min(loo, key=loo.get)
    res = {k: collections.defaultdict(list) for k in "abc"}
    for m, d in R.items():
        units = collections.defaultdict(lambda: ([], []))
        for ((p, t), k), v in d.items(): units[(p, t)][k % 2].append(v)  # [0]=odd-game rounds (train), [1]=even (test)
        for (p, t), (tr, te) in units.items():
            mates = sorted(q for (q, tt) in units if tt == t and q != p)
            if not te or not tr and not mates: continue
            mt = units[(mates[(sorted(mates + [p]).index(p)) % len(mates)], t)][0] if mates else []
            for key, hist in (("a", tr), ("b", []), ("c", mt)):
                f = smooth(collections.Counter(hist), prior, V)
                best = max(vocab, key=f)
                for r in te:
                    res[key][m].append((best == r, -math.log(f(r))))
    ms = sorted(R); rng = np.random.default_rng(0)
    L = [f"alpha CV (leave-one-out on odd rounds, total nll): {({k: round(v, 1) for k, v in loo.items()})} -> A={A}", "Planner: predict even-round route (first 4 distinct places + first hold cell, first 20s) per (match,slot,side)",
         f"matches {len(ms)}; prior from odd rounds of all units, A={A}; hold cell {CELL}u; 'none' = no hold", ""]
    for key, name in (("a", "a unit odd-round freq + prior"), ("b", "b global prior"), ("c", "c teammate odd freq + prior")):
        per = np.array([[np.sum([x[0] for x in res[key][m]]), np.sum([x[1] for x in res[key][m]]), len(res[key][m])] for m in ms if res[key][m]], float)
        def agg(P): return P[:, 0].sum() / P[:, 2].sum(), P[:, 1].sum() / P[:, 2].sum()
        bs = np.array([agg(per[rng.integers(0, len(per), len(per))]) for _ in range(1000)])
        a0, l0 = agg(per); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        L.append(f"{name}: n={int(per[:,2].sum())} top1 {a0:.3f} [{lo[0]:.3f},{hi[0]:.3f}] logloss {l0:.3f} [{lo[1]:.3f},{hi[1]:.3f}]")
    print("\n".join(L)); (ROOT / "plan_route_result.txt").write_text("\n".join(L) + "\n")
main()
