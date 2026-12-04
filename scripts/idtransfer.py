# Identity transfer: does a player's fitted profile recreate that player?  Within-match 10-way nearest-centroid identifier.
# Stage 1 (per match, subprocess): python scripts/idtransfer.py --cache DIR ; stage 2: python scripts/idtransfer.py
# Route gen = per-(slot,side) first-order Markov over places + empirical (dur,speed) per place, par-0 only. Aim gen = resample par-0 round aim vectors.
import glob, os, pickle, subprocess, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CACHE = f"{ROOT}/data/derived/idt"
FPS = 64; SITES = {"BombsiteA", "BombsiteB"}; TCAP = 100.0; K = 20; SDFLOOR = 0.2
AIM = ["yaw_q50", "yaw_q90", "yaw_q99", "flick", "walk", "jump"]


def segs_to_rd(segs, alive_s):
    """segs: [(place, enter_s, dur_s, mean_speed)] -> dict(first3, tsite, hist(dict), path20, alive_s)."""
    pl = [s for s in segs if s[0]]
    ts = next((s[1] for s in pl if s[0] in SITES), TCAP)
    h = {}
    for s in pl: h[s[0]] = h.get(s[0], 0) + 1
    p20 = sum(s[3] * max(0.0, min(s[1] + s[2], 20.0) - s[1]) for s in segs)
    return dict(first3=[s[0] for s in pl[:3]], tsite=min(ts, TCAP), hist=h, path20=p20, alive_s=alive_s, segs=segs)


def fit_profile(rows):
    """rows: par-0 round dicts of one (slot,side) -> Markov profile (transitions, (dur,spd) pool per place, starts, alive list)."""
    tr, pool, st = {}, {}, []
    for r in rows:
        sg = [s for s in r["segs"] if s[0]]
        if not sg: continue
        st.append(sg[0][0])
        for i, s in enumerate(sg):
            pool.setdefault(s[0], []).append((s[2], s[3]))
            if i + 1 < len(sg): tr.setdefault(s[0], []).append(sg[i + 1][0])
    return dict(tr=tr, pool=pool, st=st, alive=[r["alive_s"] for r in rows if r["segs"]])


def sample_round(prof, rng):
    """Stochastic route sample (not the mode): start ~ empirical, next place ~ empirical transitions, dwell/speed ~ empirical pair."""
    T = prof["alive"][rng.integers(len(prof["alive"]))]
    p = prof["st"][rng.integers(len(prof["st"]))]; t = 0.0; segs = []
    while t < T:
        pool = prof["pool"].get(p)
        if not pool: break
        d, v = pool[rng.integers(len(pool))]; d = min(d, T - t) if T - t > 0 else d
        segs.append((p, t, d, v)); t += d
        nx = prof["tr"].get(p)
        if not nx: break
        p = nx[rng.integers(len(nx))]
    return segs_to_rd(segs, T)


def vec(r, side_places, which):
    """Feature vector for a round dict; which in route/aim/both."""
    out = []
    if which in ("route", "both"):
        h = np.array([r["hist"].get(p, 0) for p in side_places], float)
        f3 = np.array([float(p in r["first3"]) for p in side_places])
        out += [r["tsite"], r["path20"], *h, *f3]
    if which in ("aim", "both"): out += list(r["aim"])
    return np.array(out, float)


def identify(train, test, nslot=10):
    """train/test: list of (slot, side, vec). z-score per side on train; nearest centroid (pooled over sides). -> predicted slot per test row."""
    mu, sd = {}, {}
    for s in ("T", "CT"):
        X = np.array([v for _, sd_, v in train if sd_ == s]); mu[s] = X.mean(0); sd[s] = np.maximum(X.std(0), SDFLOOR)
    z = lambda side, v: (v - mu[side]) / sd[side]
    cen = np.array([np.mean([z(sd_, v) for sl, sd_, v in train if sl == k], 0) for k in range(nslot)])
    return [int(np.argmin(((cen - z(sd_, v)) ** 2).sum(1))) for _, sd_, v in test]


def aim_feats(ay, walk, jump):
    """the per-round aim feature vector (order = AIM); shared by real rounds and synthetic tick sequences."""
    return [*np.percentile(ay, [50, 90, 99]), (ay > 5).mean(), np.mean(walk), np.mean(jump)]


def stage1(d):
    import duckdb, pandas as pd
    con = duckdb.connect(); con.execute("set memory_limit='1GB'; set threads=2")
    ev = con.sql(f"select tick,round_idx,event from '{d}/events.parquet' where event in ('round_freeze_end','round_end')").df()
    fe = ev[ev.event == "round_freeze_end"].set_index("round_idx").tick; re_ = ev[ev.event == "round_end"].groupby("round_idx").tick.min()
    tk = con.sql(f"""select s.tick,s.player_id slot,s.round_idx rd,s.pos_x x,s.pos_y y,s.vel_x,s.vel_y,s.last_place_name place,s.team_num,
        a.delta_yaw,a.walk,a.jump from '{d}/states.parquet' s join '{d}/actions.parquet' a using(tick,player_id)
        where s.player_alive and s.team_num in (2,3)""").df()
    tk["t0"] = tk.rd.map(fe); tk["t1"] = tk.rd.map(re_)
    tk = tk[(tk.tick >= tk.t0) & (tk.tick <= tk.t1)].sort_values(["rd", "slot", "tick"])
    tk["speed"] = np.hypot(tk.vel_x, tk.vel_y); tk["place"] = tk.place.fillna("").astype(str)
    order = {r: i for i, r in enumerate(sorted(tk.rd.unique()))}; out = []
    for (rd, slot), g in tk.groupby(["rd", "slot"], sort=False):
        if len(g) < FPS * 5: continue
        pc = g.place.values; run = np.r_[0, np.cumsum(pc[1:] != pc[:-1])]; rel = (g.tick.values - g.t0.values[0]) / FPS
        sp = g.speed.values; segs = []
        for k in range(run[-1] + 1):
            m = run == k; segs.append((pc[m][0], float(rel[m][0]), float(m.sum() / FPS), float(sp[m].mean())))
        ay = np.abs(g.delta_yaw.values)
        r = segs_to_rd(segs, float(rel[-1]))
        r.update(slot=int(slot), rd=int(rd), side="T" if g.team_num.iloc[0] == 2 else "CT", par=order[rd] % 2,
                 aim=aim_feats(ay, g.walk.values, g.jump.values))
        out.append(r)
    pickle.dump(out, open(f"{CACHE}/{os.path.basename(d)}.pkl", "wb"))
    print(os.path.basename(d), len(out), flush=True)


def mates_of(rows):
    side = {(r["rd"], r["slot"]): r["side"] for r in rows}
    ag = {}
    for (rd, s), sd_ in side.items():
        for s2 in range(10):
            if s2 != s and (rd, s2) in side: ag.setdefault((s, s2), []).append(side[(rd, s2)] == sd_)
    return {s: [s2 for s2 in range(10) if s2 != s and np.mean(ag.get((s, s2), [0])) > .5] for s in range(10)}


def match_scores(rows, places, rng, aimgen=None):
    """-> {which: {kind: [hit per test round]}} for kinds real, own, mate (hit = predicted == labelled slot)."""
    tr = [r for r in rows if r["par"] == 0]; te = [r for r in rows if r["par"] == 1]
    sp = {s: [p for p in places] for s in ("T", "CT")}
    prof = {(s, sd_): fit_profile([r for r in tr if r["slot"] == s and r["side"] == sd_]) for s in range(10) for sd_ in ("T", "CT")}
    aims = {(s, sd_): [r["aim"] for r in tr if r["slot"] == s and r["side"] == sd_] for s in range(10) for sd_ in ("T", "CT")}
    mates = mates_of(rows)
    sides = {s: [r["side"] for r in tr if r["slot"] == s] for s in range(10)}
    gen = {"own": [], "mate": []}
    for s in range(10):
        if not sides[s] or not all(prof[(s, sd_)]["st"] for sd_ in ("T", "CT") if sd_ in sides[s]): return None
        for k in range(K):
            src = s if k % 2 == 0 else (mates[s][(k // 2) % len(mates[s])] if mates[s] else s)
            for kind, who in (("own", s), ("mate", mates[s][k % len(mates[s])] if mates[s] else s)):
                ss = sides[who]; sd_ = ss[rng.integers(len(ss))]
                if not prof[(who, sd_)]["st"] or not aims[(who, sd_)]: continue  # aims only gates existence
                r = sample_round(prof[(who, sd_)], rng); a = aims[(who, sd_)]; r["aim"] = aimgen(who, r, rng) if aimgen else a[rng.integers(len(a))]
                gen[kind].append((s, sd_, r))
    res = {}
    for which in ("route", "aim", "both"):
        v = lambda r: vec(r, places, which)
        train = [(r["slot"], r["side"], v(r)) for r in te]  # identifier on par-1 only: disjoint from par-0 generator fit
        res[which] = {}
        for kind, rs in (("real", [(r["slot"], r["side"], r) for r in tr]), ("own", gen["own"]), ("mate", gen["mate"])):
            pr = identify(train, [(s, sd_, v(r)) for s, sd_, r in rs])
            res[which][kind] = [float(p == s) for p, (s, _, _) in zip(pr, rs)]
    return res


def boot(per_match, which, kind, B=2000, seed=0):
    """Match-bootstrap mean + 95% CI of pooled top-1. per_match: list of results dicts."""
    rng = np.random.default_rng(seed); a = [(sum(m[which][kind]), len(m[which][kind])) for m in per_match]
    idx = rng.integers(len(a), size=(B, len(a)))
    arr = np.array(a, float); bs = arr[idx].sum(1); est = bs[:, 0] / bs[:, 1]
    return arr[:, 0].sum() / arr[:, 1].sum(), np.percentile(est, 2.5), np.percentile(est, 97.5)


def boot_diff(per_match, which, k1, k2, B=2000, seed=1):
    rng = np.random.default_rng(seed)
    f = lambda k: np.array([(sum(m[which][k]), len(m[which][k])) for m in per_match], float)
    a, b = f(k1), f(k2); idx = rng.integers(len(a), size=(B, len(a)))
    d = a[idx].sum(1)[:, 0] / a[idx].sum(1)[:, 1] - b[idx].sum(1)[:, 0] / b[idx].sum(1)[:, 1]
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


def stage2():
    allrows = {os.path.basename(f)[:-4]: pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{CACHE}/*.pkl"))}
    cnt = {}
    for rows in allrows.values():
        for r in rows:
            for p in r["hist"]: cnt[p] = cnt.get(p, 0) + 1
    places = sorted(p for p, c in cnt.items() if c >= 30)
    rng = np.random.default_rng(0); per = []
    for m, rows in allrows.items():
        r = match_scores(rows, places, rng)
        if r: per.append(r)
    L = [f"idtransfer: {len(per)}/{len(allrows)} matches usable; within-match 10-way, chance 0.100; K={K}/player/kind; match-bootstrap 95% CI",
         "route gen = per-(slot,side) Markov over places + empirical (dur,speed) pairs, par-0 fit, stochastic; xy = place-to-place segments (path20 = sum speed*dur); aim gen = par-0 empirical round resample",
         "which  kind   top1   [95% CI]"]
    for w in ("route", "aim", "both"):
        for k in ("real", "own", "mate"):
            e, lo, hi = boot(per, w, k); L.append(f"{w:6s} {k+'-gen' if k != 'real' else 'real-par0':9s} {e:.3f} [{lo:.3f}, {hi:.3f}]")
        lo, hi = boot_diff(per, w, "own", "mate"); L.append(f"{w:6s} own-mate diff CI [{lo:.3f}, {hi:.3f}]")
        lo, _, _ = boot(per, w, "own"); L.append(f"{w:6s} own CI-lo {lo:.3f} vs chance 0.100 -> {'excl chance' if lo > .1 else 'overlaps'}")
    open(f"{ROOT}/idtransfer_result.txt", "w").write("DISJOINT (no leak): identifier trained on real par-1; generators fit on par-0; ceiling = real par-0 under par-1 identifier\n" + "\n".join(L) + "\n\n=== LEAKY earlier run (identifier trained on par-0 = generator fit data; own-gen inflated, do not use) ===\n" + open(f"{ROOT}/data/derived/idt_leaky.txt").read()); print("\n".join(L))


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    if "--cache" in sys.argv: stage1(sys.argv[-1])
    else:
        for d in sorted(glob.glob(f"{ROOT}/data/cs1k/de_dust2/*")):
            if not os.path.exists(f"{CACHE}/{os.path.basename(d)}.pkl"):
                subprocess.run(["nice", sys.executable, __file__, "--cache", d], check=True)
        stage2()
