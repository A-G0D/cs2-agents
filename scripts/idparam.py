# Parametric aim/handling model per player (fit on par-0), tick-level sampler, identity transfer rerun.
# usage: idparam.py --stats DIR (per match, subprocess) ; idparam.py (fit + transfer + CSV + append result)
import glob, os, pickle, subprocess, sys
import numpy as np
import idtransfer as I

FPS = I.FPS; THR = 5.0
PN = ["p0", "mu1", "sd1", "mu2", "sd2", "flick_rate", "flick_len", "walk_m", "jump_rate", "jump_len",
      "duck_rate", "duck_len", "shots_s", "burst_len", "awp"]  # 15 numbers/player (walk concentration + flick weight are derived/global)
ON = lambda b: int((b & ~np.r_[False, b[:-1]]).sum())


def round_stats(ay, walk, jump, duck, fire, scoped):
    """sufficient statistics of one round's tick arrays (ay = |delta yaw|)."""
    ay = np.asarray(ay, float); fl = ay > THR; lo = ay[~fl]; z = lo <= 1e-9; l1 = np.log(lo[~z]); l2 = np.log(ay[fl])
    b = lambda x: np.asarray(x, bool)
    return dict(n=len(ay), n0=int(z.sum()), n1=len(l1), s1=l1.sum(), q1=(l1 ** 2).sum(), n2=len(l2), s2=l2.sum(), q2=(l2 ** 2).sum(),
                fl_on=ON(fl), fl_t=int(fl.sum()), walk=int(b(walk).sum()), jump=int(b(jump).sum()), jump_on=ON(b(jump)),
                duck=int(b(duck).sum()), duck_on=ON(b(duck)), fire=int(b(fire).sum()), fire_on=ON(b(fire)), scoped=int(b(scoped).sum()))


def _sum(rs, k): return float(sum(r[k] for r in rs))


def fit_aim(rs, allrs, kt=2000., kr=30., kl=5.):
    """rs: round_stats of one player; allrs: of the whole match (shrinkage target). -> dict PN + walk_k."""
    S = lambda k: _sum(rs, k); G = lambda k: _sum(allrs, k)
    n, N = S("n"), G("n"); sec, SEC = n / FPS, N / FPS
    rate = lambda on: (S(on) + kr * G(on) / SEC) / (sec + kr)           # gamma-Poisson shrink to global
    ln = lambda t, on: (S(t) + kl * G(t) / max(G(on), 1)) / (S(on) + kl)  # mean run length, shrunk
    mom = lambda sk, qk, nk: (S(sk) / max(S(nk), 1), np.sqrt(max(S(qk) / max(S(nk), 1) - (S(sk) / max(S(nk), 1)) ** 2, 1e-6)))
    mu1, sd1 = mom("s1", "q1", "n1"); mu2, sd2 = mom("s2", "q2", "n2")
    f = np.array([r["walk"] / r["n"] for r in allrs]); m = f.mean(); wk = float(np.clip(m * (1 - m) / max(f.var(), 1e-9) - 1, 2, 200))
    sh = lambda k: (S(k) + kt * G(k) / N) / (n + kt)
    return dict(p0=S("n0") / max(S("n0") + S("n1"), 1), mu1=mu1, sd1=sd1, mu2=mu2, sd2=sd2, flick_rate=rate("fl_on"), flick_len=ln("fl_t", "fl_on"),
                walk_m=sh("walk"), jump_rate=rate("jump_on"), jump_len=ln("jump", "jump_on"), duck_rate=rate("duck_on"), duck_len=ln("duck", "duck_on"),
                shots_s=rate("fire_on"), burst_len=ln("fire", "fire_on"), awp=sh("scoped"), walk_k=wk)


def _runs(n, rate, mlen, rng):
    """bool array: onsets Poisson(rate/s), geometric length with mean mlen ticks."""
    out = np.zeros(n + 1, bool)
    for s in np.flatnonzero(rng.random(n) < rate / FPS): out[s:s + rng.geometric(1 / max(mlen, 1.0))] = True
    return out[:n]


def sample_ticks(P, n, rng):
    """parameters -> tick-level action sequences (n ticks)."""
    fl = _runs(n, P["flick_rate"], P["flick_len"], rng)
    ay = np.where(rng.random(n) < P["p0"], 0.0, np.exp(rng.normal(P["mu1"], P["sd1"], n)))
    ay = np.where(fl, np.exp(rng.normal(P["mu2"], P["sd2"], n)), ay)
    k = P.get("walk_k", 50.); w = rng.beta(max(P["walk_m"], 1e-3) * k, max(1 - P["walk_m"], 1e-3) * k)
    return dict(ay=ay, walk=rng.random(n) < w, jump=_runs(n, P["jump_rate"], P["jump_len"], rng), duck=_runs(n, P["duck_rate"], P["duck_len"], rng),
                fire=_runs(n, P["shots_s"], P["burst_len"], rng), scoped=rng.random(n) < P["awp"])


def stats_stage(d):
    import duckdb
    con = duckdb.connect(); con.execute("set memory_limit='1GB'; set threads=2")
    ev = con.sql(f"select tick,round_idx,event from '{d}/events.parquet' where event in ('round_freeze_end','round_end')").df()
    fe = ev[ev.event == "round_freeze_end"].set_index("round_idx").tick; re_ = ev[ev.event == "round_end"].groupby("round_idx").tick.min()
    order = {r: i for i, r in enumerate(sorted(fe.index.intersection(re_.index)))}
    tk = con.sql(f"""select s.tick,s.player_id slot,s.round_idx rd,s.is_scoped sc,a.delta_yaw,a.walk,a.jump,a.duck,a.fire from '{d}/states.parquet' s
        join '{d}/actions.parquet' a using(tick,player_id) where s.player_alive and s.team_num in (2,3)""").df()
    tk = tk[tk.rd.map(order).fillna(1) % 2 == 0]; tk["t0"] = tk.rd.map(fe); tk["t1"] = tk.rd.map(re_)
    tk = tk[(tk.tick >= tk.t0) & (tk.tick <= tk.t1)].sort_values(["rd", "slot", "tick"]); out = {}
    for (rd, slot), g in tk.groupby(["rd", "slot"], sort=False):
        if len(g) < FPS * 5: continue
        out[(int(rd), int(slot))] = round_stats(np.abs(g.delta_yaw.values), g.walk.values, g.jump.values, g.duck.values, g.fire.values, g.sc.fillna(False).values)
    pickle.dump(out, open(f"{PC}/{os.path.basename(d)}.pkl", "wb")); print(os.path.basename(d), len(out), flush=True)


PC = f"{I.ROOT}/data/derived/idt_params"


def run():
    import pandas as pd
    allrows = {os.path.basename(f)[:-4]: pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{I.CACHE}/*.pkl"))}
    cnt = {}
    for rows in allrows.values():
        for r in rows:
            for p in r["hist"]: cnt[p] = cnt.get(p, 0) + 1
    places = sorted(p for p, c in cnt.items() if c >= 30)
    rng = np.random.default_rng(0); per = []; recs = []
    for m, rows in allrows.items():
        st = pickle.load(open(f"{PC}/{m}.pkl", "rb")); allrs = list(st.values())
        PP = {s: fit_aim([v for (rd, sl), v in st.items() if sl == s], allrs) for s in range(10) if any(sl == s for _, sl in st)}
        def aimgen(who, r, rg):
            P = PP.get(who) or PP[next(iter(PP))]
            t = sample_ticks(P, max(int(r["alive_s"] * FPS), FPS), rg)
            return I.aim_feats(t["ay"], t["walk"], t["jump"])
        res = I.match_scores(rows, places, rng, aimgen)
        if res: per.append(res)
        t0 = [r for r in rows if r["par"] == 0]
        for s, P in PP.items():
            rr = [r for r in t0 if r["slot"] == s]; pf = I.fit_profile(rr) if rr else dict(tr={}, pool={}, st=[], alive=[])
            sg = [x for r in rr for x in r["segs"] if x[0]]
            recs.append(dict(match=m, player=s, n_rounds_par0=len(rr), route_n_places=len(pf["pool"]), route_n_transitions=sum(map(len, pf["tr"].values())),
                             route_start_top=max(set(pf["st"]), key=pf["st"].count) if pf["st"] else "", route_alive_s=float(np.mean(pf["alive"])) if pf["alive"] else np.nan,
                             route_dwell_s=float(np.mean([x[2] for x in sg])) if sg else np.nan, route_speed=float(np.mean([x[3] for x in sg])) if sg else np.nan,
                             **{k: P[k] for k in PN}, walk_k=P["walk_k"]))
    pd.DataFrame(recs).to_csv(f"{I.ROOT}/data/derived/player_params.csv", index=False)
    L = [f"\n=== PARAMETRIC AIM ({len(PN)} aim params/player, listed {PN}; {len(recs)} (match,player) rows -> data/derived/player_params.csv) ===",
         f"{len(per)}/{len(allrows)} matches usable; aim gen = lognormal-2 yaw + flick Poisson + Beta walk + Poisson jump/duck/fire + awp, sampled to ticks, features by I.aim_feats; K={I.K}",
         "which  kind   top1   [95% CI]"]
    for w in ("aim", "both"):
        for k in ("real", "own", "mate"):
            e, lo, hi = I.boot(per, w, k); L.append(f"{w:6s} {k+'-gen' if k != 'real' else 'real-par0':9s} {e:.3f} [{lo:.3f}, {hi:.3f}]")
        lo, hi = I.boot_diff(per, w, "own", "mate"); L.append(f"{w:6s} own-mate diff CI [{lo:.3f}, {hi:.3f}]")
    open(f"{I.ROOT}/idtransfer_result.txt", "a").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    os.makedirs(PC, exist_ok=True)
    if "--stats" in sys.argv: stats_stage(sys.argv[-1])
    else:
        for d in sorted(glob.glob(f"{I.ROOT}/data/cs1k/de_dust2/*")):
            if not os.path.exists(f"{PC}/{os.path.basename(d)}.pkl"):
                subprocess.run(["nice", sys.executable, __file__, "--stats", d], check=True)
        run()
