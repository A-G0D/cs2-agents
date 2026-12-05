# Per-shot gun-fight mechanics. usage (one match only: add --smoke):
#   uv run -q --with duckdb --with numpy --with pandas python -I scripts/fit_shots.py
# writes data/derived/shots.json + results/shots_result.txt. Fight definition + loading come from fit_shooting.py (exec'd without its last line).
import sys, types, json, pathlib, time, collections, warnings
warnings.simplefilter("ignore", RuntimeWarning)
import duckdb, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent.parent
FS = types.ModuleType("FS"); FS.__dict__["__file__"] = str(ROOT / "scripts/fit_shooting.py")
exec((ROOT / "scripts/fit_shooting.py").read_text().rstrip().removesuffix("main()"), FS.__dict__)
P, D, DB, WCLS = FS.P, FS.D, FS.DB, FS.P.WCLS
GR = json.load(open(ROOT / "data/derived/dust2_grid.json")); OX, OY = GR["origin"]; GW, GH = GR["w"], GR["h"]
WALK = np.array([[v is not None for v in r] for r in GR["z"]], bool); assert WALK.shape == (GH, GW)
CLASSES = ["rifle", "pistol", "sniper", "smg"]
SB = ["0-40", "40-130", "130+"]; DP = ["0-500", "500-1500", "1500+"]; BI = ["1", "2-3", "4-6", "7+"]; DBN = P.DBL
THR = dict(V1=0.95, V2=0.85, V3a=0.85, V3b=0.80)
NM = dict(x="pos_x", y="pos_y", z="pos_z", yaw="yaw", vx="vel_x", vy="vel_y", gr="grounded", du="duck_amount", w="active_weapon_id", sc="is_scoped",
          rl="is_reloading", am="ammo_clip", al="player_alive", hp="health", ar="armor_value", fl="flash_duration", tm="team_num")

LM = WALK  # cells a sight line may cross; main() swaps in WALK | learned see-through cells
def los(ax, ay, bx, by, m=None):  # grid line of sight: no null cell on the segment, sampled at <= 16 unit steps
    m = LM if m is None else m; out = np.zeros(len(ax), bool)
    for i in range(0, len(ax), 1500):
        s = slice(i, i + 1500); a, b, c, e = (np.asarray(v[s], float) for v in (ax, ay, bx, by))
        K = int(np.ceil(np.hypot(c - a, e - b).max() / 16)) + 2; f = np.linspace(0, 1, K)[None, :]
        gx = np.floor((a[:, None] + (c - a)[:, None] * f - OX) / 32).astype(int); gy = np.floor((b[:, None] + (e - b)[:, None] * f - OY) / 32).astype(int)
        ok = (gx >= 0) & (gx < GW) & (gy >= 0) & (gy < GH)
        out[s] = (m[np.clip(gy, 0, GH - 1), np.clip(gx, 0, GW - 1)] & ok).all(1)
    return out
_o = np.array([(a, b) for a in range(-15, 16) for b in range(-15, 16)]); _o = _o[np.argsort(np.hypot(*_o.T), kind="stable")]; OFX, OFY = _o[:, 0], _o[:, 1]
def cover(vx, vy, ax, ay):  # distance from victim to nearest walkable cell centre with no sight to the attacker (480 = none within 480)
    gx = int((vx - OX) // 32) + OFX; gy = int((vy - OY) // 32) + OFY; ok = (gx >= 0) & (gx < GW) & (gy >= 0) & (gy < GH)
    ok[ok] = WALK[gy[ok], gx[ok]]; px = OX + (gx + .5) * 32; py = OY + (gy + .5) * 32; dd = np.hypot(px - vx, py - vy)
    for lo, hi in ((0, 64), (64, 160), (160, 320), (320, 480)):
        m = ok & (dd >= lo) & (dd < hi)
        if m.any():
            nl = ~los(px[m], py[m], np.full(m.sum(), ax), np.full(m.sum(), ay))
            if nl.any(): return float(dd[m][nl].min())
    return 480.0

def fights2(d):  # same fight definition as fit_shooting.match_fights, keeping who/when
    res = []
    for x in P.fights(d):
        want = P.engs([x], True); mine = []; g = {}
        for h in sorted(x["hurts"], key=lambda h: h[0]):
            if not h[4]: g.setdefault(frozenset((h[1], h[2])), []).append(h)
        for pair, hs in g.items():
            cs = [[hs[0]]]
            for h in hs[1:]: (cs[-1].append(h) if h[0] - cs[-1][-1][0] <= 3 * 64 else cs.append([h]))
            for c in cs:
                t0, tl = c[0][0], c[-1][0]; A, V = c[0][1], c[0][2]
                dd = sorted((e for e in x["deaths"] if t0 <= e[0] <= tl + 192 and e[1] in pair), key=lambda e: e[0])
                if not dd: oc = "nobody_dies"
                elif dd[0][1] == V: oc = "victim_killed_by_attacker" if dd[0][2] == A else "victim_killed_by_other"
                else: oc = "attacker_killed_by_victim" if dd[0][2] == V else "attacker_killed_by_other"
                mine.append(dict(A=A, V=V, t0=t0, tl=tl, et=x["et"], out=oc, dist=c[0][5], cls=WCLS.get(c[0][6], "other"), hurts=x["hurts"], hp=sum(h[3] for h in c), secs=(tl - t0) / 64))
        assert [(m["dist"], m["hp"], m["secs"]) for m in mine] == [(w["dist"], w["hp"], w["secs"]) for w in want], "fight mismatch vs engs()"
        res += mine
    return res

def load(d):
    con = duckdb.connect(); con.execute("set threads=2")
    st = con.sql("select tick,player_id p," + ",".join(f"cast({v} as float) {k}" for k, v in NM.items()) + f" from '{d}/states.parquet'").df()
    tmin = int(st.tick.min()); T = int(st.tick.max()) - tmin + 1; ti = st.tick.values - tmin; pid = st.p.values.astype(int)
    R = {}
    for k in NM:
        R[k] = np.full((T, 12), np.nan, np.float32); R[k][ti, pid] = st[k].values
    def Gv(k, t, p):
        i = np.asarray(t) - tmin; return np.where((i >= 0) & (i < T), R[k][np.clip(i, 0, T - 1), p], np.nan)
    return con, R, tmin, T, Gv
def alive2(Gv, t, p): return (Gv("al", t, p) == 1) | (Gv("al", np.asarray(t) - 1, p) == 1)  # a player killed at tick t still counts: state flips to dead on the tick of the killing hit

def segs(d, mi):  # inputs to V3 and the see-through learning; coordinates only, line of sight is evaluated in main
    con, R, tmin, T, Gv = load(d)
    h = con.sql(f"select tick,player_id p,attacker_id a,weapon_id w,cast(penetrated as float) pen,cast(through_smoke as float) sm from '{d}/events.parquet' where event='player_hurt' and attacker_id is not null").df()
    h = h[h.w.isin(WCLS) & (h.pen.fillna(0) == 0) & (h.sm.fillna(0) == 0)]; t = h.tick.values; a = h.a.values.astype(int); p = h.p.values.astype(int)
    ok = alive2(Gv, t, a) & alive2(Gv, t, p); t, a, p = t[ok], a[ok], p[ok]; hit = np.stack([Gv(k, t, q) for q in (a, p) for k in ("x", "y")], 1); hit = hit[np.isfinite(hit).all(1)]
    rng = np.random.default_rng(1000 + mi); n = 20000; a, b, c = rng.integers(0, T, n), rng.integers(0, 12, n), rng.integers(0, 12, n)
    with np.errstate(invalid="ignore"):
        dd = np.sqrt(sum((R[k][a, b] - R[k][a, c]) ** 2 for k in "xyz")); okp = (R["al"][a, b] == 1) & (R["al"][a, c] == 1) & (R["tm"][a, b] != R["tm"][a, c]) & (R["tm"][a, b] >= 2) & (R["tm"][a, c] >= 2)
    pr = lambda m: np.stack([R[k][a[m][:80], q[m][:80]] for q in (b, c) for k in ("x", "y")], 1)
    return dict(hit=hit, far=pr(okp & (dd > 2500)), mid=pr(okp & (dd >= 500) & (dd <= 1500)))
def crossings(xy, m=WALK):  # per null cell: number of segments that cross it (a segment counts once per cell)
    cnt = np.zeros(GW * GH, np.int32)
    for i in range(0, len(xy), 1500):
        a, b, c, e = (xy[i:i + 1500, j] for j in range(4)); K = int(np.ceil(np.hypot(c - a, e - b).max() / 16)) + 2; f = np.linspace(0, 1, K)[None, :]
        gx = np.floor((a[:, None] + (c - a)[:, None] * f - OX) / 32).astype(int); gy = np.floor((b[:, None] + (e - b)[:, None] * f - OY) / 32).astype(int)
        ok = (gx >= 0) & (gx < GW) & (gy >= 0) & (gy < GH); ci = np.where(ok, gy * GW + gx, -1); ci = np.sort(ci, 1)
        keep = (ci >= 0) & ~m.ravel()[np.clip(ci, 0, GW * GH - 1)]; keep[:, 1:] &= ci[:, 1:] != ci[:, :-1]
        cnt += np.bincount(ci[keep], minlength=GW * GH).astype(np.int32)
    return cnt.reshape(GH, GW)

M3C = ["target_died", "shooter_died", "sight_broken", "left_cone_sight_kept", "reloading_or_clip_empty", "kept_cone_and_sight_stopped"]
def proc(d, mi):
    con, R, tmin, T, Gv = load(d)
    def pairlos(tt, a, b):
        a = np.broadcast_to(a, tt.shape); b = np.broadcast_to(b, tt.shape)
        v = [Gv(k, tt, q) for q in (a, b) for k in ("x", "y")]; ok = alive2(Gv, tt, a) & alive2(Gv, tt, b) & np.all([np.isfinite(u) for u in v], 0)
        out = np.zeros(tt.shape, bool)
        if ok.any(): out[ok] = los(v[0][ok], v[1][ok], v[2][ok], v[3][ok])
        return out
    ev = con.sql(f"select tick,event,player_id p,attacker_id a,weapon_id w,cast(penetrated as float) pen,cast(through_smoke as float) sm,hitgroup hg,dmg_health dmg from '{d}/events.parquet' where event in ('weapon_fire','player_hurt')").df()
    fr = ev[ev.event == "weapon_fire"].copy(); fr["p"] = fr.p.astype("int64"); fr["w"] = fr.w.astype("int64")
    dropped = collections.Counter(int(w) for w in fr.w[~fr.w.isin(WCLS)])
    g = fr[fr.w.isin(WCLS)].sort_values(["p", "tick"]).reset_index(drop=True); g["fid"] = np.arange(len(g)); g["cls"] = g.w.map(WCLS)
    dt = g.tick.diff(); newb = (g.p != g.p.shift()) | (dt >= 16); g["bidx"] = g.groupby(newb.cumsum()).cumcount() + 1; g["gap"] = np.where(~newb, dt, np.nan); g["sgap"] = np.where((g.p == g.p.shift()) & (dt < 320), dt, np.nan)
    g["bid"] = newb.cumsum(); g["bend"] = g.groupby("bid").tick.transform("max"); g["blen"] = g.groupby("bid").tick.transform("size"); same = g.p == g.p.shift()
    g["pbl"] = np.where(same, g.blen.shift(), np.nan); g["pgap"] = np.where(same, dt, np.nan)  # previous burst length and ticks since the previous shot, same shooter
    Fm = np.zeros((T, 12), np.int32); Fm[g.tick.values - tmin, g.p.values] = 1; C = np.vstack([np.zeros((1, 12), np.int32), np.cumsum(Fm, 0)])
    def fired(t, lo, hi, p):  # any gun fire by player p in ticks [t+lo, t+hi)
        i = np.clip(np.asarray(t) - tmin, 0, T); return (C[np.clip(i + hi, 0, T), p] - C[np.clip(i + lo, 0, T), p]) > 0
    # hurts matched to fires (same attacker, nearest tick within 2)
    h = ev[(ev.event == "player_hurt") & ev.w.isin(WCLS) & ev.a.notna()].copy()
    for c in ("a", "p", "w"): h[c] = h[c].astype("int64")
    h["pen0"] = h.pen.fillna(0) == 0; h["nosm"] = h.sm.fillna(0) == 0
    hm = pd.merge_asof(h.sort_values("tick"), g[["tick", "p", "fid"]].rename(columns={"tick": "ft", "p": "a"}).sort_values("ft"), left_on="tick", right_on="ft", by="a", direction="nearest", tolerance=2)
    v1 = dict(total=int(h.pen0.sum()), matched=int((hm.fid.notna() & hm.pen0).sum()))
    hq = hm[hm.fid.notna()].copy(); hq["fid"] = hq.fid.astype("int64"); hq["arm"] = Gv("ar", hq.tick.values - 1, hq.p.values) > 0
    # ---- shots
    g = g[alive2(Gv, g.tick.values, g.p.values)].reset_index(drop=True); n = len(g); r = np.arange(n); t = g.tick.values; s = g.p.values
    ts = np.where(Gv("al", t, s) == 1, t, t - 1)  # shooter state at t, or t-1 if the shooter died on the shot tick; every target state is read at t-1 (the states row is reset on the death tick)
    Pm = np.arange(12)[None, :]; tt = t[:, None]; M = {k: Gv(k, tt - 1, Pm) for k in ("x", "y", "z", "vx", "vy", "du", "gr", "al", "tm")}
    sx, sy, sz = (Gv(k, ts, s) for k in "xyz"); yaw = Gv("yaw", ts, s); stm = Gv("tm", ts, s)
    with np.errstate(invalid="ignore"):
        enemy = (M["al"] == 1) & (M["tm"] != stm[:, None]) & (Pm != s[:, None]) & (M["tm"] >= 2)
        ang = np.degrees(np.arctan2(M["y"] - sy[:, None], M["x"] - sx[:, None])); dif = np.abs((ang - yaw[:, None] + 180) % 360 - 180)
        cand = enemy & (dif <= 10)
    ri, ci = np.nonzero(cand); lo = np.zeros_like(cand); lo[ri, ci] = los(sx[ri], sy[ri], M["x"][ri, ci], M["y"][ri, ci])
    tg = {"": np.where(cand.any(1), np.argmin(np.where(cand & lo, dif, np.inf), 1), -1), "_s": np.where(cand.any(1), np.argmin(np.where(cand, dif, np.inf), 1), -1)}
    tg[""] = np.where((cand & lo).any(1), tg[""], -1)
    FR = np.stack([fired(t - 1, -16, 0, k) for k in range(12)], 1)
    S = pd.DataFrame(dict(mi=mi, half=mi % 2, t=t, sh=s, bid=g.bid.values, bend=g.bend.values, blen=g.blen.values, pbl=g.pbl.values, pgap=g.pgap.values, fid=g.fid.values, cls=g.cls.values, bidx=g.bidx.values, gap=g.gap.values, sgap=g.sgap.values, sspd=np.hypot(Gv("vx", ts, s), Gv("vy", ts, s)),
        sspd0=np.hypot(Gv("vx", ts - 16, s), Gv("vy", ts - 16, s)), scr=Gv("du", ts, s) > 0.5, ssc=Gv("sc", ts, s) == 1, sair=Gv("gr", ts, s) == 0, sfl=Gv("fl", ts, s) > 0))
    for sfx, tgt in tg.items():
        v = tgt >= 0; tp = np.where(v, tgt, 0); dx, dy, dz = (M[k][r, tp] - q for k, q in (("x", sx), ("y", sy), ("z", sz))); d2 = np.hypot(dx, dy)
        tvx, tvy = M["vx"][r, tp], M["vy"][r, tp]; nan = lambda a: np.where(v, a, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            S["tgt" + sfx] = tgt; S["has" + sfx] = v; S["dist" + sfx] = nan(np.sqrt(d2 ** 2 + dz ** 2)); S["tspd" + sfx] = nan(np.hypot(tvx, tvy)); S["tcross" + sfx] = nan(np.abs(-tvx * dy + tvy * dx) / d2)
        S["tcr" + sfx] = v & (M["du"][r, tp] > 0.5); S["tair" + sfx] = v & (M["gr"][r, tp] == 0); S["tfire" + sfx] = v & FR[r, tp]
    v = S.has.values; tp = np.where(v, tg[""], 0); dx, dy = M["x"][r, tp] - sx, M["y"][r, tp] - sy; d2 = np.hypot(dx, dy)  # signed target cross velocity at t-1-k (k = 0,2..16 ticks), bearing fixed at the shot
    with np.errstate(invalid="ignore", divide="ignore"): CV = np.stack([(-Gv("vx", t - 1 - k, tp) * dy + Gv("vy", t - 1 - k, tp) * dx) / d2 for k in range(0, 17, 2)], 1)
    S["crev"] = v & (np.where(np.isfinite(CV), CV, -1e9).max(1) >= 60) & (np.where(np.isfinite(CV), CV, 1e9).min(1) <= -60); S["cacc"] = np.where(v, np.abs(CV[:, 0] - CV[:, 8]) / 250, np.nan)
    S["tarm"] = (Gv("ar", t - 1, np.where(S.tgt >= 0, S.tgt, 0)) > 0) & S.has
    S["tkill"] = S.has & (Gv("al", t, np.where(S.tgt >= 0, S.tgt, 0)) != 1)
    S["losdur"] = np.nan; v = np.nonzero(S.has.values)[0]
    if len(v):
        k = np.arange(25)[None, :]; L = pairlos(t[v][:, None] - 1 - 8 * k, s[v][:, None], S.tgt.values[v][:, None]); S.loc[v, "losdur"] = np.minimum(3.0, 0.125 * np.cumprod(L, 1).sum(1))
    # M3: why a rifle burst ends, 0.5 s (32 ticks) after its last shot that had a target; first applicable in the listed order
    dth = con.sql(f"select tick,player_id v,attacker_id a from '{d}/events.parquet' where event='player_death' and attacker_id is not null").df().astype({"v": "int64", "a": "int64"}); dth = dth[dth.v != dth.a].sort_values("tick")
    dm = pd.merge_asof(dth, S[["t", "sh"]].assign(si=S.index).rename(columns={"t": "ft", "sh": "a"}).sort_values("ft"), left_on="tick", right_on="ft", by="a", direction="backward", tolerance=2).dropna(subset=["si"]).drop_duplicates("si")
    S["kvic"] = -1; S.loc[dm.si.astype(int).values, "kvic"] = dm.v.values  # victim killed by this shot (player_death within 2 ticks after the shot)
    S["m3"] = None; S["m3mv"] = None; S["m3f"] = None; w3 = np.nonzero(((S.cls == "rifle") & (S.has | (S.kvic >= 0)) & (S.bend == S.t)).values)[0]
    if len(w3):
        q3 = t[w3][:, None] + np.arange(1, 33)[None, :]; sh3 = s[w3][:, None]; tg3 = np.where(S.tgt.values[w3] >= 0, S.tgt.values[w3], 0)[:, None]
        d_t = (Gv("al", q3, tg3) == 0).any(1); d_s = (Gv("al", q3, sh3) == 0).any(1); b3 = (~pairlos(q3, sh3, tg3)).any(1)
        with np.errstate(invalid="ignore"):
            a3 = np.degrees(np.arctan2(Gv("y", q3, tg3) - Gv("y", q3, sh3), Gv("x", q3, tg3) - Gv("x", q3, sh3))); o3 = (np.abs((a3 - Gv("yaw", q3, sh3) + 180) % 360 - 180) > 10).any(1)
        r3 = ((Gv("rl", q3, sh3) == 1) | (Gv("am", q3, sh3) == 0)).any(1)
        mvd = lambda p_: np.nan_to_num(np.hypot(Gv("x", t[w3] + 32, p_) - Gv("x", t[w3], p_), Gv("y", t[w3] + 32, p_) - Gv("y", t[w3], p_)))
        c3 = np.select([d_t, d_s, b3, o3, r3], M3C[:5], M3C[5]); hs3 = S.has.values[w3]; S.loc[w3, "m3"] = np.where(hs3, c3, None); S.loc[w3, "m3f"] = np.where(S.kvic.values[w3] >= 0, M3C[0], np.where(hs3, c3, None))
        S.loc[w3, "m3mv"] = np.where(mvd(tg3[:, 0]) > mvd(s[w3]), "target", "shooter")
    # hits
    hq = hq.merge(S[["fid", "tgt", "tgt_s"]], on="fid"); S["anyhit"] = S.fid.isin(hq.fid)
    for sfx in ("", "_s"):
        z = hq[hq.p == hq["tgt" + sfx]].drop_duplicates("fid").set_index("fid"); S["hit" + sfx] = S.fid.isin(z.index)
        if sfx == "": S["dmg"] = S.fid.map(z.dmg); S["head"] = S.fid.map(z.hg == "head")
    v2 = dict(total=int(hq.pen0.sum()), picked=int(((hq.p == hq.tgt) & hq.pen0).sum()), picked_nolos=int(((hq.p == hq.tgt_s) & hq.pen0).sum()))
    def gaps5():  # shortcut: only gaps with unbroken sight and a live target (sampled 1/8 s) are kept, so time without sight is excluded by dropping the gap, not by trimming it. K5: rifle 500-1500, consecutive bursts by one shooter on one target, sight unbroken and no reload in between
        B = S[(S.cls == "rifle") & S.has & (S.bidx == 1) & (S.dist >= 500) & (S.dist < 1500)].sort_values("bid")
        if len(B) < 2: return pd.DataFrame()
        a, b = B.iloc[:-1], B.iloc[1:]; m = (a.sh.values == b.sh.values) & (a.tgt.values == b.tgt.values) & (b.bid.values == a.bid.values + 1); a, b = a[m], b[m]
        m = (b.t.values - a.bend.values) <= 256; a, b = a[m], b[m]
        if not len(a): return pd.DataFrame()
        e, s1, sh_, tg_ = a.bend.values, b.t.values, a.sh.values[:, None], a.tgt.values[:, None]
        tq = e[:, None] + 8 * np.arange(33)[None, :]; inr = tq <= s1[:, None]; tq = np.where(inr, tq, e[:, None])
        good = (pairlos(tq, sh_, tg_) | ~inr).all(1) & ~((Gv("rl", tq, sh_) == 1) & inr).any(1)
        t2 = e[:, None] + 2 * np.arange(129)[None, :]; in2 = t2 <= s1[:, None]
        spd = np.where(in2, np.hypot(Gv("vx", t2, sh_), Gv("vy", t2, sh_)), np.nan); crd = np.where(in2, Gv("du", t2, sh_) > 0.5, True).all(1)
        G = pd.DataFrame(dict(mi=mi, gid=np.arange(len(a)), sh=a.sh.values, tg=a.tgt.values, e=e, s1=s1, dur=(s1 - e) / 64, peak=np.nanmax(spd, 1), crouched=crd, blen=a.blen.values, nxt_hit=b.hit.values))[good]
        e_, s_ = e[good][:, None], s1[good][:, None]; tk = e_ + np.arange(257)[None, :]; ink = tk <= s_; G["brk"] = ((~pairlos(np.where(ink, tk, e_), sh_[good], tg_[good])) & ink).any(1)  # every tick of the pause
        x = h.merge(G[["gid", "sh", "tg", "e", "s1"]], left_on=["p", "a"], right_on=["sh", "tg"]); x = x[(x.tick >= x.e) & (x.tick < x.s1)]
        G["taken"] = G.gid.map(x.groupby("gid").size()).fillna(0)
        # M2b: enemy shots whose assigned target (main rule) is the pausing player, during the pause and in the 0.5 s before it
        Sx = S[S.has][["t", "tgt", "hit", "head"]]; Mq = G[["gid", "sh", "e", "s1"]].merge(Sx, left_on="sh", right_on="tgt"); inw = (Mq.t >= Mq.e) & (Mq.t < Mq.s1); pre = (Mq.t >= Mq.e - 32) & (Mq.t < Mq.e); hd1 = Mq["head"].fillna(False).astype(bool)
        G["sh_n"] = G.gid.map(Mq[inw].groupby("gid").size()).fillna(0); G["sh_hits"] = G.gid.map(Mq[inw & Mq.hit].groupby("gid").size()).fillna(0); G["sh_heads"] = G.gid.map(Mq[inw & Mq.hit & hd1].groupby("gid").size()).fillna(0); G["pre_n"] = G.gid.map(Mq[pre].groupby("gid").size()).fillna(0)
        y = x.merge(hq[["tick", "p", "a", "tgt"]].drop_duplicates(["tick", "p", "a"]), on=["tick", "p", "a"], how="left"); y["cat"] = np.where(y.tgt.isna(), "unmatched", np.where(y.tgt == y.p, "target_is_player", np.where(y.tgt < 0, "no_target", "other_target")))
        for c_ in ("target_is_player", "no_target", "other_target", "unmatched"): G["tk_" + c_] = G.gid.map(y[y.cat == c_].groupby("gid").size()).fillna(0)
        return G
    G5 = gaps5()
    # hits table for T6 (all matched gun hurts)
    T6 = hq[hq.fid.notna()].assign(cls=hq.w.map(WCLS), bin=[DBN[np.searchsorted(DB, x, side="right") - 1] if x == x else "na" for x in hq.get("du", pd.Series(np.nan, index=hq.index))]) if False else None
    dist_h = con.sql(f"select tick,attacker_id a,player_id p,distance_units du from '{d}/events.parquet' where event='player_hurt' and attacker_id is not null").df().astype({"a": "int64", "p": "int64"}).drop_duplicates(["tick", "a", "p"])
    hq = hq.merge(dist_h, on=["tick", "a", "p"], how="left"); hq["cls"] = hq.w.map(WCLS); hq["head"] = hq.hg == "head"
    hits = hq[["cls", "du", "head", "dmg", "arm", "mi" if "mi" in hq else "tick"]].copy(); hits["mi"] = mi; hits["half"] = mi % 2
    # ---- fights
    F = fights2(d); nf = len(F); fd = []
    if nf:
        A = np.array([f["A"] for f in F])[:, None]; V = np.array([f["V"] for f in F])[:, None]; t0 = np.array([f["t0"] for f in F])[:, None]; tl = np.array([f["tl"] for f in F])[:, None]
        k97 = np.arange(97)[None, :]; Lon = pairlos(t0 - 4 * k97, A, V); k16 = np.arange(1, 17)[None, :]; tw = t0 + 4 * k16; L8 = pairlos(tw, A, V)
        k49 = np.arange(49)[None, :]; t9 = tl + 4 * k49; L9 = pairlos(t9, A, V); sp = lambda tq, p: np.hypot(Gv("vx", tq, p), Gv("vy", tq, p))
        for i, f in enumerate(F):
            o = dict(mi=mi, half=mi % 2, cls=f["cls"], dist=f["dist"], out=f["out"], hpl=np.nan, secs_brk=np.nan, t8=None, cover=np.nan, peeker=None, pk_first=None, pk_win=None, t9=None, los0=bool(Lon[i, 0]))
            a_, v_ = f["A"], f["V"]; tz, tlz = f["t0"], f["tl"]
            o["surv"] = f["out"] not in ("victim_killed_by_attacker", "victim_killed_by_other"); o["kill"] = f["out"] == "attacker_killed_by_victim"
            if o["los0"]:
                run = int(np.cumprod(Lon[i]).sum())
                if run < 97:  # a sighting began inside the 6 s look-back
                    ot = tz - 4 * (run - 1); tk = ot + np.array([-8, -4, 0, 4, 8]); sa, sv = np.nanmean(sp(tk, a_)), np.nanmean(sp(tk, v_))
                    pkr = "A" if sa > sv + 10 else ("V" if sv > sa + 10 else "amb"); o["peeker"] = pkr
                    if pkr != "amb": o["pk_first"] = pkr == "A"; o["pk_win"] = (f["out"] == "victim_killed_by_attacker") if pkr == "A" else (f["out"] == "attacker_killed_by_victim")
                # T8
                vok = (Gv("al", tw[i], v_) == 1) & (Gv("al", tw[i], a_) == 1); brk = bool((vok & ~L8[i]).any()); fire = bool(fired(tz, 1, 65, v_))
                died = bool((Gv("al", tw[i], v_) != 1).any())
                o["t8"] = "e_died_first" if died and not fire and not brk else ("a_fire_keep_los" if fire and not brk else ("b_break_no_fire" if brk and not fire else ("c_fire_and_break" if fire else "d_neither")))
                o["cover"] = cover(float(Gv("x", tz - 1, v_)), float(Gv("y", tz - 1, v_)), float(Gv("x", tz, a_)), float(Gv("y", tz, a_)))
            if f["out"] == "nobody_dies":
                o["hpl"] = float(Gv("hp", tlz, v_)); kb = np.nonzero(~L9[i][1:])[0]; ar_ = np.arange(49); t9i = t9[i]
                wd = (np.isin(Gv("w", t9i, a_), list(WCLS)) & (Gv("am", t9i, a_) == 0)) | (Gv("rl", t9i, a_) == 1)
                if len(kb):
                    tb = tlz + 4 * (kb[0] + 1); o["secs_brk"] = 4 * (kb[0] + 1) / 64
                    mv = lambda p: float(np.nan_to_num(np.hypot(Gv("x", tb, p) - Gv("x", tlz - 32, p), Gv("y", tb, p) - Gv("y", tlz - 32, p))))
                    o["t9"] = "los_broken_victim_moved_more" if mv(v_) > mv(a_) else "los_broken_attacker_moved_more"
                elif wd.any(): o["t9"] = "attacker_reloading_or_clip_empty"
                elif (Gv("fl", t9i, a_) > 0).any(): o["t9"] = "attacker_flashed"
                elif f["et"] <= tlz + 192: o["t9"] = "round_ended"
                elif any(h_[1] == a_ and h_[2] != v_ and tlz < h_[0] <= tlz + 192 for h_ in f["hurts"] if not h_[4]): o["t9"] = "attacker_switched_target"
                else: o["t9"] = "in_sight_kept_shooting" if fired(tlz, 1, 193, a_) else "in_sight_no_further_shot"
                if len(kb) and wd.any(): o["t9_also_empty"] = True
            fd.append(o)
    return dict(S=S, G5=G5, K=kin(R), F=pd.DataFrame(fd), H=hits, v1=v1, v2=v2, dropped=dropped)

# ---------------------------------------------------------------- tables
LUT = np.full(1024, 4); assert max(WCLS) < 1024
for k_, v_ in WCLS.items(): LUT[int(k_)] = CLASSES.index(v_)
def eps(v, lo, hi, down):  # ticks between the last extreme on one side and the next extreme on the other; only the middle band between; a missing row breaks it
    A = v >= hi; B = v <= lo; ix = np.nonzero(A | B | np.isnan(v))[0]; a, b = A[ix], B[ix]
    return (ix[1:] - ix[:-1])[(a[:-1] & b[1:]) if down else (b[:-1] & a[1:])]
def kin(R):  # K2 inputs for one match: per-tick horizontal speed (states rows are every tick, 1/64 s)
    sp = np.hypot(R["vx"], R["vy"]).astype(float); sp[R["al"] != 1] = np.nan; du = R["du"]; w = R["w"]
    wc = np.full(sp.shape, 4); ok = np.isfinite(w) & (w >= 0) & (w < 1024); wc[ok] = LUT[w[ok].astype(int)]
    pos = np.where(du < 0.05, 0, np.where(du > 0.95, 1, -1)); f = np.isfinite(sp) & (pos >= 0)
    o = dict(hist=np.bincount((wc * 2 + pos)[f] * 400 + np.minimum(sp[f], 399).astype(int), minlength=4000), stop=[], start=[], crd=[], crn=0)
    cr = du > 0.5; fin = np.isfinite(du)
    for p in range(12):
        v = sp[:, p]; o["stop"].append(eps(v, 40, 200, True)); o["start"].append(eps(v, 20, 200, False)); cn = np.cumsum(np.isnan(v))
        e = np.nonzero(cr[:-1, p] & fin[:-1, p] & ~cr[1:, p] & fin[1:, p] & (v[1:] < 130))[0] + 1; A = np.nonzero(v >= 130)[0]
        if len(e) and len(A):
            j = np.searchsorted(A, e); rch = j < len(A); tt = A[np.minimum(j, len(A) - 1)] - e; ok = rch & (tt <= 192) & (cn[e + np.where(rch, tt, 0)] == cn[e]); o["crd"].append(tt[ok]); o["crn"] += len(e)
        else: o["crn"] += len(e)
    o["stop"] = np.concatenate(o["stop"]); o["start"] = np.concatenate(o["start"]); o["crd"] = np.concatenate(o["crd"]) if o["crd"] else np.zeros(0, int); return o
def cell(k, n): n = int(n); k = int(k); return dict(n=n, k=k, p=(k / n if n else None), sparse=n < 30)
def band(x, cuts=(40, 130)): return np.digitize(np.nan_to_num(x, nan=0.0), cuts)
def dpool(x): return np.digitize(np.nan_to_num(x, nan=0.0), (500, 1500))
def prep(S, sfx):  # standard-named view of the shots that have a target under the rule
    D_ = S[S["has" + sfx]].copy(); D_["hit"] = D_["hit" + sfx]
    for k in ("dist", "tspd", "tcross", "tcr", "tair", "tfire"): D_[k] = D_[k + sfx]
    D_["sb"] = band(D_.sspd.values); D_["cb"] = band(D_.tcross.values); D_["dp"] = dpool(D_.dist.values); D_["db"] = np.digitize(D_.dist.values, DB[1:-1])
    D_["bb"] = np.digitize(D_.bidx.values, (2, 4, 7)); return D_.reset_index(drop=True)
def hc(D_, m): m = np.asarray(m); return cell(D_.hit.values[m].sum(), m.sum())
def eff(D_, ma, mb):
    ma, mb = np.asarray(ma), np.asarray(mb); o = dict(a=hc(D_, ma), b=hc(D_, mb)); o["diff"] = None if not (o["a"]["n"] and o["b"]["n"]) else o["a"]["p"] - o["b"]["p"]
    num = den = 0.0
    for q in range(3):
        qa, qb = ma & (D_.dp.values == q), mb & (D_.dp.values == q)
        if qa.sum() >= 10 and qb.sum() >= 10: w = qa.sum() + qb.sum(); num += w * (D_.hit.values[qa].mean() - D_.hit.values[qb].mean()); den += w
    o["adj_diff"] = num / den if den else None
    for h_ in (0, 1):
        hh = D_.half.values == h_; a, b = hc(D_, ma & hh), hc(D_, mb & hh); o[("even", "odd")[h_]] = dict(a=a, b=b, diff=None if not (a["n"] and b["n"]) else a["p"] - b["p"])
    return o
def logit(X, y, it=40, rid=1e-6):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); H = (X * (p * (1 - p))[:, None]).T @ X + rid * np.eye(len(b)); st_ = np.linalg.solve(H, X.T @ (y - p) - rid * b); b = b + st_
        if np.abs(st_).max() < 1e-9: break
    return b, np.sqrt(np.diag(np.linalg.inv(H)))
def ll(y, p): p = np.clip(p, 1e-9, 1 - 1e-9); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
def tables(S, sfx, los_rule):
    D_ = prep(S, sfx); T = {}
    T["T1"] = {c: {DBN[i]: hc(D_, (D_.cls == c) & (D_.db == i)) for i in range(len(DBN))} for c in CLASSES}
    T["T2"] = {c: dict(hit_by_speed={SB[i]: hc(D_, (D_.cls == c) & (D_.sb == i)) for i in range(3)},
        share_of_all_shots={SB[i]: cell(((S.cls == c) & (band(S.sspd.values) == i)).sum(), (S.cls == c).sum()) for i in range(3)},
        median_speed=dict(n=int(((S.cls == c) & S.sspd0.notna()).sum()), before_0_25s=float(S.sspd0[(S.cls == c) & S.sspd0.notna()].median()), at_shot=float(S.sspd[(S.cls == c) & S.sspd0.notna()].median()))) for c in CLASSES}
    T["T3"] = {c: {DP[q]: {SB[i]: hc(D_, (D_.cls == c) & (D_.dp == q) & (D_.cb == i)) for i in range(3)} for q in range(3)} for c in CLASSES}
    T["T4"] = {c: dict(burst={BI[i]: hc(D_, (D_.cls == c) & (D_.bb == i)) for i in range(4)}, shooter_crouched={y: hc(D_, (D_.cls == c) & (D_.scr == (y == "yes"))) for y in ("no", "yes")},
        target_crouched={y: hc(D_, (D_.cls == c) & (D_.tcr == (y == "yes"))) for y in ("no", "yes")}, target_in_air={y: hc(D_, (D_.cls == c) & (D_.tair == (y == "yes"))) for y in ("no", "yes")}) for c in CLASSES}
    T["T5"] = {}; tr = D_[D_.half.notna()]; tr = tr.assign(first=tr.mi < 32)
    for c in CLASSES:
        Dc = tr[(tr.cls == c)].dropna(subset=["sspd", "tcross", "dist"]); Dc = Dc[Dc.dist > 0]
        X = np.column_stack([np.ones(len(Dc)), np.log(Dc.dist.values), Dc.sspd.values / 250, Dc.tcross.values / 250, Dc.scr.values, Dc.tcr.values, np.minimum(Dc.bidx.values, 10), Dc.ssc.values]).astype(float); y = Dc.hit.values.astype(float); f = Dc["first"].values
        o = dict(names=["intercept", "log_dist", "shooter_speed/250", "target_cross/250", "shooter_crouched", "target_crouched", "burst_idx_cap10", "scoped"], n_train=int(f.sum()), n_test=int((~f).sum()))
        if f.sum() >= 100 and (~f).sum() >= 30 and 0 < y[f].mean() < 1:
            b, se = logit(X[f], y[f]); pt = 1 / (1 + np.exp(-X[~f] @ b)); br = y[f].mean()
            o.update(coef=b.tolist(), se=se.tolist(), test_acc=float(((pt > .5) == (y[~f] > .5)).mean()), base_acc=float(((br > .5) == (y[~f] > .5)).mean()), test_logloss=ll(y[~f], pt), base_logloss=ll(y[~f], np.full((~f).sum(), br)), train_base_rate=float(br), test_base_rate=float(y[~f].mean()), sparse=bool((~f).sum() < 30))
        else: o["note"] = "too few shots to fit"
        T["T5"][c] = o
    # contrasts (headline effects), per class and pooled
    E = {}
    for c in CLASSES + ["all"]:
        m = np.ones(len(D_), bool) if c == "all" else (D_.cls == c).values; g_ = lambda e: m & np.asarray(e)
        pairs = {"shooter_130+_vs_0-40": (D_.sb == 2, D_.sb == 0), "shooter_40-130_vs_0-40": (D_.sb == 1, D_.sb == 0), "target_cross_130+_vs_0-40": (D_.cb == 2, D_.cb == 0), "target_cross_40-130_vs_0-40": (D_.cb == 1, D_.cb == 0),
            "shooter_crouched_vs_standing": (D_.scr, ~D_.scr), "target_crouched_vs_standing": (D_.tcr, ~D_.tcr), "target_air_vs_ground": (D_.tair, ~D_.tair), "shooter_air_vs_ground": (D_.sair, ~D_.sair),
            "scoped_vs_not": (D_.ssc, ~D_.ssc), "shooter_flashed_vs_not": (D_.sfl, ~D_.sfl), "burst_4+_vs_1": (D_.bidx >= 4, D_.bidx == 1), "target_firing_vs_not": (D_.tfire, ~D_.tfire),
            "dist_0-500_vs_1500+": (D_.dp == 0, D_.dp == 2)}
        if los_rule: pairs["sight_<0.5s_vs_>=1.5s"] = (D_.losdur < 0.5, D_.losdur >= 1.5)
        for k, (a, b) in pairs.items(): E[f"{c}|{k}"] = eff(D_, g_(a), g_(b))
    T["effects"] = E
    T["T10"] = {c: dict(no_target=cell((~S["has" + sfx])[S.cls == c].sum(), (S.cls == c).sum()), no_target_but_hit_someone=cell((S.anyhit & ~S["has" + sfx])[S.cls == c].sum(), (~S["has" + sfx])[S.cls == c].sum())) for c in CLASSES}
    return T
BG = ["1", "2", "3", "4", "5", "6-7", "8-10", "11+"]; GAPB = (0.25, 0.4, 0.7, 1.5); GAPN = ["0.15-0.25", "0.25-0.4", "0.4-0.7", "0.7-1.5", "1.5+"]; BG3 = ["1", "2-4", "5+"]
def qs(v, sec=64.0):
    v = np.asarray(v, float) / sec; return dict(n=int(len(v)), q1=float(np.percentile(v, 25)) if len(v) else None, median=float(np.median(v)) if len(v) else None, q3=float(np.percentile(v, 75)) if len(v) else None)
def ktables(S, per, T5):
    D_ = prep(S, ""); D_ = D_.dropna(subset=["sspd", "tcross", "dist"]); D_ = D_[D_.dist > 0].reset_index(drop=True)  # same aimed-shot filter as T5
    D_["hd"] = D_["head"].fillna(False).astype(bool); b = D_.bidx.values; D_["bg"] = np.where(b <= 5, b - 1, np.where(b <= 7, 5, np.where(b <= 10, 6, 7))); D_["b3"] = np.where(b == 1, 0, np.where(b <= 4, 1, 2)); K = {}
    def row(m): m = np.asarray(m); return dict(hit=hc(D_, m), head_of_hits=cell(D_.hd.values[m & D_.hit.values].sum(), (m & D_.hit.values).sum()))
    K["K1a"] = {c: {v: {BG[i]: row((D_.cls == c).values & (D_.bg == i).values & ((D_.sb == 0).values & (D_.dp == 1).values if v == "still_500_1500" else True)) for i in range(8)} for v in ("all", "still_500_1500")} for c in CLASSES}
    fa = D_[(D_.bidx == 1) & (D_.pbl >= 3)]; K["K1b"] = {}
    for c in CLASSES:
        z = fa[(fa.cls == c) & (fa.sb == 0)]; gb = np.digitize(z.pgap.values / 64, GAPB); K["K1b"][c] = {GAPN[i]: cell(z.hit.values[gb == i].sum(), (gb == i).sum()) for i in range(5)}
    K["K3"] = {c: {DP[q]: {BG3[i]: (lambda m: cell(D_.scr.values[m].sum(), m.sum()))((D_.cls == c).values & (D_.dp == q).values & (D_.b3 == i).values) for i in range(3)} for q in range(3)} for c in CLASSES}
    Kk = [p["K"] for p in per]; hist = sum(k["hist"] for k in Kk).reshape(5, 2, 400); cs = np.cumsum(hist, 2); top = {}
    for i, c in enumerate(CLASSES + ["other"]):
        top[c] = {}
        for j, pn in enumerate(("standing", "crouched")):
            n = int(cs[i, j, -1]); top[c][pn] = dict(n=n, p95=float(np.searchsorted(cs[i, j], 0.95 * n))) if n else dict(n=0, p95=None)
    K["K2"] = dict(sampling_seconds=1 / 64, state_rows_per_player="every tick (64 Hz), no gaps inside a round; episodes cannot span a missing row", stop_200_to_40=qs(np.concatenate([k["stop"] for k in Kk])), start_20_to_200=qs(np.concatenate([k["start"] for k in Kk])),
        top_speed_p95_by_class_held=top, crouch_release_to_130=dict(qs(np.concatenate([k["crd"] for k in Kk])), n_releases=int(sum(k["crn"] for k in Kk)), note="release = duck_amount crosses 0.5 downward with speed < 130; reaching 130 within 3 s with no missing row; the rest are censored"))
    # T5b
    tr = D_.assign(first=D_.mi < 32); K["T5b"] = {}; nm = ["intercept", "log_dist", "shooter_speed/250", "target_cross/250", "shooter_crouched", "target_crouched", "burst_idx_cap10", "scoped"]
    for c in ("rifle", "pistol"):
        Dc = tr[(tr.cls == c)].dropna(subset=["cacc"]); fx = lambda Dc, ex: np.column_stack([np.ones(len(Dc)), np.log(Dc.dist.values), Dc.sspd.values / 250, Dc.tcross.values / 250, Dc.scr.values, Dc.tcr.values, np.minimum(Dc.bidx.values, 10), Dc.ssc.values] + ex).astype(float)
        y = Dc.hit.values.astype(float); f = Dc["first"].values; o = dict(names=nm + ["target_reversed", "target_accel"], n_train=int(f.sum()), n_test=int((~f).sum()), n_reversed=int(Dc.crev.sum()), t5_test_logloss_all_rows=T5[c].get("test_logloss"))
        X = fx(Dc, [Dc.crev.values.astype(float), Dc.cacc.values]); X0 = fx(Dc, [])
        if f.sum() >= 100 and (~f).sum() >= 30 and 0 < y[f].mean() < 1:
            b_, se = logit(X[f], y[f]); b0, _ = logit(X0[f], y[f]); o.update(coef=b_.tolist(), se=se.tolist(), test_logloss=ll(y[~f], 1 / (1 + np.exp(-X[~f] @ b_))), t5_features_same_rows_test_logloss=ll(y[~f], 1 / (1 + np.exp(-X0[~f] @ b0))), base_logloss=ll(y[~f], np.full((~f).sum(), y[f].mean())))
        K["T5b"][c] = o
    # T5c: burst index as one-hot bins (1-2 reference), same split as T5
    b4 = lambda b: np.digitize(b, [3, 6, 11]); K["T5c"] = {}; trc = D_[D_.half.notna()].assign(first=lambda z: z.mi < 32)
    for c in CLASSES:
        Dc = trc[trc.cls == c]; bb_ = b4(Dc.bidx.values)
        X = np.column_stack([np.ones(len(Dc)), np.log(Dc.dist.values), Dc.sspd.values / 250, Dc.tcross.values / 250, Dc.scr.values, Dc.tcr.values, bb_ == 1, bb_ == 2, bb_ == 3, Dc.ssc.values]).astype(float); y = Dc.hit.values.astype(float); f = Dc["first"].values
        o = dict(names=nm[:6] + ["burst_3-5", "burst_6-10", "burst_11+", "scoped"], n_train=int(f.sum()), n_test=int((~f).sum()), t5_test_logloss=T5[c].get("test_logloss"))
        if f.sum() >= 100 and (~f).sum() >= 30 and 0 < y[f].mean() < 1:
            b_, se = logit(X[f], y[f]); o.update(coef=b_.tolist(), se=se.tolist(), test_logloss=ll(y[~f], 1 / (1 + np.exp(-X[~f] @ b_))), base_logloss=ll(y[~f], np.full((~f).sum(), y[f].mean())))
        else: o["note"] = "too few shots to fit"
        K["T5c"][c] = o
    # K1c: head share of hits by class x distance pool x burst bin; n < 200 hits falls back to the class x bin pool
    B4 = ["1-2", "3-5", "6-10", "11+"]; hh = D_.hit.values; bq = b4(D_.bidx.values)
    def hs(m): m = m & hh; return dict(n=int(m.sum()), sparse=bool(m.sum() < 30), p=float(D_.hd.values[m].sum() / m.sum()) if m.sum() else None)
    K["K1c"] = {}
    for c in CLASSES:
        mc = (D_.cls == c).values; pool_ = {B4[i]: hs(mc & (bq == i)) for i in range(4)}; K["K1c"][c] = dict(pooled=pool_, cells={})
        for q in range(3):
            K["K1c"][c]["cells"][DP[q]] = {}
            for i in range(4):
                r = hs(mc & (D_.dp == q).values & (bq == i)); r["used"] = r["p"] if r["n"] >= 200 else pool_[B4[i]]["p"]; r["fallback"] = r["n"] < 200; K["K1c"][c]["cells"][DP[q]][B4[i]] = r
    G = pd.concat([p["G5"] for p in per if len(p["G5"])], ignore_index=True); mv = G.peak.values >= 130
    def k5(m):
        z = G[m]; return dict(n=int(len(z)), next_first_shot_hit=cell(z.nxt_hit.sum(), len(z)), hits_taken_per_s=dict(n_gaps=int(len(z)), gap_seconds=float(z.dur.sum()), hits=int(z.taken.sum()), rate=float(z.taken.sum() / z.dur.sum()) if len(z) else None))
    K["K5"] = dict(note="OBSERVATIONAL: players choose to move or stay knowing the fight, so moved-vs-stayed is not the effect of moving. Gaps need unbroken sight (sampled 1/8 s), a live target and no reload; a gap is the time from the last shot of one burst to the first shot of the next (>= 0.25 s by the burst rule).",
        a=dict(n_gaps=int(len(G)), median_burst_len_shots=float(G.blen.median()), median_gap_s=float(G.dur.median()), median_peak_speed=float(G.peak.median()), share_moved=cell(mv.sum(), len(G)), share_crouched_throughout=cell(G.crouched.sum(), len(G))),
        b=dict(moved=k5(mv), stayed=k5(~mv)), c={nm_: dict(moved=k5(mv & m), stayed=k5(~mv & m)) for nm_, m in (("0.25-0.5", (G.dur.values >= .25) & (G.dur.values < .5)), ("0.5-1", (G.dur.values >= .5) & (G.dur.values < 1)), ("1+", G.dur.values >= 1))})
    # M1: head share by target motion, rifle, shooter speed < 40
    M1 = {}; hd_ = D_.hd.values; M1C = [("cross_0-40", D_.cb.values == 0), ("cross_40-130", D_.cb.values == 1), ("cross_130+", D_.cb.values == 2), ("target_crouched_no", ~D_.tcr.values), ("target_crouched_yes", D_.tcr.values)]
    for pn, pm in (("all_distances", np.ones(len(D_), bool)), ("500-1500", D_.dp.values == 1)):
        m0 = (D_.cls == "rifle").values & (D_.sspd.values < 40) & pm; M1[pn] = {}
        for nm_, gm in M1C: m = m0 & gm; M1[pn][nm_] = dict(head_of_hits=cell(hd_[m & hh].sum(), (m & hh).sum()), head_hit_per_shot=cell(hd_[m & hh].sum(), m.sum()))
    K["M1"] = M1
    # K1d: head given hit, same construction and split as T5c, hits only; K1c lookup scored on the same test rows (K1c cells were built on all 64 matches, so that lookup has seen the test rows)
    K["K1d"] = {}; nd = ["intercept", "log_dist", "target_cross/250", "target_crouched", "shooter_crouched", "burst_3-5", "burst_6-10", "burst_11+"]
    for c in CLASSES:
        Dc = trc[(trc.cls == c) & trc.hit]; bb_ = b4(Dc.bidx.values); y = Dc.hd.values.astype(float); f = Dc["first"].values
        X = np.column_stack([np.ones(len(Dc)), np.log(Dc.dist.values), Dc.tcross.values / 250, Dc.tcr.values, Dc.scr.values, bb_ == 1, bb_ == 2, bb_ == 3]).astype(float)
        o = dict(names=nd, n_train=int(f.sum()), n_test=int((~f).sum()))
        if f.sum() >= 100 and (~f).sum() >= 30 and 0 < y[f].mean() < 1:
            b_, se = logit(X[f], y[f]); lk = np.array([K["K1c"][c]["cells"][DP[q_]][B4[i_]]["used"] for q_, i_ in zip(Dc.dp.values[~f], bb_[~f])], dtype=float); lk = np.where(np.isfinite(lk), lk, y[f].mean())
            o.update(coef=b_.tolist(), se=se.tolist(), test_logloss=ll(y[~f], 1 / (1 + np.exp(-X[~f] @ b_))), k1c_lookup_test_logloss=ll(y[~f], lk), base_logloss=ll(y[~f], np.full((~f).sum(), y[f].mean())))
        else: o["note"] = "too few hits to fit"
        K["K1d"][c] = o
    # M2: K5 rifle 500-1500 pauses split by whether grid sight to the last target broke at any state row in the pause
    K["M2"] = {f"{a_}_sight_{b_}": k5(m & (G.brk.values == (b_ == "broken"))) for a_, m in (("moved", mv), ("stayed", ~mv)) for b_ in ("broken", "kept")}
    for a_, m in (("moved", mv), ("stayed", ~mv)):
        assert sum(K["M2"][f"{a_}_sight_{b_}"]["n"] for b_ in ("broken", "kept")) == K["K5"]["b"][a_]["n"], "M2 margin"
    # M3
    Z = S[S.m3.notna()]; bn = np.digitize(Z.bidx.values, [3, 6]); K["M3"] = {}
    for nm_, m in (("1-2", bn == 0), ("3-5", bn == 1), ("6+", bn == 2), ("all", bn >= 0)):
        z = Z[m]; n_ = len(z); cn = {c_: int((z.m3 == c_).sum()) for c_ in M3C}
        K["M3"][nm_] = dict(n=n_, sparse=n_ < 30, counts=cn, shares={c_: cn[c_] / max(n_, 1) for c_ in M3C}, sight_broken_who_moved_more={w_: int(((z.m3 == "sight_broken") & (z.m3mv == w_)).sum()) for w_ in ("shooter", "target")})
    gm = lambda m: G[m]
    def m2b(m):
        z = G[m]; sec = float(z.dur.sum()); sn = int(z.sh_n.sum()); ht = int(z.sh_hits.sum())
        return dict(n_pauses=int(len(z)), gap_seconds=sec, shots_at_player=sn, shots_per_s=sn / sec if sec else None, hits=ht, hits_per_shot=cell(ht, sn), head_share_of_hits=cell(z.sh_heads.sum(), ht), no_shot_pauses=cell((z.sh_n == 0).sum(), len(z)))
    pf = G.pre_n.values > 0
    K["M2b"] = dict(note="shots = enemy gun shots whose main-rule target is the pausing player; hits = those shots that hit that player (S.hit); OBSERVATIONAL",
        all_pauses={g_: m2b(m) for g_, m in (("moved", mv), ("stayed", ~mv))}, pre_fight_pauses={g_: m2b(m & pf) for g_, m in (("moved", mv), ("stayed", ~mv))},
        k5_hit_sources={g_: dict(k5_hits=int(G[m].taken.sum()), **{c_: int(G[m]["tk_" + c_].sum()) for c_ in ("target_is_player", "no_target", "other_target", "unmatched")}) for g_, m in (("moved", mv), ("stayed", ~mv))})
    for v_ in K["M2b"]["k5_hit_sources"].values(): assert v_["k5_hits"] == v_["target_is_player"] + v_["no_target"] + v_["other_target"] + v_["unmatched"], "M2b hit sources"
    R_ = S[S.cls == "rifle"]; kz = R_[R_.kvic >= 0]; lastk = kz[kz.bend == kz.t]
    K["M3_kills"] = dict(rifle_shots=int(len(R_)), kill_shots=int(len(kz)), kill_with_target_is_victim=int((kz.has & (kz.tgt == kz.kvic)).sum()), kill_with_other_target=int((kz.has & (kz.tgt != kz.kvic)).sum()), kill_with_no_target=int((~kz.has).sum()),
        kill_shots_last_of_burst=int(len(lastk)), last_of_burst_kill_no_target=int((~lastk.has).sum()), old_M3_classes_of_last_kill_shots_with_target={c_: int((lastk[lastk.has].m3 == c_).sum()) for c_ in M3C})
    Z = S[S.m3f.notna()]; bn = np.digitize(Z.bidx.values, [3, 6]); K["M3_fixed"] = {}
    for nm_, m in (("1-2", bn == 0), ("3-5", bn == 1), ("6+", bn == 2), ("all", bn >= 0)):
        z = Z[m]; n_ = len(z); cn = {c_: int((z.m3f == c_).sum()) for c_ in M3C}
        K["M3_fixed"][nm_] = dict(n=n_, sparse=n_ < 30, counts=cn, shares={c_: cn[c_] / max(n_, 1) for c_ in M3C})
    return K
def fcell(G, f): n = len(G); return cell(sum(bool(f(r_)) for r_ in G.itertuples()), n)
def main():
    t00 = time.time(); ms = sorted(p for p in D.iterdir() if (p / "events.parquet").exists()); assert len(ms) == 64
    smoke = "--smoke" in sys.argv
    if smoke: ms = ms[:1]
    SG = [segs(d, i) for i, d in enumerate(ms)]; CR = [crossings(g["hit"]) for g in SG]; nI = np.arange(len(ms))
    cat = lambda key, idx: np.concatenate([SG[i][key] for i in idx]); pl = lambda xy, m: los(xy[:, 0], xy[:, 1], xy[:, 2], xy[:, 3], m)
    lset = lambda idx, k: WALK | (sum(CR[i] for i in idx) >= k)  # see-through set: null cells crossed by >= k non-penetrating, non-smoke gun-hit segments
    odd, even = nI[nI % 2 == 1], nI[nI % 2 == 0]; ho = {}
    if len(odd):  # learn on odd matches, score on even matches only
        for k in (1, 2, 3): m = lset(odd, k); xy = cat("hit", even); ho[k] = dict(value=float(pl(xy, m).mean()), n=len(xy), see_cells=int((m & ~WALK).sum()))
        for k in ho: ho[k]["V3c_even"] = float(pl(cat("mid", even), lset(odd, k)).mean())
    kk = 2 if not ho or ho[2]["value"] >= THR["V3a"] or not (ho[1]["value"] >= THR["V3a"] and ho[1]["V3c_even"] < ho[1]["value"] - 0.2) else 1
    fin = lset(nI, kk); globals()["LM"] = fin
    hitA, farA, midA = cat("hit", nI), cat("far", nI), cat("mid", nI); v3c = dict(before=float(pl(midA, WALK).mean()), after=float(pl(midA, fin).mean()), n=len(midA))
    per = [proc(d, i) for i, d in enumerate(ms)]
    if smoke:
        r0 = per[0]; S0, F0 = r0["S"], r0["F"]
        assert len(S0) and S0.has.sum() and S0.hit.sum() and S0.losdur.notna().sum() and len(F0) and F0.peeker.notna().sum() and F0.t8.notna().sum() and F0.cover.notna().sum() and F0.t9.notna().sum() and len(r0["H"]), "smoke: empty field"
        assert r0["v1"]["total"] and r0["v2"]["total"], "smoke: V lines not computed"
        print("smoke ok", len(S0), int(S0.has.sum()), int(S0.hit.sum()), len(F0), r0["v1"], r0["v2"], f"{time.time() - t00:.0f}s", file=sys.stderr); return
    S = pd.concat([p["S"] for p in per], ignore_index=True); F = pd.concat([p["F"] for p in per], ignore_index=True); H = pd.concat([p["H"] for p in per], ignore_index=True)
    sm = lambda k, f: sum(p[k][f] for p in per)
    V = dict(V1=dict(value=sm("v1", "matched") / sm("v1", "total"), n=sm("v1", "total"), threshold=THR["V1"], what="gun player_hurt (penetrated null/0) matched to a weapon_fire by the same attacker within 2 ticks"),
        V2=dict(value=sm("v2", "picked") / sm("v2", "total"), n=sm("v2", "total"), threshold=THR["V2"], value_simple_rule_no_los=sm("v2", "picked_nolos") / sm("v2", "total"), what="matched hits where the target rule (LOS) picked the player hurt"),
        V3a=dict(value=(ho[kk]["value"] if ho else float(pl(hitA, fin).mean())), n=(ho[kk]["n"] if ho else len(hitA)), threshold=THR["V3a"], held_out=bool(ho), crossings_needed=kk, by_crossings=ho, value_plain_grid=float(pl(hitA, WALK).mean()), value_final_set_in_sample=float(pl(hitA, fin).mean()), what="LOS true on gun hits (penetrated null/0, not through smoke); see-through set learned on odd matches, scored on even matches"),
        V3b=dict(value=float((~pl(farA, fin)).mean()), n=len(farA), threshold=THR["V3b"], value_plain_grid=float((~pl(farA, WALK)).mean()), what="LOS false on random same-tick enemy pairs > 2500 units apart (80 per match, seeded), final see-through set"),
        V3c=dict(value=v3c["after"], n=v3c["n"], value_plain_grid=v3c["before"], report_only=True, what="LOS true on random same-tick enemy pairs 500-1500 apart (80 per match); if it jumps toward 1 the see-through set is useless"))
    Sh = S[S.hit & S.has]; kl = Sh.tkill.values; sh = lambda m, c: float((Sh[c].values[m] < 1).mean()) if c == "tspd" else float(Sh[c].values[m].mean())
    v4 = {c: dict(kill=sh(kl, c), other=sh(~kl, c)) for c in ("tspd", "tair")}; gap = max(abs(x["kill"] - x["other"]) for x in v4.values())
    V["V4"] = dict(value=float(gap), n=int(kl.sum()), n_other=int((~kl).sum()), threshold=0.05, speed_below_1=v4["tspd"], airborne=v4["tair"], what="killing shots vs non-killing hits: largest gap in share of targets with speed < 1 unit/s and share airborne (targets read at t-1)")
    for k in V: V[k]["pass"] = bool(V[k]["value"] >= THR[k]) if k in THR else (bool(V[k]["value"] <= 0.05) if k == "V4" else None)
    V3ok = V["V3a"]["pass"] and V["V3b"]["pass"]
    O = dict(validity=V, tables=tables(S, "", True), tables_simple_rule=tables(S, "_s", False))
    dr = collections.Counter(); [dr.update(p["dropped"]) for p in per]
    gr = lambda ids: sum(v for k, v in dr.items() if k in ids)
    O["dropped_fires"] = dict(n_gun_shots_total=int(len(S)), grenades=int(gr(P.GREN)), shotguns_25_27_29_35=int(gr({25, 27, 29, 35})), knives_and_other=int(sum(dr.values()) - gr(P.GREN) - gr({25, 27, 29, 35})), by_weapon_id={str(k): int(v) for k, v in sorted(dr.items())},
        note="Only classes rifle/pistol/sniper/smg (WCLS from postplant_targets) are shots. Grenades, shotguns (ids by item table, not checked by name), knives and all else are dropped. Gun shots by a shooter with no live state at the tick are dropped too.", n_shots_dead_shooter_dropped=None)
    O["tables"]["T6_burst_gap"] = {c: dict(n=int(S.gap[(S.cls == c) & S.gap.notna()].count()), median=float(S.gap[(S.cls == c) & S.gap.notna()].median())) for c in CLASSES}
    O["tables"]["T6_shot_gap"] = {c: dict(n=int(S.sgap[(S.cls == c) & S.sgap.notna()].count()), median=float(S.sgap[(S.cls == c) & S.sgap.notna()].median())) for c in CLASSES}  # ticks between consecutive gun shots by one shooter, gap < 5 s
    O["tables"].update(ktables(S, per, O["tables"]["T5"]))
    Hh = H.dropna(subset=["du"]).copy(); Hh["bin"] = [DBN[np.searchsorted(DB, x, side="right") - 1] for x in Hh.du]; T6 = {}
    for c in CLASSES:
        T6[c] = {}
        for b in DBN:
            G = Hh[(Hh.cls == c) & (Hh.bin == b)]; q = dict(n=int(len(G)), sparse=len(G) < 30, head=cell(G["head"].sum(), len(G)))
            for an, am in (("armored", True), ("unarmored", False)):
                Ga = G[G.arm == am]; hd, ot = Ga[Ga["head"]], Ga[~Ga["head"]]
                q[an] = dict(n=int(len(Ga)), sparse=len(Ga) < 30, head_share=cell(len(hd), len(Ga)), head_dmg=dict(n=int(len(hd)), mean=float(hd.dmg.mean()) if len(hd) else None, sparse=len(hd) < 30), other_dmg=dict(n=int(len(ot)), mean=float(ot.dmg.mean()) if len(ot) else None, sparse=len(ot) < 30))
            T6[c][b] = q
    O["tables"]["T6"] = T6
    Fl = F[F.los0]; T7 = {}
    for c in CLASSES + ["all"]:
        T7[c] = {}
        for q in range(3):
            G = Fl[(Fl.peeker.notna()) & (Fl.peeker != "amb") & ((Fl.cls == c) | (c == "all")) & (dpool(Fl.dist.values) == q)]
            T7[c][DP[q]] = dict(n_sightings_with_clear_peeker=int(len(G)), peeker_lands_first_hit=cell(G.pk_first.astype(bool).sum(), len(G)), peeker_wins=cell(G.pk_win.astype(bool).sum(), len(G)))
    O["tables"]["T7"] = dict(cells=T7, n_fights=int(len(F)), n_fights_los_at_first_hit=int(len(Fl)), n_sighting_began_within_6s=int(Fl.peeker.notna().sum()), n_ambiguous_peeker=int((Fl.peeker == "amb").sum()),
        note="peeker = fighter with the higher mean speed (+-8 ticks around sight onset) by >= 10 units/s; fights with no sight break in the prior 6 s or a speed gap < 10 are left out. wins = peeker kills the holder (first death in the fight).")
    T8 = {}
    G8 = F[F.t8.notna()]
    for k in sorted(G8.t8.unique()): G = G8[G8.t8 == k]; T8[k] = dict(n=int(len(G)), share=cell(len(G), len(G8)), victim_survives=cell(G.surv.sum(), len(G)), victim_kills_attacker=cell(G.kill.sum(), len(G)))
    CB = ["0-64", "64-160", "160-320", "320+"]; G8 = G8.assign(cb=np.digitize(G8.cover.values, (64, 160, 320))); T8c = {}
    for i, b in enumerate(CB):
        G = G8[G8.cb == i]; T8c[b] = dict(n=int(len(G)), victim_survives=cell(G.surv.sum(), len(G)), victim_kills_attacker=cell(G.kill.sum(), len(G)), fires_back=cell(G.t8.isin(["a_fire_keep_los", "c_fire_and_break"]).sum(), len(G)))
    O["tables"]["T8"] = dict(by_response=T8, by_cover_distance=T8c, n_excluded_no_los_at_first_hit=int((~F.los0).sum()),
        note="OBSERVATIONAL: players pick the response knowing health, position and what the enemy does, so these shares are not the effect of the response. (c) = fired and broke sight in the 1 s (order not distinguished). e = victim died in the window before firing or breaking sight.")
    N = F[F.out == "nobody_dies"]; T9 = {}
    for k in sorted(N.t9.dropna().unique()):
        G = N[N.t9 == k]; T9[k] = dict(share=cell(len(G), len(N)), median_victim_hp_left=float(G.hpl.median()), median_secs_to_sight_break=float(G.secs_brk.median()) if G.secs_brk.notna().any() else None)
    O["tables"]["T9"] = dict(by_end=T9, n_nobody_dies=int(len(N)), note="first applicable in the 3 s after the last hit, in the listed order; sight break needs a grid-LOS false sample (every 4 ticks).")
    O["meta"] = dict(matches=len(ms), halves="even/odd match order (as fit_shooting.py) for effects; T5 fits matches 0-31 and tests on 32-63", sparse="n < 30", v3_all_pass=bool(V3ok), run_seconds=None,
        confounds=["Target = enemy within 10 deg of yaw (2D bearing, pitch ignored) with grid LOS; hit chance is conditional on aim already near an enemy in sight, so wild misses sit in no-target (T10).",
            "Grid is built from where players stood: thin or unvisited cells read as no-LOS unless learned as see-through (crossed by hit segments); endpoints must be walkable. V3 measures this.",
            "Shooter speed, target speed, distance, weapon and crouch are correlated; raw diffs are confounded, adj_diff is standardised over 3 distance pools only.",
            "Target speed across the line uses velocity, not intent; a counter-strafing target is slowed by input before velocity drops.",
            "Hit = player_hurt on the chosen target by the shooter on the same tick (+-2). Wall-bangs count; a hit on someone else in the cone is a miss.",
            "Selection: fights/shots are those in pro rounds on one map; shooters choose when to fire; no tracking of crosshair placement beyond 10 deg.",
            "T7 peeker rule is by speed at sight onset; sight onsets use a 4-tick sample and a grid that can flicker."])
    O["meta"]["run_seconds"] = round(time.time() - t00)
    clean = lambda o: {k: clean(v) for k, v in o.items()} if isinstance(o, dict) else ([clean(v) for v in o] if isinstance(o, list) else (None if isinstance(o, float) and o != o else (o.item() if hasattr(o, "item") else o)))
    json.dump(clean(O), open(ROOT / "data/derived/shots.json", "w"), indent=1); (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/shots_result.txt").write_text(render(O, V3ok)); print(render(O, V3ok)[:3000])
def f3(v): return "  -  " if v is None else f"{v:.3f}"
# trailing space: a count followed by a distance label otherwise reads as a phone number to secret scanners
def cl(c): return f"{f3(c['p'])} n={c['n']}{'*' if c['sparse'] else ''} "
def cs(c): return f"{f3(c['p'])} n={c['n']}{'*' if c['n'] < 200 else ''} "
def krender(T):
    L = ["", "=== K: why movement matters (measurement; * = n < 200) ===", "K1a recoil: hit chance / head share of hits by burst index (all aimed shots | shooter speed < 40 at 500-1500)"]
    for c, r in T["K1a"].items():
        for v, z in r.items(): L.append(f"{c:7s}{v:15s}" + " ".join(f"{b}:{cs(x['hit'])} h{cs(x['head_of_hits'])}" for b, x in z.items()))
    L.append("K1b first aimed shot after a burst of >= 3, by seconds since previous shot (speed < 40; 0.15-0.25 is empty by the burst rule, a gap < 0.25 s stays in the burst)")
    for c, r in T["K1b"].items(): L.append(f"{c:7s}" + " ".join(f"{b}:{cs(x)}" for b, x in r.items()))
    k = T["K2"]; q = lambda z: f"n={z['n']}{'*' if z['n'] < 200 else ''} q1 {f3(z['q1'])} med {f3(z['median'])} q3 {f3(z['q3'])} s"
    L += [f"K2 kinematics, state rows every {k['sampling_seconds']:.4f} s ({k['state_rows_per_player']})", "stop 200->40: " + q(k["stop_200_to_40"]), "start 20->200: " + q(k["start_20_to_200"]), "crouch release -> 130: " + q(k["crouch_release_to_130"]) + f" releases {k['crouch_release_to_130']['n_releases']} ({k['crouch_release_to_130']['note']})", "top speed p95 by class held (standing | crouched)"]
    for c, r in k["top_speed_p95_by_class_held"].items(): L.append(f"{c:7s}" + " | ".join(f"{pn} {f3(z['p95'])} n={z['n']}{'*' if z['n'] < 200 else ''}" for pn, z in r.items()))
    L.append("K3 share of aimed shots fired crouched, class x distance x burst group")
    for c, r in T["K3"].items():
        for d_, z in r.items(): L.append(f"{c:7s}{d_:10s}" + " ".join(f"{b}:{cs(x)}" for b, x in z.items()))
    L.append("K4 T5b: T5 plus target_reversed, target_accel (same split; rows without a 0.25 s target history dropped)")
    for c, r in T["T5b"].items():
        L.append(f"{c} n_train={r['n_train']} n_test={r['n_test']} reversed={r['n_reversed']}" + (f" logloss T5b {r['test_logloss']:.4f} | T5 features same rows {r['t5_features_same_rows_test_logloss']:.4f} | T5 as stored {f3(r['t5_test_logloss_all_rows'])} | base {r['base_logloss']:.4f}" if "coef" in r else " too few"))
        if "coef" in r: L.append("   " + " ".join(f"{n_}={b:.3f}(se {s_:.3f})" for n_, b, s_ in zip(r["names"], r["coef"], r["se"])))
    L.append("T5c: T5 with burst index as bins (1-2 reference); held-out log loss beside T5")
    for c, r in T["T5c"].items():
        L.append(f"{c:7s}n_train={r['n_train']} n_test={r['n_test']} " + (f"logloss T5c {r['test_logloss']:.4f} | T5 {r['t5_test_logloss']:.4f} | base {r['base_logloss']:.4f}" if "coef" in r else "too few"))
        if "coef" in r: L.append("   " + " ".join(f"{n_}={b:.3f}(se {s_:.3f})" for n_, b, s_ in zip(r["names"], r["coef"], r["se"])))
    L.append("K1c head share of hits by class x distance x burst bin (hits n; * n < 200 uses the class x bin pool, shown as ->)")
    for c, r in T["K1c"].items():
        L.append(f"{c:7s}pooled " + " ".join(f"{b}:{f3(x['p'])} n={x['n']}" for b, x in r["pooled"].items()))
        for d_, z in r["cells"].items(): L.append(f"{c:7s}{d_:10s}" + " ".join(f"{b}:{f3(x['p'])} n={x['n']}{'*->' + f3(x['used']) if x['fallback'] else ''}" for b, x in z.items()))
    k5 = T["K5"]; a = k5["a"]; L += ["K5 rifle 500-1500, repeated bursts on one target in one sighting. " + k5["note"], f"a) gaps n={a['n_gaps']} median burst {a['median_burst_len_shots']:.1f} shots, gap {a['median_gap_s']:.3f} s, peak speed {a['median_peak_speed']:.0f}; moved {cs(a['share_moved'])} crouched throughout {cs(a['share_crouched_throughout'])}"]
    f5 = lambda z: f"n={z['n']}{'*' if z['n'] < 200 else ''} next first shot hit {cs(z['next_first_shot_hit'])} hits taken/s {f3(z['hits_taken_per_s']['rate'])} ({z['hits_taken_per_s']['hits']} hits in {z['hits_taken_per_s']['gap_seconds']:.0f} s)"
    for nm_, z in k5["b"].items(): L.append(f"b) {nm_:7s}{f5(z)}")
    for gb, r in k5["c"].items():
        for nm_, z in r.items(): L.append(f"c) {gb:9s}{nm_:7s}{f5(z)}")
    return L
def render(O, V3ok):
    L = ["* = sparse (n < 30). Cells are p (n). Hit chance = hit on the chosen target / shots with a target.", "", "VALIDITY (fixed lines)"]
    for k, v in O["validity"].items(): L.append(f"{k} {'REPORT' if v['pass'] is None else 'PASS' if v['pass'] else 'FAIL'} value {v['value']:.4f} (need {'<=' if k == 'V4' else '>='} {v.get('threshold', '-')}) n={v['n']}  {v['what']}")
    v3 = O["validity"]["V3a"]; L.append("V3a held-out (learn odd, score even) by crossings needed: " + "; ".join(f"{k}: {x['value']:.4f} n={x['n']} see-through cells {x['see_cells']} V3c(even) {x['V3c_even']:.4f}" for k, x in v3["by_crossings"].items()) + f"; used {v3['crossings_needed']}; plain grid {v3['value_plain_grid']:.4f}; final set in-sample {v3['value_final_set_in_sample']:.4f}")
    L.append(f"V3b plain grid {O['validity']['V3b']['value_plain_grid']:.4f}; V3c plain grid {O['validity']['V3c']['value_plain_grid']:.4f} -> final set {O['validity']['V3c']['value']:.4f}")
    v4 = O["validity"]["V4"]; L.append(f"V4 check: killing shots (n={v4['n']}) vs other hits (n={v4['n_other']}): speed<1 {v4['speed_below_1']['kill']:.3f} vs {v4['speed_below_1']['other']:.3f}; airborne {v4['airborne']['kill']:.3f} vs {v4['airborne']['other']:.3f}")
    L.append(f"V2 value with the simple rule (no sight check): {O['validity']['V2']['value_simple_rule_no_los']:.4f}")
    L.append("Tables that depend on V1: T1-T6 (hit = matched hurt). V2: T1-T5, T10 (target rule). V3: all LOS-based items (target rule, sight duration T1-T5 except via simple rule, T7, T8, T9)." + ("" if V3ok else " V3 FAILED: simple-rule (no sight check) versions follow after the main tables."))
    d = O["dropped_fires"]; L += ["", f"Gun shots kept {d['n_gun_shots_total']}; dropped weapon_fire: grenades {d['grenades']}, shotguns {d['shotguns_25_27_29_35']}, knives/other {d['knives_and_other']}"]
    def tabs(T, tag):
        L.extend(["", f"=== {tag} ===", "T1 hit chance, class x distance bin"]); [L.append(f"{c:7s}" + " ".join(f"{b}:{cl(x)}" for b, x in r.items())) for c, r in T["T1"].items()]
        L.append("T2 hit chance by shooter speed; share of all shots in band; median speed 0.25 s before / at shot")
        for c, r in T["T2"].items(): L.append(f"{c:7s}" + " ".join(f"{b}:{cl(x)}" for b, x in r["hit_by_speed"].items()) + " | share " + " ".join(f"{b}:{cl(x)}" for b, x in r["share_of_all_shots"].items()) + f" | median {r['median_speed']['before_0_25s']:.0f}->{r['median_speed']['at_shot']:.0f} n={r['median_speed']['n']}")
        L.append("T3 target cross speed x class x distance pool")
        for c, r in T["T3"].items():
            for q, z in r.items(): L.append(f"{c:7s}{q:10s}" + " ".join(f"{b}:{cl(x)}" for b, x in z.items()))
        L.append("T4 burst index; shooter crouched; target crouched; target in air")
        for c, r in T["T4"].items():
            for k, z in r.items(): L.append(f"{c:7s}{k:17s}" + " ".join(f"{b}:{cl(x)}" for b, x in z.items()))
        L.append("T5 logistic (train matches 0-31, test 32-63)")
        for c, r in T["T5"].items():
            L.append(f"{c} n_train={r['n_train']} n_test={r['n_test']}" + (" " + r["note"] if "note" in r else f" acc {r['test_acc']:.3f} vs base {r['base_acc']:.3f}; logloss {r['test_logloss']:.4f} vs base {r['base_logloss']:.4f}"))
            if "coef" in r: L.append("   " + " ".join(f"{n_}={b:.3f}(se {s:.3f})" for n_, b, s in zip(r["names"], r["coef"], r["se"])))
        L.append("Effects (diff = A minus B, adj = distance-pool standardised; even/odd halves) top 15 by |adj| with both n >= 100")
        ef = [(k, v) for k, v in T["effects"].items() if v["adj_diff"] is not None and v["a"]["n"] >= 100 and v["b"]["n"] >= 100]; ef.sort(key=lambda kv: -abs(kv[1]["adj_diff"]))
        for k, v in ef[:15]: L.append(f"{k:48s} A {cl(v['a'])} B {cl(v['b'])} diff {f3(v['diff'])} adj {f3(v['adj_diff'])} even {f3(v['even']['diff'])} (n {v['even']['a']['n']}/{v['even']['b']['n']}) odd {f3(v['odd']['diff'])} (n {v['odd']['a']['n']}/{v['odd']['b']['n']})")
        L.append("T10 no target share of gun shots; of those, share that still hurt someone")
        for c, r in T["T10"].items(): L.append(f"{c:7s}no_target {cl(r['no_target'])}  hurt_someone {cl(r['no_target_but_hit_someone'])}")
    tabs(O["tables"], "MAIN RULE (target with grid line of sight)")
    T = O["tables"]; L.append("median ticks between shots inside a burst: " + " ".join(f"{c} {v['median']:.1f} (n={v['n']})" for c, v in T["T6_burst_gap"].items()))
    L += ["", "T6 damage per hit (all matched gun hurts): head share; mean damage head/other; armored | unarmored"]
    for c, r in T["T6"].items():
        for b, q in r.items(): L.append(f"{c:7s}{b:10s}n={q['n']}{'*' if q['sparse'] else ''} head {cl(q['head'])} | " + " | ".join(f"{a} n={q[a]['n']}{'*' if q[a]['sparse'] else ''} head_dmg {f3(q[a]['head_dmg']['mean'])}(n={q[a]['head_dmg']['n']}) other {f3(q[a]['other_dmg']['mean'])}(n={q[a]['other_dmg']['n']})" for a in ("armored", "unarmored")))
    t7 = T["T7"]; L += ["", f"T7 peeker vs holder. fights {t7['n_fights']}, LOS at first hit {t7['n_fights_los_at_first_hit']}, sighting began within 6 s {t7['n_sighting_began_within_6s']}, ambiguous {t7['n_ambiguous_peeker']}", t7["note"]]
    for c, r in t7["cells"].items():
        for q, z in r.items(): L.append(f"{c:7s}{q:10s}first hit by peeker {cl(z['peeker_lands_first_hit'])}  peeker wins {cl(z['peeker_wins'])}")
    t8 = T["T8"]; L += ["", "T8 response to being hit (1 s after first hit). " + t8["note"], f"excluded (no grid LOS at first hit): {t8['n_excluded_no_los_at_first_hit']}"]
    for k, z in t8["by_response"].items(): L.append(f"{k:18s}n={z['n']}{'*' if z['n'] < 30 else ''} share {cl(z['share'])} survives {cl(z['victim_survives'])} kills attacker {cl(z['victim_kills_attacker'])}")
    L.append("by cover distance (victim to nearest no-sight cell)")
    for b, z in t8["by_cover_distance"].items(): L.append(f"{b:8s}n={z['n']}{'*' if z['n'] < 30 else ''} survives {cl(z['victim_survives'])} kills attacker {cl(z['victim_kills_attacker'])} fires back {cl(z['fires_back'])}")
    t9 = T["T9"]; L += ["", f"T9 why nobody died (n={t9['n_nobody_dies']}). " + t9["note"]]
    for k, z in t9["by_end"].items(): L.append(f"{k:32s}{cl(z['share'])} median victim hp left {f3(z['median_victim_hp_left'])} median s to sight break {f3(z['median_secs_to_sight_break'])}")
    if not V3ok: tabs(O["tables_simple_rule"], "SIMPLE RULE (within 10 deg of yaw, no sight check) - T1-T5, T10 only")
    L += krender(O["tables"]) + ["", "M1/K1d/M2/M3 (full numbers in shots.json tables)"] + [f"M3 {k}: n={v['n']} " + " ".join(f"{c}={x:.3f}" for c, x in v["shares"].items()) for k, v in O["tables"]["M3"].items()] + ["", "CONFOUNDS"] + ["- " + c for c in O["meta"]["confounds"]] + [f"run seconds {O['meta']['run_seconds']}"]
    return "\n".join(L) + "\n"
main()
