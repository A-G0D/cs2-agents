# Intent engine: rule-based intent labels + causal observable state + per-player-theta softmax MLP (numpy, hand grads).
# python scripts/intent.py stage0 | stage1 DIR IDX | train
import glob, os, pickle, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SRC = f"{ROOT}/data/cs1k/de_dust2"; D = f"{ROOT}/data/derived/intent"
STEP = 16; SPS = 4.0; W = 24; GRID = 8; MINWIN = 8   # 0.25 s steps; 6 s window; 2 s grid
INTENTS = ["hold", "advA", "advB", "rotate", "lurk", "trade", "entry", "retreat", "plant", "retake", "save", "utility", "roam"]
K = len(INTENTS); IX = {n: i for i, n in enumerate(INTENTS)}
WCLS = [{1, 2, 3, 4, 30, 32, 36, 61, 63}, {17, 19, 23, 24, 26, 33, 34}, {7, 8, 10, 13, 16, 39, 60}, {9, 11, 38, 40}, {14, 25, 27, 28, 29, 35}, {42, 59, 500}, {43, 44, 45, 46, 47, 48}, {49}]
NW = len(WCLS) + 1


def wcls(w):
    for k, s in enumerate(WCLS):
        if w in s: return k
    return len(WCLS)


def consts():
    return pickle.load(open(f"{D}/consts.pkl", "rb"))


def stage0():
    import duckdb
    con = duckdb.connect(); con.execute("set memory_limit='1GB'; set threads=2")
    cnt, sx, sy, sp = {}, {}, {}, {2: [], 3: []}
    for d in sorted(glob.glob(f"{SRC}/*/")):
        for p, n, x, y in con.sql(f"select last_place_name,count(*),sum(pos_x),sum(pos_y) from '{d}/states.parquet' where player_alive and last_place_name is not null group by 1").fetchall():
            cnt[p] = cnt.get(p, 0) + n; sx[p] = sx.get(p, 0) + x; sy[p] = sy.get(p, 0) + y
        for tm, x, y in con.sql(f"select s.team_num,avg(pos_x),avg(pos_y) from '{d}/states.parquet' s join (select tick,round_idx from '{d}/events.parquet' where event='round_freeze_end') e using(tick,round_idx) where s.team_num in (2,3) group by 1").fetchall():
            sp[tm].append((x, y))
    vocab = [p for p, _ in sorted(cnt.items(), key=lambda kv: -kv[1])[:40]]
    cen = np.array([[sx[p] / cnt[p], sy[p] / cnt[p]] for p in vocab] + [[0, 0]])
    SA = cen[vocab.index("BombsiteA")]; SB = cen[vocab.index("BombsiteB")]
    psite = np.array([int(np.hypot(*(c - SB)) < np.hypot(*(c - SA))) for c in cen]); psite[-1] = -1
    c = dict(vocab=vocab, cen=cen, SITE=np.array([SA, SB]), psite=psite, spawn={t: np.mean(v, 0) for t, v in sp.items()})
    pickle.dump(c, open(f"{D}/consts.pkl", "wb")); print(len(vocab), SA, SB, c["spawn"], vocab[:8])


def load_rounds(d):
    """-> list of round dicts: dense per-0.25s arrays (10,S) + event lists with ticks relative to freeze end."""
    import duckdb, pandas as pd
    C = consts(); pix = {p: i for i, p in enumerate(C["vocab"])}; P = len(C["vocab"])
    con = duckdb.connect(); con.execute("set memory_limit='1GB'; set threads=2")
    ev = con.sql(f"select tick,round_idx rd,event,player_id,attacker_id,site from '{d}/events.parquet'").df()
    fe = ev[ev.event == "round_freeze_end"].set_index("rd").tick; re_ = ev[ev.event == "round_end"].groupby("rd").tick.min()
    rr = pd.DataFrame({"rd": fe.index, "t0": fe.values}).merge(re_.rename("t1").reset_index(), on="rd")
    con.register("rr", rr)
    st = con.sql(f"""select s.tick,s.round_idx rd,s.player_id slot,pos_x x,pos_y y,last_place_name pl,health hp,active_weapon_id w,balance m,has_bomb hb,
        s.team_num tm,player_alive al,rr.t0 from '{d}/states.parquet' s join rr on s.round_idx=rr.rd and s.tick between rr.t0 and rr.t1
        and (s.tick-rr.t0)%{STEP}=0 where s.team_num in (2,3)""").df()
    out = []
    for rd in sorted(st.rd.unique()):
        g = st[st.rd == rd]; t0 = int(g.t0.iloc[0]); S = int((g.tick.max() - t0) // STEP + 1); k = ((g.tick.values - t0) // STEP).astype(int); s = g.slot.values.astype(int)
        def A(col, dt=float, fill=np.nan):
            a = np.full((10, S), fill, dt); a[s, k] = g[col].values; return a
        al = A("al", bool, False); x = A("x"); y = A("y"); x[~al] = np.nan; y[~al] = np.nan
        pl = np.full((10, S), P, int); pl[s, k] = [pix.get(p, P) for p in g.pl.fillna("").values]
        lpl = pl.copy()
        for q in range(10):  # forward-fill last place through death
            for j in range(1, S):
                if not al[q, j]: lpl[q, j] = lpl[q, j - 1]
        team = np.zeros(10, int); team[s] = g.tm.values
        e = ev[(ev.rd == rd) & (ev.tick >= t0)]; rt = lambda q: (q.tick.values - t0).astype(int)
        h = e[(e.event == "player_hurt") & e.attacker_id.notna() & e.player_id.notna()]; kl = e[(e.event == "player_death") & e.attacker_id.notna() & e.player_id.notna()]
        pn = e[e.event == "bomb_planted"]; df_ = e[e.event == "bomb_defused"]; gn = e[e.event == "grenade_thrown"]
        out.append(dict(rd=int(rd), S=S, x=x, y=y, al=al, lpl=lpl, pl=pl, hp=A("hp"), wc=np.vectorize(wcls)(np.nan_to_num(A("w")).astype(int)), money=A("m"), hb=A("hb", bool, False), team=team,
            hurt=list(zip(rt(h), h.attacker_id.astype(int), h.player_id.astype(int))), kill=list(zip(rt(kl), kl.attacker_id.astype(int), kl.player_id.astype(int))),
            plant=[(int(a), int(p), int("B" in str(sn))) for a, p, sn in zip(rt(pn), pn.player_id, pn.site)],
            defuse=[(int(a), int(p)) for a, p in zip(rt(df_), df_.player_id)], nade=[(int(a), int(p)) for a, p in zip(rt(gn), gn.player_id)]))
    return out


def nearest_site(C, x, y):
    return int(np.hypot(*(C["SITE"][1] - (x, y))) < np.hypot(*(C["SITE"][0] - (x, y))))


def feats(R, slot, i, trig, prev, C):
    """Observable state at step i. Reads only array columns <= i and events with rel tick <= 16*i."""
    P = len(C["vocab"]); lim = STEP * i; team = R["team"][slot]; t = i / SPS
    mates = [q for q in range(10) if R["team"][q] == team and q != slot]; ens = [q for q in range(10) if R["team"][q] not in (0, team)]
    own = np.zeros(P + 1); own[R["lpl"][slot, i]] = 1
    mh = np.zeros(P + 1)
    for q in mates:
        if R["al"][q, i]: mh[R["lpl"][q, i]] += 1
    n_own = 1 + sum(bool(R["al"][q, i]) for q in mates)
    kills = [(r, v) for r, a, v in R["kill"] if r <= lim]
    n_en = len(ens) - sum(R["team"][v] != team for _, v in kills)
    seen = np.zeros(P + 1); sage = 1e9; sinfo = [0.0, 0.0]; isite, iage = -1, 1e9
    for r, a, v in R["hurt"] + R["kill"]:
        if r > lim: continue
        ta, tv = R["team"][a], R["team"][v]
        if ta == tv: continue
        o = v if ta == team else (a if tv == team else -1)
        if o < 0 or R["team"][o] == team: continue
        p = R["lpl"][o, min(r // STEP, R["S"] - 1)]; age = (lim - r) / 64.0; dc = np.exp(-age / 30)
        seen[p] = max(seen[p], dc); sage = min(sage, age)
        if C["psite"][p] >= 0: sinfo[C["psite"][p]] = max(sinfo[C["psite"][p]], dc)
        if age < iage and C["psite"][p] >= 0: iage, isite = age, int(C["psite"][p])
    md = np.zeros(P + 1); mdage = 1e9
    for r, a, v in R["kill"]:
        if r <= lim and R["team"][v] == team and v != slot:
            age = (lim - r) / 64.0; p = R["lpl"][v, min(r // STEP, R["S"] - 1)]; md[p] = max(md[p], np.exp(-age / 30)); mdage = min(mdage, age)
    pl_ = [(r, p, s) for r, p, s in R["plant"] if r <= lim]; planted = float(bool(pl_)); psite = pl_[0][2] if pl_ else -1
    carrier_me = float(R["hb"][slot, i]); carrier_mate = float(any(R["hb"][q, i] for q in mates if R["al"][q, i]))
    x0, y0 = R["x"][slot, i], R["y"][slot, i]; j = max(0, i - 16)
    past = np.hypot(x0 - np.nan_to_num(R["x"][slot, j], nan=x0), y0 - np.nan_to_num(R["y"][slot, j], nan=y0)); j1 = max(0, i - 4)
    sp1 = np.hypot(x0 - np.nan_to_num(R["x"][slot, j1], nan=x0), y0 - np.nan_to_num(R["y"][slot, j1], nan=y0))
    md_ = [np.hypot(R["x"][q, i] - x0, R["y"][q, i] - y0) for q in mates if R["al"][q, i]]; mnear = min(md_) if md_ else 3000.0
    wc = np.zeros(NW); wc[R["wc"][slot, i]] = 1
    tg = np.zeros(4); tg[trig] = 1; pv = np.zeros(K + 1); pv[prev] = 1
    sc = np.array([t / 100, (t / 100) ** 2, float(team == 2), n_own / 5, n_en / 5, R["hp"][slot, i] / 100, R["money"][slot, i] / 16000, planted, float(psite == 0), float(psite == 1),
                   carrier_me, carrier_mate, past / 500, sp1 / 150, min(mnear, 3000) / 1000, np.exp(-sage / 30) if sage < 1e8 else 0, np.exp(-mdage / 30) if mdage < 1e8 else 0, *sinfo])
    x = np.concatenate([sc, wc, tg, pv, own, mh / 4, seen, md]).astype(np.float32)
    meta = np.array([t, float(team == 2), nearest_site(C, x0, y0), isite, iage if iage < 1e8 else -1, mnear, n_own, n_en, planted, trig, psite])
    return x, meta


def label(R, slot, i, C):
    """Rule-based intent of the next W steps (uses the future by design). -> (intent idx, target place idx)."""
    al = R["al"][slot]; last = int(np.where(al)[0][-1]); e = min(i + W, last)
    if e - i < MINWIN: return None
    team = R["team"][slot]; side = "T" if team == 2 else "CT"; own_sp = C["spawn"][team]; en_sp = C["spawn"][5 - team]
    xs, ys = R["x"][slot, i:e + 1], R["y"][slot, i:e + 1]; p0 = np.array([xs[0], ys[0]]); pe = np.array([xs[-1], ys[-1]])
    disp = np.hypot(*(pe - p0)); mx = np.nanmax(np.hypot(xs - p0[0], ys - p0[1]))
    d = lambda p, q: float(np.hypot(*(p - q)))
    lim0, lim1 = STEP * i, STEP * e; t = i / SPS
    mates = [q for q in range(10) if R["team"][q] == team and q != slot]; ens = [q for q in range(10) if R["team"][q] not in (0, team)]
    n_own = 1 + sum(bool(R["al"][q, i]) for q in mates); n_en = len(ens) - sum(R["team"][v] != team for r, a, v in R["kill"] if r <= lim0)
    pl_all = R["plant"]; pb = [s for r, p, s in pl_all if r <= lim0]; pin = [(r, p, s) for r, p, s in pl_all if lim0 <= r <= lim1]
    tgt = int(R["lpl"][slot, e]); L = None
    obj = C["SITE"][pb[0]] if pb else C["SITE"][nearest_site(C, *pe)]
    dmg = any(lim0 <= r <= lim1 and slot in (a, v) and R["team"][a] != R["team"][v] for r, a, v in R["hurt"])
    nade = any(lim0 <= r <= lim1 and p == slot for r, p in R["nade"])
    toen = d(p0, en_sp) - d(pe, en_sp); toown = d(p0, own_sp) - d(pe, own_sp)
    mdist = lambda k: min([np.hypot(R["x"][q, k] - R["x"][slot, k], R["y"][q, k] - R["y"][slot, k]) for q in mates if R["al"][q, k]] or [3000.0])
    d0, d1 = [d(p0, C["SITE"][s]) for s in (0, 1)], [d(pe, C["SITE"][s]) for s in (0, 1)]
    if any(p == slot for r, p, s in pin): L = "plant"
    elif pb and team == 3 and (d(pe, obj) < 700 or d(p0, obj) - d(pe, obj) > 300 or any(lim0 <= r <= lim1 and p == slot for r, p in R["defuse"])): L = "retake"
    elif (pb or t > 90) and n_own < n_en and d(pe, obj) > 1200 and d(p0, obj) - d(pe, obj) < 100: L = "save"
    elif dmg and toen > 150: L = "entry"
    elif nade: L = "utility"
    elif toown > 350 and disp > 400: L = "retreat"
    else:
        mn = np.mean([mdist(k) for k in range(i, e + 1, 4)])
        if mn > 1200 and mdist(i) > 1200 and d(p0, en_sp) < d(p0, own_sp): L = "lurk"
        else:
            s0, s1 = nearest_site(C, *p0), nearest_site(C, *pe)
            if s0 != s1 and disp > 700 and d0[s0] < 1800: L = "rotate"
            else:
                tr = False
                for q in mates:
                    if R["al"][q, i] and R["al"][q, e] and mdist(i) < 600 and mdist(e) < 600 and R["al"][q, i] and \
                       d(np.array([R["x"][q, i], R["y"][q, i]]), en_sp) - d(np.array([R["x"][q, e], R["y"][q, e]]), en_sp) > 300 and disp > 100: tr = True; break
                if tr: L = "trade"
                else:
                    X = int(d1[1] < d1[0])
                    if d0[X] - d1[X] > 400: L = "advB" if X else "advA"
                    elif mx < 250: L = "hold"
                    else: L = "roam"
    return IX[L], tgt


def build_round(R, mi, C):
    rows = []
    P = len(C["vocab"]); lab = {}
    for slot in range(10):
        if R["team"][slot] == 0 or not R["al"][slot].any(): continue
        last = int(np.where(R["al"][slot])[0][-1]); team = R["team"][slot]; cand = {i: 0 for i in range(0, last + 1, GRID)}
        for r, a, v in R["hurt"]:
            if slot in (a, v) and R["team"][a] != R["team"][v]: cand[r // STEP] = 1; break
        for r, a, v in R["kill"]:
            if R["team"][v] == team and v != slot: cand[r // STEP] = 2
        for r, p, s in R["plant"]: cand[r // STEP] = 3
        per = {}
        for i in range(0, last + 1, GRID):
            if R["al"][slot, i]: per[i] = label(R, slot, i, C)
        for i in sorted(cand):
            if i > last or not R["al"][slot, i] or i >= R["S"]: continue
            lb = label(R, slot, i, C)
            if lb is None: continue
            j = ((i - W) // GRID) * GRID
            pv = per[j][0] if (i - W >= 0 and per.get(j) is not None) else K
            x, meta = feats(R, slot, i, cand[i], pv, C)
            mt = [q for q in range(10) if R["team"][q] == team and q != slot]; mt = (mt + [-1] * 4)[:4]
            rows.append((x, lb[0], lb[1], mi * 10 + slot, R["rd"], mt, meta))
    return rows


def stage1(d, mi):
    C = consts(); rs = load_rounds(d); out = []
    for k, R in enumerate(rs):
        for x, yi, yt, u, rd, mt, meta in build_round(R, mi, C): out.append((x, yi, yt, u, mi, k % 2, k, mt, meta))
    cols = list(zip(*out)); n = len(out)
    np.savez_compressed(f"{D}/m{mi:02d}.npz", X=np.stack(cols[0]), yi=np.array(cols[1]), yt=np.array(cols[2]), u=np.array(cols[3]), m=np.array(cols[4]), par=np.array(cols[5]),
                        rk=np.array(cols[6]), mates=np.array(cols[7]), meta=np.stack(cols[8]))
    print(mi, os.path.basename(d.rstrip("/")), n, flush=True)

if __name__ == "__main__" and sys.argv[1] == "stage0": stage0()
if __name__ == "__main__" and sys.argv[1] == "stage1": stage1(sys.argv[2], int(sys.argv[3]))


# ---------------------------------------------------------------- features doc / names
def feat_doc(C):
    P1 = len(C["vocab"]) + 1; V = C["vocab"] + ["<none>"]
    d = [("t_s_over100", "seconds since freeze end /100 (step i at 0.25 s: i/4/100)"), ("t_sq", "t_s_over100 squared"), ("is_T", "1 if own team_num==2 (T) else 0"),
         ("n_own", "alive own-team players incl. self, /5"), ("n_enemy", "(5 - enemy deaths seen in player_death events with tick<=now)/5; enemy alive state itself is NOT observed"),
         ("hp", "own health/100"), ("money", "own balance/16000"), ("planted", "1 if bomb_planted event with tick<=now"), ("plantA", "planted and site A"), ("plantB", "planted and site B"),
         ("bomb_me", "own has_bomb"), ("bomb_mate", "any alive teammate has_bomb"), ("move4s", "euclid(own xy now, own xy 16 steps(4 s) ago)/500; 0 if prior pos missing"),
         ("move1s", "euclid(own xy now, own xy 4 steps ago)/150"), ("mate_near", "min(dist to nearest alive teammate, 3000)/1000 (3000 if none)"),
         ("info_recency", "exp(-age_s/30) of newest hurt/death event between both teams (age=(now-event tick)/64); 0 if none"), ("mate_death_recency", "exp(-age_s/30) of newest teammate death (not self); 0 if none"),
         ("info_siteA", "max exp(-age/30) over hurt/death events where the enemy party stood at a place nearer site A (place centroid nearer SITE A)"), ("info_siteB", "same for site B")]
    d += [(f"wclass{k}", f"active weapon class one-hot {k} (0 pistol ids 1,2,3,4,30,32,36,61,63; 1 smg 17,19,23,24,26,33,34; 2 rifle 7,8,10,13,16,39,60; 3 sniper 9,11,38,40; 4 heavy 14,25,27,28,29,35; 5 knife 42,59,500; 6 nade 43-48; 7 c4 49; 8 other)") for k in range(NW)]
    d += [(f"trig{k}", f"decision trigger one-hot ({['periodic 2 s','first contact (own first hurt event with enemy)','teammate death','bomb plant'][k]})") for k in range(4)]
    d += [(f"prev_{n}", "previous intent one-hot: label of periodic grid point >=6 s (24 steps) earlier, at 2 s grid; 'none' if absent") for n in INTENTS + ["none"]]
    d += [(f"own_{p}", f"own last_place_name one-hot ({p}); last place forward-filled after death") for p in V]
    d += [(f"mates_{p}", f"count of alive teammates (excl. self) at place {p}, /4") for p in V]
    d += [(f"enemy_seen_{p}", f"max exp(-age/30) of enemy sightings (hurt/death events) located at {p} (place of the enemy at event time)") for p in V]
    d += [(f"mate_death_{p}", f"max exp(-age/30) of teammate deaths at {p}") for p in V]
    return d


def smax(L):
    L = L - L.max(1, keepdims=True); e = np.exp(L); return e / e.sum(1, keepdims=True)


class Net:
    def __init__(s, nin, nu, H, P1, d, seed, side=True):
        r = np.random.RandomState(seed); s.d = d; s.side = side
        s.p = dict(W1=r.randn(nin, H) * np.sqrt(2 / nin), b1=np.zeros(H), W2=r.randn(H, K) * .1, b2=np.zeros(K), W3=r.randn(H, P1) * .1, b3=np.zeros(P1),
                   Ui=r.randn(K, d) * .3, Ut=r.randn(P1, d) * .3, th=np.zeros((nu, d)), ths=np.zeros((nu * 2, d)))
        s.m = {k: np.zeros_like(v) for k, v in s.p.items()}; s.v = {k: np.zeros_like(v) for k, v in s.p.items()}; s.t = 0

    def teff(s, u, side, mode="own", mates=None):
        p = s.p
        if mode == "zero": return np.zeros((len(u), s.d))
        if mode == "own": return p["th"][u] + (p["ths"][u * 2 + side] if s.side else 0)
        # mate: mean over the 4 teammate slots of (theta + side-theta); u//10*10+slot
        out = np.zeros((len(u), s.d)); n = np.zeros(len(u))
        for j in range(4):
            q = (u // 10) * 10 + mates[:, j]; ok = mates[:, j] >= 0
            v = p["th"][np.where(ok, q, 0)] + (p["ths"][np.where(ok, q, 0) * 2 + side] if s.side else 0)
            out += v * ok[:, None]; n += ok
        return out / np.maximum(n, 1)[:, None]

    def fwd(s, X, T):
        p = s.p; h = np.maximum(X @ p["W1"] + p["b1"], 0)
        return h, h @ p["W2"] + p["b2"] + T @ p["Ui"].T, h @ p["W3"] + p["b3"] + T @ p["Ut"].T

    def step(s, X, yi, yt, u, side, lam, N, lr=2e-3):
        p = s.p; B = len(X); T = s.teff(u, side); h, Li, Lt = s.fwd(X, T)
        gi = smax(Li); gi[np.arange(B), yi] -= 1; gi /= B; gt = smax(Lt); gt[np.arange(B), yt] -= 1; gt /= B
        g = dict(W2=h.T @ gi, b2=gi.sum(0), W3=h.T @ gt, b3=gt.sum(0), Ui=gi.T @ T + 1e-4 * p["Ui"], Ut=gt.T @ T + 1e-4 * p["Ut"])
        gh = (gi @ p["W2"].T + gt @ p["W3"].T) * (h > 0); g["W1"] = X.T @ gh; g["b1"] = gh.sum(0)
        gT = gi @ p["Ui"] + gt @ p["Ut"]; g["th"] = np.zeros_like(p["th"]); np.add.at(g["th"], u, gT); g["ths"] = np.zeros_like(p["ths"])
        if s.side: np.add.at(g["ths"], u * 2 + side, gT)
        g["th"] += 2 * lam * p["th"] / N * (B / B); g["ths"] += 2 * lam * p["ths"] / N
        g["th"] *= 1; s.t += 1
        for k in p:
            s.m[k] = .9 * s.m[k] + .1 * g[k]; s.v[k] = .999 * s.v[k] + .001 * g[k] ** 2
            p[k] -= lr * (s.m[k] / (1 - .9 ** s.t)) / (np.sqrt(s.v[k] / (1 - .999 ** s.t)) + 1e-8)

    def logp(s, X, yi, yt, T):
        _, Li, Lt = s.fwd(X, T); a = np.log(smax(Li)[np.arange(len(X)), yi] + 1e-12); b = np.log(smax(Lt)[np.arange(len(X)), yt] + 1e-12)
        return a, b, Li.argmax(1) == yi, Lt.argmax(1) == yt


def loadall():
    fs = sorted(glob.glob(f"{D}/m[0-9][0-9].npz")); z = [np.load(f) for f in fs]
    return {k: np.concatenate([a[k] for a in z]) for k in ["X", "yi", "yt", "u", "m", "par", "rk", "mates", "meta"]}


def fit(A, tr, ho, lam, side, d=12, H=64, epochs=40, seed=0, log=None):
    side_ = A["meta"][:, 1].astype(int); nu = int(A["u"].max()) + 1
    net = Net(A["X"].shape[1], nu, H, len(consts()["vocab"]) + 1, d, seed, side); r = np.random.RandomState(seed); best = (1e9, None, 0); N = len(tr)
    for ep in range(epochs):
        pm = r.permutation(tr)
        for b in range(0, N, 1024):
            ix = pm[b:b + 1024]; net.step(A["X"][ix], A["yi"][ix], A["yt"][ix], A["u"][ix], side_[ix], lam, N)
        a, b_, _, _ = net.logp(A["X"][ho], A["yi"][ho], A["yt"][ho], net.teff(A["u"][ho], side_[ho]))
        L = -(a.mean() + b_.mean())
        if log: print(f"  lam={lam} side={side} ep{ep} holdout {L:.4f}", file=log, flush=True)
        if L < best[0] - 1e-4: best = (L, {k: v.copy() for k, v in net.p.items()}, ep)
        elif ep - best[2] >= 4: break
    net.p = best[1]; return net, best[0], best[2]


def boot(mm, x, nb=2000, seed=0):
    um = np.unique(mm); s = np.array([x[mm == q].sum() for q in um]); n = np.array([(mm == q).sum() for q in um]); r = np.random.RandomState(seed)
    ix = r.randint(0, len(um), (nb, len(um))); v = s[ix].sum(1) / n[ix].sum(1); return s.sum() / n.sum(), np.percentile(v, 2.5), np.percentile(v, 97.5)


def evaluate(net, A, te, out):
    C = consts(); side = A["meta"][:, 1].astype(int); X, yi, yt, u, mt = A["X"][te], A["yi"][te], A["yt"][te], A["u"][te], A["mates"][te]; sd = side[te]; mm = A["m"][te]
    R = {}
    for nm, T in [("own", net.teff(u, sd)), ("mate", net.teff(u, sd, "mate", mt)), ("global", net.teff(u, sd, "zero"))]: R[nm] = net.logp(X, yi, yt, T)
    # freq baseline: own-unit marginals from par-0 rows, Dirichlet alpha=5 toward global
    P1 = len(C["vocab"]) + 1; tr0 = A["par"] == 0; nu = int(A["u"].max()) + 1
    def marg(y, nc):
        g = np.bincount(y[tr0], minlength=nc) + 1.0; g /= g.sum(); cu = np.zeros((nu, nc)); np.add.at(cu, (A["u"][tr0], y[tr0]), 1)
        return (cu + 5 * g) / (cu.sum(1, keepdims=True) + 5)
    mi, mtg = marg(A["yi"], K), marg(A["yt"], P1)
    fi, ft = mi[u], mtg[u]
    R["freq"] = (np.log(fi[np.arange(len(u)), yi]), np.log(ft[np.arange(len(u)), yt]), fi.argmax(1) == yi, ft.argmax(1) == yt)
    lines = ["method   intent_ll        target_ll        intent_top1   target_top1   (mean over %d par-1 rows; 95%% match-bootstrap CI)" % len(u)]
    for nm in ["own", "mate", "global", "freq"]:
        a, b, c, e = R[nm]; f = lambda x: "%.4f[%.4f,%.4f]" % boot(mm, x)
        lines.append(f"{nm:7s} {f(a)} {f(b)} {f(c.astype(float))} {f(e.astype(float))}")
    for o in ["mate", "global"]:
        for j, nmj in [(0, "intent_ll"), (1, "target_ll")]:
            dlt = R["own"][j] - R[o][j]; lines.append(f"own-{o} {nmj}: %+.4f [%+.4f,%+.4f]" % boot(mm, dlt))
        dlt = R["own"][0] + R["own"][1] - R[o][0] - R[o][1]; lines.append(f"own-{o} total_ll: %+.4f [%+.4f,%+.4f]" % boot(mm, dlt))
    for l in lines: print(l); out.append(l)
    return R


def write_txt(net, C, fd):
    p = net.p; names = [x[0] for x in fd]; P = C["vocab"] + ["<none>"]
    with open(f"{ROOT}/data/derived/intent_model.txt", "w") as f:
        f.write("INTENTS " + ",".join(INTENTS) + " | PLACES " + ",".join(P) + " | FEATURES " + ",".join(names) + "\n")
        f.write("# logit_intent = relu(x W1 + b1) W2 + b2 + Ui theta_eff ; logit_target = relu(x W1 + b1) W3 + b3 + Ut theta_eff ; theta_eff = th[u] + ths[2u+isT] (isT=1 for T); W1 is (nfeat x H), vectors are 1 x n; if blocks A,Bm (d x H) exist: h = relu(x W1 + b1)*(1 + theta_eff A) + theta_eff Bm, used by both heads\n")
        for k in ["W1", "b1", "W2", "b2", "W3", "b3", "Ui", "Ut", "th", "ths"] + [x for x in ("A", "Bm") if x in p]:
            a = p[k] if p[k].ndim == 2 else p[k][None]; f.write(f"{k} {a.shape[0]} {a.shape[1]}\n"); f.write(" ".join("%.6g" % v for v in a.ravel()) + "\n")
    with open(f"{ROOT}/data/derived/intent_features.txt", "w") as f:
        f.write("# idx name definition. Vector x (float32) = concat in this order; state at decision step i (0.25 s steps, 16 ticks, from round_freeze_end), observable-only.\n")
        for i, (n, dsc) in enumerate(fd): f.write(f"{i}\t{n}\t{dsc}\n")


def params(net, A, fd):
    import pandas as pd
    C = consts(); meta = A["meta"]; u = A["u"]; rk = A["rk"]; rows = []; side = meta[:, 1].astype(int)
    _, Li, Lt = net.fwd(A["X"], net.teff(u, side)); Pi = smax(Li); S = IX["save"]
    for q in np.unique(u):
        ix = np.where(u == q)[0]; yi = A["yi"][ix]; m = meta[ix]; n = len(ix)
        runs = []; cur = 0
        per = ix[meta[ix, 9] == 0]; prev = None
        for j in per:
            if A["yi"][j] == IX["hold"] and prev is not None and rk[j] == rk[prev] and u[j] == u[prev] and cur > 0: cur += 1
            elif A["yi"][j] == IX["hold"]: 
                if cur: runs.append(cur)
                cur = 1
            else:
                if cur: runs.append(cur)
                cur = 0
            prev = j
        if cur: runs.append(cur)
        lat = []
        for r_ in np.unique(rk[ix]):
            jr = ix[rk[ix] == r_]; mj = meta[jr]; opp = np.where((mj[:, 3] >= 0) & (mj[:, 3] != mj[:, 2]))[0]
            if len(opp):
                t0 = mj[opp[0], 0]; fut = np.where((np.arange(len(jr)) >= opp[0]) & (A["yi"][jr] == IX["rotate"]))[0]; lat.append(min(30.0, mj[fut[0], 0] - t0) if len(fut) else 30.0)
        cond = (m[:, 6] < m[:, 7]) & ((m[:, 8] > 0) | (m[:, 0] > 90)); early = (m[:, 0] < 30)
        rows.append(dict(unit=int(q), match=int(q // 10), slot=int(q % 10), n_rows=n, isT_frac=m[:, 1].mean(), lurk_rate=(yi == IX["lurk"]).mean(), entry_rate=(yi == IX["entry"]).mean(),
            trade_distance=np.minimum(m[:, 5], 3000).mean(), hold_patience_s=2.0 * np.median(runs) if runs else np.nan, rotate_latency_s=np.mean(lat) if lat else np.nan,
            save_threshold=(yi[cond] == S).mean() if cond.sum() >= 5 else np.nan, ab_pref=((yi == IX["advB"]).sum() + 1) / ((yi == IX["advA"]).sum() + (yi == IX["advB"]).sum() + 2),
            utility_rate=(yi == IX["utility"]).mean(), probe_save_outnumbered=Pi[ix][cond, S].mean() if cond.sum() >= 5 else np.nan, probe_entry_early=Pi[ix][early, IX["entry"]].mean() if early.any() else np.nan))
    return pd.DataFrame(rows)


def train():
    import time; C = consts(); A = loadall(); N = len(A["yi"]); rkm = A["rk"]; side = A["meta"][:, 1].astype(int)
    out = []; dist = np.bincount(A["yi"], minlength=K) / N; l = "label dist (n=%d): " % N + " ".join(f"{n}={p:.3f}" for n, p in zip(INTENTS, dist)); print(l); out.append(l)
    for mi in sorted(set(A["m"]))[:1]:
        uu = A["u"][A["m"] == mi]; q = np.bincount(uu).argmax(); ix = np.where(A["u"] == q)[0]
        for r_ in np.unique(A["rk"][ix])[:3]:
            jr = ix[A["rk"][ix] == r_][:15]; hdr = f"timeline match{mi} slot{q%10} round_k{r_} (t_s side intent->target trig)"; print(hdr); out.append(hdr)
            for j in jr:
                s = "%6.1f %s %-8s -> %-14s trig%d" % (A["meta"][j, 0], "T " if A["meta"][j, 1] else "CT", INTENTS[A["yi"][j]], (C["vocab"] + ["?"])[A["yt"][j]], A["meta"][j, 9]); print(s); out.append(s)
    tr_all = np.where(A["par"] == 0)[0]; hom = (A["rk"][tr_all] % 5 == 0); ho = tr_all[hom]; tr = tr_all[~hom]; te = np.where(A["par"] == 1)[0]
    log = open(f"{D}/train.log", "a"); res = {}
    for lam in [5, 30, 150]:
        t0 = time.time(); net, L, ep = fit(A, tr, ho, lam, True, log=log); res[lam] = (L, net); print(f"lam {lam}: holdout {L:.4f} ep {ep} {time.time()-t0:.0f}s", flush=True)
    lam = min(res, key=lambda k: res[k][0]); net = res[lam][1]; out.append(f"chosen lambda={lam}; train rows {len(tr)} holdout {len(ho)} test {len(te)}")
    out.append("== MODEL with side vectors (theta + theta_side)"); R1 = evaluate(net, A, te, out)
    net0, L0, _ = fit(A, tr, ho, lam, False, log=log); out.append("== ABLATION no side vectors (theta only)"); evaluate(net0, A, te, out); net = net0  # ship no-side net: side vectors did not help
    fd = feat_doc(C); assert len(fd) == A["X"].shape[1], (len(fd), A["X"].shape)
    # side-vector ablation at inference: zero side vectors in the full model
    df = params(net, A, fd); df.to_csv(f"{ROOT}/data/derived/decision_params.csv", index=False)
    np.savez(f"{ROOT}/data/derived/intent_model.npz", **net.p, intents=np.array(INTENTS), places=np.array(C["vocab"] + ["<none>"]), features=np.array([x[0] for x in fd]), lam=lam)
    write_txt(net, C, fd)
    pc = [c for c in df.columns if c not in ("unit", "match", "slot", "n_rows", "isT_frac")]; ok = df.n_rows >= 100; th = net.p["th"][df.unit.values]
    out.append("theta-dim vs param correlation (units n>=100): rows=dim, cols=" + ",".join(pc))
    for dd in range(th.shape[1]):
        cs = []
        for c in pc:
            m_ = ok & df[c].notna(); cs.append(np.corrcoef(th[m_, dd], df[c][m_])[0, 1] if m_.sum() > 5 and df[c][m_].std() > 0 else np.nan)
        out.append("d%02d " % dd + " ".join("%+.2f" % v for v in cs))
    cv = {c: float(df[c][ok].std() / (abs(df[c][ok].mean()) + 1e-9)) for c in pc if not c.startswith("probe")}; top = sorted(cv, key=lambda k: -cv[k])[:3]
    out.append("top3 player-varying params (CV): " + ", ".join(f"{k}={cv[k]:.2f}" for k in top)); print(out[-1])
    open(f"{ROOT}/intent_result.txt", "w").write("\n".join(out) + "\n")

if __name__ == "__main__" and sys.argv[1] == "train": train()


class FNet(Net):  # FiLM: h = relu(xW1+b1)*(1+theta A)+theta Bm
    def __init__(s, nin, nu, H, P1, d, seed, side=True):
        super().__init__(nin, nu, H, P1, d, seed, side); r = np.random.RandomState(seed + 7)
        s.p["A"] = r.randn(d, H) * .01; s.p["Bm"] = r.randn(d, H) * .01
        for k in ("A", "Bm"): s.m[k] = np.zeros_like(s.p[k]); s.v[k] = np.zeros_like(s.p[k])

    def fwd(s, X, T, full=False):
        p = s.p; h0 = np.maximum(X @ p["W1"] + p["b1"], 0); h = h0 * (1 + T @ p["A"]) + T @ p["Bm"]
        L = (h, h @ p["W2"] + p["b2"] + T @ p["Ui"].T, h @ p["W3"] + p["b3"] + T @ p["Ut"].T)
        return L + (h0,) if full else L

    def grads(s, X, yi, yt, u, side, lam, N):
        p = s.p; B = len(X); T = s.teff(u, side); h, Li, Lt, h0 = s.fwd(X, T, True)
        gi = smax(Li); gi[np.arange(B), yi] -= 1; gi /= B; gt = smax(Lt); gt[np.arange(B), yt] -= 1; gt /= B
        g = dict(W2=h.T @ gi, b2=gi.sum(0), W3=h.T @ gt, b3=gt.sum(0), Ui=gi.T @ T + 1e-4 * p["Ui"], Ut=gt.T @ T + 1e-4 * p["Ut"])
        gh = gi @ p["W2"].T + gt @ p["W3"].T; g["A"] = T.T @ (gh * h0); g["Bm"] = T.T @ gh
        gh0 = gh * (1 + T @ p["A"]) * (h0 > 0); g["W1"] = X.T @ gh0; g["b1"] = gh0.sum(0)
        gT = gi @ p["Ui"] + gt @ p["Ut"] + (gh * h0) @ p["A"].T + gh @ p["Bm"].T
        g["th"] = np.zeros_like(p["th"]); np.add.at(g["th"], u, gT); g["ths"] = np.zeros_like(p["ths"]); g["th"] += 2 * lam * p["th"] / N
        return g

    def step(s, X, yi, yt, u, side, lam, N, lr=2e-3):
        g = s.grads(X, yi, yt, u, side, lam, N); p = s.p; s.t += 1
        for k in p:
            s.m[k] = .9 * s.m[k] + .1 * g[k]; s.v[k] = .999 * s.v[k] + .001 * g[k] ** 2
            p[k] -= lr * (s.m[k] / (1 - .9 ** s.t)) / (np.sqrt(s.v[k] / (1 - .999 ** s.t)) + 1e-8)
