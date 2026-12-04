# Test battery for the intent engine. usage: intent_tests.py STAGE  (train|t1|t2|t3|t5|t7|t8|t9)
import sys, os, pickle, time, numpy as np
st = sys.argv[1]; sys.argv = ["x", "none"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intent as I
from intent import boot, consts, D, ROOT
TD = f"{D}/t"; OUT = f"{ROOT}/intent_tests.txt"
def emit(s): print(s, flush=True); open(OUT, "a").write(s + "\n")
# ---- T4 label stability / T6 feature leak (light: no trained data needed)
import glob, copy, time
def _pause():
    if float(os.popen("uptime").read().split("load averages:")[1].split()[0].strip(",")) > 12 or "warning level" in os.popen("pmset -g therm").read().replace("No thermal warning level has been recorded", "").replace("No performance warning level has been recorded", ""):
        time.sleep(30)
def _cands(R, slot, last):
    team = R["team"][slot]; cand = set(range(0, last + 1, I.GRID))
    for r, a, v in R["hurt"]:
        if slot in (a, v) and R["team"][a] != R["team"][v]: cand.add(r // I.STEP); break
    cand |= {r // I.STEP for r, a, v in R["kill"] if R["team"][v] == team and v != slot}; cand |= {r // I.STEP for r, p, s in R["plant"]}
    return sorted(cand)
def t4_label_stability(nm=12, wins=(20, 26, 32)):
    C = I.consts(); dirs = sorted(glob.glob(f"{I.SRC}/*/"))[::max(1, len(glob.glob(f"{I.SRC}/*/")) // nm)][:nm]; W0 = I.W; labs = {w: [] for w in wins}
    try:
        for d in dirs:
            for R in I.load_rounds(d):
                for slot in range(10):
                    if R["team"][slot] == 0 or not R["al"][slot].any(): continue
                    last = int(np.where(R["al"][slot])[0][-1])
                    for i in _cands(R, slot, last):
                        if i > last or i >= R["S"] or not R["al"][slot, i]: continue
                        for w in wins:
                            I.W = w; lb = I.label(R, slot, i, C); labs[w].append(-1 if lb is None else lb[0])
            _pause()
    finally: I.W = W0
    L = {w: np.array(v) for w, v in labs.items()}; a, b, c = wins; out = []
    for x, y in ((a, c), (a, b), (b, c)):
        ok = (L[x] >= 0) & (L[y] >= 0); out.append((x, y, (L[x][ok] == L[y][ok]).mean(), ok.sum()))
    ok = (L[a] >= 0) & (L[c] >= 0); per = {I.INTENTS[k]: ((L[c][ok][L[a][ok] == k] == k).mean(), int((L[a][ok] == k).sum())) for k in range(I.K) if (L[a][ok] == k).sum() > 0}
    low = [k for k, (v, n) in per.items() if v < 0.5]
    emit(f"T4 label stability [{'PASS' if out[0][2] >= 0.7 else 'FAIL'}]: {len(dirs)} matches, n={out[0][3]} points; agreement 5s-vs-8s {out[0][2]:.3f}, 5s-vs-6.5s {out[1][2]:.3f}, 6.5s-vs-8s {out[2][2]:.3f} (>=0.7 passes); per-intent (5s label kept at 8s) " + " ".join(f"{k}={v:.2f}(n={n})" for k, (v, n) in per.items()) + " ; intents <0.5: " + (",".join(low) or "none"))
def leak_variants(R, i, lim, rng):
    Q = copy.deepcopy(R); n = Q["S"] - i - 1
    for k in ["x", "y", "hp", "money"]: Q[k][:, i + 1:] = rng.rand(10, n) * 1e4
    Q["al"][:, i + 1:] = rng.rand(10, n) > .5; Q["hb"][:, i + 1:] = rng.rand(10, n) > .5
    Q["lpl"][:, i + 1:] = rng.randint(0, 26, (10, n)); Q["pl"][:, i + 1:] = rng.randint(0, 26, (10, n)); Q["wc"][:, i + 1:] = rng.randint(0, I.NW, (10, n))
    g = lambda: (lim + 1 + int(rng.randint(0, 999)), int(rng.randint(0, 10)), int(rng.randint(0, 10)))
    for e in ["hurt", "kill"]: Q[e] = [t for t in Q[e] if t[0] <= lim] + [g() for _ in range(6)]
    Q["plant"] = [t for t in Q["plant"] if t[0] <= lim] + [(lim + 5, 1, 1)]; Q["defuse"] = [(lim + 9, 2)]; Q["nade"] = [t for t in Q["nade"] if t[0] <= lim] + [(lim + 3, 0)]
    D_ = copy.deepcopy(R); D_["S"] = i + 1
    for k in ["x", "y", "hp", "money", "al", "hb", "lpl", "pl", "wc"]: D_[k] = D_[k][:, :i + 1]
    for e in ["hurt", "kill", "plant", "defuse", "nade"]: D_[e] = [t for t in D_[e] if t[0] <= lim]
    return Q, D_
def t6_feature_leak(nm=5, per=40, seed=0):
    C = I.consts(); rng = np.random.RandomState(seed); dirs = sorted(glob.glob(f"{I.SRC}/*/"))[::max(1, len(glob.glob(f"{I.SRC}/*/")) // nm)][:nm]; n = 0; bad = set(); names = I.feat_doc(C)
    for d in dirs:
        rs = I.load_rounds(d)
        for _ in range(per):
            R = rs[rng.randint(len(rs))]; slot = int(rng.randint(10))
            ii = np.where(R["al"][slot])[0]
            if R["team"][slot] == 0 or len(ii) == 0: continue
            i = int(rng.choice(ii)); trig = int(rng.randint(4)); pv = int(rng.randint(I.K + 1)); lim = I.STEP * i
            a, ma = I.feats(R, slot, i, trig, pv, C)
            for Q in leak_variants(R, i, lim, rng):
                b, mb = I.feats(Q, slot, i, trig, pv, C)
                if not (np.array_equal(a, b) and np.array_equal(ma, mb)):
                    bad |= {str(names[j][0]) if j < len(names) else f"f{j}" for j in np.where(a != b)[0]} | {f"meta{j}" for j in np.where(ma != mb)[0]}
            n += 1
        _pause()
    emit(f"T6 feature leak [{'PASS' if not bad and n >= 150 else 'FAIL'}]: {n} decision points over {len(dirs)} matches; future rows (tick>t) replaced by random garbage and deleted; features+meta bit-identical" + (f" ; leaking: {sorted(bad)}" if bad else " ; leaking features: none"))
if st in ("t4", "t6"):
    (t4_label_stability if st == "t4" else t6_feature_leak)(); sys.exit(0)
# ---- FiLM net (copy of intent2.FNet; intent2 runs main() on import)
class FNet(I.Net):
    def __init__(s, nin, nu, H, P1, d, seed, side=True):
        super().__init__(nin, nu, H, P1, d, seed, side); r = np.random.RandomState(seed + 7)
        s.p["A"] = r.randn(d, H) * .01; s.p["Bm"] = r.randn(d, H) * .01
        for k in ("A", "Bm"): s.m[k] = np.zeros_like(s.p[k]); s.v[k] = np.zeros_like(s.p[k])
    def fwd(s, X, T, full=False):
        p = s.p; h0 = np.maximum(X @ p["W1"] + p["b1"], 0); h = h0 * (1 + T @ p["A"]) + T @ p["Bm"]
        L = (h, h @ p["W2"] + p["b2"] + T @ p["Ui"].T, h @ p["W3"] + p["b3"] + T @ p["Ut"].T)
        return L + (h0,) if full else L
    def step(s, X, yi, yt, u, side, lam, N, lr=2e-3):
        p = s.p; B = len(X); T = s.teff(u, side); h, Li, Lt, h0 = s.fwd(X, T, True)
        gi = I.smax(Li); gi[np.arange(B), yi] -= 1; gi /= B; gt = I.smax(Lt); gt[np.arange(B), yt] -= 1; gt /= B
        g = dict(W2=h.T @ gi, b2=gi.sum(0), W3=h.T @ gt, b3=gt.sum(0), Ui=gi.T @ T + 1e-4 * p["Ui"], Ut=gt.T @ T + 1e-4 * p["Ut"])
        gh = gi @ p["W2"].T + gt @ p["W3"].T; g["A"] = T.T @ (gh * h0); g["Bm"] = T.T @ gh
        gh0 = gh * (1 + T @ p["A"]) * (h0 > 0); g["W1"] = X.T @ gh0; g["b1"] = gh0.sum(0)
        gT = gi @ p["Ui"] + gt @ p["Ut"] + (gh * h0) @ p["A"].T + gh @ p["Bm"].T
        g["th"] = np.zeros_like(p["th"]); np.add.at(g["th"], u, gT); g["ths"] = np.zeros_like(p["ths"]); g["th"] += 2 * lam * p["th"] / N; s.t += 1
        for k in p:
            s.m[k] = .9 * s.m[k] + .1 * g[k]; s.v[k] = .999 * s.v[k] + .001 * g[k] ** 2
            p[k] -= lr * (s.m[k] / (1 - .9 ** s.t)) / (np.sqrt(s.v[k] / (1 - .999 ** s.t)) + 1e-8)
I.Net = FNet
A = I.loadall(); tr_all = np.where(A["par"] == 0)[0]; hom = (A["rk"][tr_all] % 5 == 0); ho = tr_all[hom]; tr = tr_all[~hom]; te = np.where(A["par"] == 1)[0]
SIDE = A["meta"][:, 1].astype(int)
def trained(seed, lam=2000, rows=None, hold=None, tag=None):
    f = f"{TD}/net_{tag or f's{seed}_l{lam}'}.pkl"
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    net, L, ep = I.fit(A, tr if rows is None else rows, ho if hold is None else hold, lam, False, seed=seed); pickle.dump(net, open(f, "wb")); print("fit", tag, seed, L, ep, flush=True); return net
def masks(idx):
    M = A["meta"][idx]; t = M[:, 0]; m = A["m"][idx]; rk = A["rk"][idx]; u = A["u"][idx]
    key = u * 1000 + rk; o = np.lexsort((t, key)); first = np.zeros(len(idx), bool); k0 = key[o]; first[o[np.r_[True, k0[1:] != k0[:-1]]]] = True
    rid = m * 1000 + rk; mx = {q: t[rid == q].max() for q in np.unique(rid)}; end = np.array([mx[q] for q in rid])
    d = dict(freeze_end=first, first_contact=M[:, 9] == 1, teammate_death=M[:, 9] == 2, bomb_plant=M[:, 9] == 3, last30s=t > end - 30, all=np.ones(len(idx), bool))
    d["key_union"] = d["freeze_end"] | d["first_contact"] | d["teammate_death"] | d["bomb_plant"] | d["last30s"]; d["exact_t0"] = (t == 0); return d
def ll(net, idx, mode, th=None):
    u = A["u"][idx]; sd = SIDE[idx]; X, yi, yt = A["X"][idx], A["yi"][idx], A["yt"][idx]
    if th is not None:
        old = net.p["th"]; net.p["th"] = th
    T = net.teff(u, sd, "mate", A["mates"][idx]) if mode == "mate" else net.teff(u, sd, mode)
    a, b, _, _ = net.logp(X, yi, yt, T)
    if th is not None: net.p["th"] = old
    return a + b
def om(net, th=None): return ll(net, te, "own", th) - ll(net, te, "mate", th)
def fmt(mm, x): return "%+.4f[%+.4f,%+.4f]" % boot(mm, x)
def scores(net):  # S[:,0]=own, S[:,1:]=mates' theta; -inf when absent
    u = A["u"][te]; mt = A["mates"][te]; X, yi, yt = A["X"][te], A["yi"][te], A["yt"][te]; S = np.full((len(te), 5), -np.inf)
    for j in range(5):
        slot = (u % 10) if j == 0 else mt[:, j - 1]; ok = slot >= 0; q = np.where(ok, (u // 10) * 10 + slot, u)
        a, b, _, _ = net.logp(X, yi, yt, net.p["th"][q]); S[:, j] = np.where(ok, a + b, -np.inf)
    return S
def roundhits(S, mk, rng, mode):  # per (unit,round) group: hit of own vs 4 mates
    rk = A["rk"][te]; u = A["u"][te]; mm = A["m"][te]; key = u * 1000 + rk; hit = []; mmu = []; ties = 0; n1 = 0; tot = 0
    for q in np.unique(key[mk]):
        ix = np.where(mk & (key == q))[0]; sc = S[ix].sum(0); n = np.isfinite(sc).sum(); tot += 1
        if n < 2: n1 += 1; continue
        oth = sc[1:][np.isfinite(sc[1:])]; mx = oth.max()
        if mode == "strict": h = float(sc[0] > mx)
        else:
            nt = int((oth == sc[0]).sum()); ties += nt > 0
            h = float(sc[0] > oth.max()) if nt == 0 else float(rng.rand() < 1 / (nt + 1)) if sc[0] >= mx else 0.0
        hit.append(h); mmu.append(mm[ix[0]])
    return np.array(mmu), np.array(hit), ties, n1, tot
def top1(S, mk, rng, mode="rand"):
    mmu, h, ties, n1, tot = roundhits(S, mk, rng, mode); return "%.4f[%.4f,%.4f]" % boot(mmu, h), ties, n1, tot, len(h)

if st == "train":
    for s in (0, 1, 2): trained(s)
elif st == "t1":
    net = trained(0); S = scores(net); rng = np.random.RandomState(1)
    for k in ("all", "key_union"):
        mk = masks(te)[k]; a = top1(S, mk, rng, "strict"); b = top1(S, mk, rng, "rand"); extra = []
        r2 = [float(top1(S, mk, np.random.RandomState(z))[0].split("[")[0]) for z in range(10)]
        # chance with n candidates = mean 1/n
        emit(f"T1 ties [{k}] {'PASS' if float(b[0].split('[')[0]) > 0.2 and float(b[0].split('[')[1].split(',')[0]) > 0.2 else 'FAIL'}: strict top1={a[0]}, random-tiebreak top1={b[0]} (chance .2) | groups={a[3]} usable={b[4]} no-mate-groups={b[2]} exact-tie groups={b[1]} | tiebreak-seed spread {min(r2):.4f}-{max(r2):.4f}")
elif st == "t2":
    net = trained(0); mk = masks(te); d = om(net); mm = A["m"][te]; M = A["meta"][te]
    fe = mk["freeze_end"]; emit(f"T2a first-row mask: n={fe.sum()} rows with t==0: {(M[fe, 0] == 0).mean():.4f}; t of first rows max={M[fe, 0].max():.2f}s (step 0 == round_freeze_end tick in load_rounds)")
    ex = mk["exact_t0"]; r1 = boot(mm[fe], d[fe]); r2 = boot(mm[ex], d[ex])
    emit(f"T2 exact freeze end [{'PASS' if r2[1] > 0 else 'FAIL'}]: own-mate total ll at exact t==0 rows n={ex.sum()}: %+.4f[%+.4f,%+.4f] | first-row mask n={fe.sum()}: %+.4f[%+.4f,%+.4f]" % (*r2, *r1))
elif st == "t3":
    net = trained(0); mk = masks(te); fe = mk["freeze_end"]; mm = A["m"][te]; real = om(net); r = boot(mm[fe], real[fe])
    u = A["u"]; mt = A["mates"]; grp = {}
    for uu, m_ in zip(u, mt):  # group = unit + its mates, keyed by smallest slot
        s0 = (uu // 10) * 10; g = tuple(sorted([uu % 10] + [x for x in m_ if x >= 0])); grp[uu] = (s0, g)
    gs = {}
    for uu, (s0, g) in grp.items(): gs.setdefault((s0, g), []).append(uu)
    th0 = net.p["th"].copy(); res = []
    for sd in range(5):
        rng = np.random.RandomState(sd); th = th0.copy()
        for k, us in gs.items(): us = np.array(us); th[us] = th0[rng.permutation(us)]
        d = om(net, th); res.append(boot(mm[fe], d[fe]))
    mn = np.mean([x[0] for x in res]); lo = np.mean([x[1] for x in res]); hi = np.mean([x[2] for x in res])
    ok = (abs(mn) < 0.25 * abs(r[0]) and lo < 0.0 < hi + 1e-9) or hi < 0.5 * r[1]
    emit("T3 shuffle control [%s]: freeze_end own-mate real %+.4f[%+.4f,%+.4f] | theta permuted within team (5 perms, mean): %+.4f (mean CI [%+.4f,%+.4f]; per-perm %s) groups=%d" % ("PASS" if ok else "FAIL", *r, mn, lo, hi, ", ".join("%+.4f" % x[0] for x in res), len(gs)))
elif st == "t5":
    rs = []
    for s in (0, 1, 2):
        net = trained(s); mk = masks(te); fe = mk["freeze_end"]; mm = A["m"][te]; d = om(net); b = boot(mm[fe], d[fe]); S = scores(net)
        t = top1(S, mk["all"], np.random.RandomState(1)); rs.append((b, t, float(t[0].split("[")[0]))); emit(f"  t5 seed {s}: freeze_end own-mate %+.4f[%+.4f,%+.4f] | round top1 {t[0]}" % b)
    e = [x[0][0] for x in rs]; t_ = [x[2] for x in rs]
    emit(f"T5 seed stability [{'PASS' if min(x[0][1] for x in rs) > 0 and min(t_) > 0.2 else 'FAIL'}]: own-mate freeze_end seeds {['%+.4f' % x for x in e]} range {max(e) - min(e):.4f} sd {np.std(e):.4f}; round top1 {['%.4f' % x for x in t_]} range {max(t_) - min(t_):.4f} sd {np.std(t_):.4f}")
elif st == "t7":
    um = np.unique(A["m"]); r = np.random.RandomState(0); held = np.sort(r.choice(um, 16, replace=False)); isH = np.isin(A["m"], held)
    trn = np.where(~isH & (A["par"] == 0) & (A["rk"] % 5 != 0))[0]; hol = np.where(~isH & (A["par"] == 0) & (A["rk"] % 5 == 0))[0]
    net = trained(0, lam=1e8, rows=trn, hold=hol, tag="shared48")
    ins = np.where(~isH & (A["par"] == 1))[0]; out = np.where(isH & (A["par"] == 1))[0]
    def ev(idx):
        u = A["u"][idx]; T = net.teff(u, SIDE[idx], "zero"); a, b, c, e = net.logp(A["X"][idx], A["yi"][idx], A["yt"][idx], T); return a, b, c.astype(float), A["m"][idx]
    maj = np.bincount(A["yi"][trn]).argmax(); lines = []; R = {}
    for nm, idx in (("in-match(48 matches, par1)", ins), ("held-out(16 matches, par1)", out)):
        a, b, c, mm = ev(idx); R[nm] = (a, b, c, mm); mj = (A["yi"][idx] == maj).astype(float)
        lines.append(f"{nm}: n={len(idx)} intent top1 {fmt(mm, c)[1:] if False else '%.4f[%.4f,%.4f]' % boot(mm, c)} (majority-class {mj.mean():.4f}) intent ll %+.4f[%+.4f,%+.4f] target ll %+.4f[%+.4f,%+.4f]" % (*boot(mm, a), *boot(mm, b)))
    (a1, b1, c1, m1), (a2, b2, c2, m2) = R.values(); rb = np.random.RandomState(3)
    def gap(x1, x2):
        g = []
        for _ in range(1000):
            s1 = rb.choice(np.unique(m1), len(np.unique(m1))); s2 = rb.choice(np.unique(m2), len(np.unique(m2)))
            g.append(np.mean([x1[m1 == q].mean() for q in s1]) - np.mean([x2[m2 == q].mean() for q in s2]))
        return np.mean(x1) - np.mean(x2), np.percentile(g, 2.5), np.percentile(g, 97.5)
    gi = gap(a1, a2); gc = gap(c1, c2)
    emit(f"T7 generalization shared-only [{'PASS' if gi[1] < 0.05 and gc[1] < 0.03 and c2.mean() > (A['yi'][out] == maj).mean() else 'FAIL'}] (theta lam=1e8, eval theta=0; train 48 matches par0, held matches {list(held)}):")
    for l in lines: emit("   " + l)
    emit("   gap in-match minus held-out: intent ll %+.4f[%+.4f,%+.4f] ; top1 %+.4f[%+.4f,%+.4f] (positive = held-out worse; criterion: ll gap CI low<0.05 & top1 gap<0.03 & beats majority)" % (*gi, *gc))
elif st == "t8":
    net = trained(0); idx = te; u = A["u"][idx]; T = net.teff(u, SIDE[idx]); _, Li, _ = net.fwd(A["X"][idx], T); P = I.smax(Li); y = A["yi"][idx]; mm = A["m"][idx]; um = np.unique(mm)
    def stats(P, y, mmv, conf):
        if conf: p = P.max(1); o = (P.argmax(1) == y).astype(float)
        else: p = P.ravel(); o = (np.arange(P.shape[1])[None, :] == y[:, None]).ravel().astype(float); mmv = np.repeat(mmv, P.shape[1])
        b = np.minimum((p * 10).astype(int), 9); res = np.zeros((len(um), 10, 3)); ix = np.searchsorted(um, mmv)
        np.add.at(res, (ix, b, 0), 1); np.add.at(res, (ix, b, 1), p); np.add.at(res, (ix, b, 2), o); return res
    def ece(R): s = R.sum(0); return (np.abs(s[:, 2] - s[:, 1]).sum()) / s[:, 0].sum(), s
    rb = np.random.RandomState(0)
    for conf, nm in ((False, "all-class prob"), (True, "top-label confidence")):
        R = stats(P, y, mm, conf); e, s = ece(R); bs = [ece(R[rb.randint(0, len(um), len(um))])[0] for _ in range(500)]
        tab = " ".join(f"[{i}:n={int(s[i,0])},pred={s[i,1]/max(s[i,0],1):.3f},obs={s[i,2]/max(s[i,0],1):.3f}]" for i in range(10) if s[i, 0] > 0)
        emit(f"T8 calibration {nm} [{'PASS' if e < 0.05 else 'FAIL'}]: ECE={e:.4f}[{np.percentile(bs,2.5):.4f},{np.percentile(bs,97.5):.4f}] (<0.05 passes) bins {tab}")
elif st == "t9":
    um = int(A["u"].max()) + 1; P1 = len(consts()["vocab"]) + 1; ex = np.where(A["meta"][:, 0] == 0)[0]; trn = ex[A["par"][ex] == 0]; tst = ex[A["par"][ex] == 1]
    for al in (5, 20):
        glob = np.zeros((2, P1)); np.add.at(glob, (SIDE[trn], A["yt"][trn]), 1); glob = (glob + 1) / (glob + 1).sum(1, keepdims=True)
        cu = np.zeros((um, 2, P1)); np.add.at(cu, (A["u"][trn], SIDE[trn], A["yt"][trn]), 1)
        pr = (cu + al * glob[None]) / (cu.sum(2, keepdims=True) + al)  # shrunken per (unit,side) distribution
        u = A["u"][tst]; sd = SIDE[tst]; y = A["yt"][tst]; mt = A["mates"][tst]; mm = A["m"][tst]
        own = np.log(pr[u, sd, y]); gl = np.log(glob[sd, y]); mp = np.zeros(len(u)); n = np.zeros(len(u))
        for j in range(4):
            ok = mt[:, j] >= 0; q = np.where(ok, (u // 10) * 10 + mt[:, j], 0); mp += np.where(ok, pr[q, sd, y], 0); n += ok
        mate = np.log(mp / np.maximum(n, 1) + 1e-12); a = boot(mm, own - mate); b = boot(mm, own - gl)
        emit(f"T9 setup vector alpha={al} [{'PASS' if a[1] > 0 else 'FAIL'}]: freeze-end setup place (target place 6 s after freeze end, t==0 rows; train par0 n={len(trn)}, test par1 n={len(tst)}): own-mate logloss gain %+.4f[%+.4f,%+.4f] ; own-global %+.4f[%+.4f,%+.4f] (positive = own better; nats/row)" % (*a, *b))
