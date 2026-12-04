import os; _R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
import sys, time, numpy as np
sys.argv = ["x", "none"]; sys.path.insert(0, _R + "/scripts")
import intent as I
from intent import smax, boot, consts, feat_doc, params, write_txt, INTENTS, ROOT, D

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
        gi = smax(Li); gi[np.arange(B), yi] -= 1; gi /= B; gt = smax(Lt); gt[np.arange(B), yt] -= 1; gt /= B
        g = dict(W2=h.T @ gi, b2=gi.sum(0), W3=h.T @ gt, b3=gt.sum(0), Ui=gi.T @ T + 1e-4 * p["Ui"], Ut=gt.T @ T + 1e-4 * p["Ut"])
        gh = gi @ p["W2"].T + gt @ p["W3"].T; g["A"] = T.T @ (gh * h0); g["Bm"] = T.T @ gh
        gh0 = gh * (1 + T @ p["A"]) * (h0 > 0); g["W1"] = X.T @ gh0; g["b1"] = gh0.sum(0)
        gT = gi @ p["Ui"] + gt @ p["Ut"] + (gh * h0) @ p["A"].T + gh @ p["Bm"].T
        g["th"] = np.zeros_like(p["th"]); np.add.at(g["th"], u, gT); g["ths"] = np.zeros_like(p["ths"]); g["th"] += 2 * lam * p["th"] / N; s.t += 1
        for k in p:
            s.m[k] = .9 * s.m[k] + .1 * g[k]; s.v[k] = .999 * s.v[k] + .001 * g[k] ** 2
            p[k] -= lr * (s.m[k] / (1 - .9 ** s.t)) / (np.sqrt(s.v[k] / (1 - .999 ** s.t)) + 1e-8)

def masks(A, te):
    M = A["meta"][te]; t = M[:, 0]; m = A["m"][te]; rk = A["rk"][te]; u = A["u"][te]
    key = u * 1000 + rk; o = np.lexsort((t, key)); first = np.zeros(len(te), bool); k0 = key[o]; first[o[np.r_[True, k0[1:] != k0[:-1]]]] = True
    rid = m * 1000 + rk; mx = {q: t[rid == q].max() for q in np.unique(rid)}; end = np.array([mx[q] for q in rid])
    d = dict(freeze_end=first, first_contact=M[:, 9] == 1, teammate_death=M[:, 9] == 2, bomb_plant=M[:, 9] == 3, last30s=t > end - 30, all=np.ones(len(te), bool))
    d["key_union"] = d["freeze_end"] | d["first_contact"] | d["teammate_death"] | d["bomb_plant"] | d["last30s"]; return d

def keyeval(net, A, te, name, out):
    sd = A["meta"][te, 1].astype(int); u = A["u"][te]; mt = A["mates"][te]; X, yi, yt = A["X"][te], A["yi"][te], A["yt"][te]; mm = A["m"][te]
    R = {n: net.logp(X, yi, yt, T) for n, T in [("own", net.teff(u, sd)), ("mate", net.teff(u, sd, "mate", mt)), ("global", net.teff(u, sd, "zero"))]}
    out.append(f"-- key moments [{name}]: own-vs-mate / own-vs-global (intent | target | total), match-bootstrap 95% CI")
    for k, mk in masks(A, te).items():
        f = lambda x: "%+.4f[%+.4f,%+.4f]" % boot(mm[mk], x[mk]); s = f"{k:14s} n={mk.sum():6d} "
        for o in ("mate", "global"):
            di, dt = R["own"][0] - R[o][0], R["own"][1] - R[o][1]; s += f"| {o}: {f(di)} {f(dt)} {f(di+dt)} "
        out.append(s); print(s, flush=True)

def roundtest(net, A, te, name, out):
    u = A["u"][te]; mt = A["mates"][te]; X, yi, yt = A["X"][te], A["yi"][te], A["yt"][te]; mm = A["m"][te]; rk = A["rk"][te]; zero = np.zeros(len(te))
    S = np.full((len(te), 5), -np.inf); S[:, 0] = 0
    for j in range(5):
        slot = (u % 10) if j == 0 else mt[:, j - 1]; ok = slot >= 0; q = np.where(ok, (u // 10) * 10 + slot, u)
        a, b, _, _ = net.logp(X, yi, yt, net.p["th"][q]); S[:, j] = np.where(ok, a + b, -np.inf)
    for k, mk in masks(A, te).items():
        if k not in ("key_union", "all"): continue
        for grp, gname in [(rk, "per-round"), (np.zeros(len(te), int), "per-unit(all rounds)")]:
            key = u * 1000 + grp; ids = np.unique(key[mk]); hit = []; mmu = []; ch = []
            for q in ids:
                ix = np.where(mk & (key == q))[0]; sc = S[ix].sum(0); n = np.isfinite(sc).sum()
                hit.append(float(sc[0] >= np.nanmax(np.where(np.arange(5) == 0, -np.inf, sc)) and n > 1 and sc[0] > np.nanmax(np.where(np.arange(5) == 0, -np.inf, sc)))); ch.append(1 / n); mmu.append(mm[ix[0]])
            s = f"[{name}] {k} {gname}: top1 own-rank-first = %.4f[%.4f,%.4f] chance %.3f (n=%d)" % (*boot(np.array(mmu), np.array(hit)), np.mean(ch), len(ids)); out.append(s); print(s, flush=True)

def main():
    C = consts(); A = I.loadall(); out = []; log = open(f"{D}/train2.log", "a")
    tr_all = np.where(A["par"] == 0)[0]; hom = (A["rk"][tr_all] % 5 == 0); ho = tr_all[hom]; tr = tr_all[~hom]; te = np.where(A["par"] == 1)[0]
    res = {}
    for nm, cls, lams in [("additive", I.Net, [20, 150, 1000]), ("film", FNet, [20, 50, 150, 400, 1000, 2000])]:
        I.Net = cls
        for lam in lams:
            t0 = time.time(); net, L, ep = I.fit(A, tr, ho, lam, False, log=log); res[(nm, lam)] = (L, net)
            print(f"{nm} lam {lam}: holdout {L:.4f} ep {ep} {time.time()-t0:.0f}s", flush=True); out.append(f"{nm} lam={lam} holdout={L:.4f}")
    best = {nm: min([k for k in res if k[0] == nm], key=lambda k: res[k][0]) for nm in ("additive", "film")}
    for nm, k in best.items():
        out.append(f"== {nm} best lam={k[1]} holdout {res[k][0]:.4f}"); I.evaluate(res[k][1], A, te, out); keyeval(res[k][1], A, te, nm, out); roundtest(res[k][1], A, te, nm, out)
    kb = min(best.values(), key=lambda k: res[k][0]); net = res[kb][1]; out.append(f"EXPORT {kb}")
    fd = feat_doc(C); df = params(net, A, fd); df.to_csv(f"{ROOT}/data/derived/decision_params.csv", index=False)
    np.savez(f"{ROOT}/data/derived/intent_model.npz", **net.p, intents=np.array(INTENTS), places=np.array(C["vocab"] + ["<none>"]), features=np.array([x[0] for x in fd]), lam=kb[1])
    write_txt(net, C, fd)
    open(f"{ROOT}/intent_result.txt", "a").write("\n== STAGE 2 (key moments, FiLM, round-level theta test)\n" + "\n".join(out) + "\n"); print("DONE", flush=True)
main()
