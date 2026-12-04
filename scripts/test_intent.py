# Leak test: corrupting everything after step i must not change the observable features at step i.
import copy, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import intent as I

C = I.consts(); rs = I.load_rounds(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/data/cs1k/de_dust2/001cd2419a"); R = rs[1]; rng = np.random.RandomState(0); n = 0
for slot in [q for q in range(10) if R["team"][q] and R["al"][q].sum() > 100][:4]:
    for i in [8, 40, 100, 160]:
        if i >= R["S"] or not R["al"][slot, i]: continue
        lim = I.STEP * i; Q = copy.deepcopy(R)
        for k in ["x", "y", "hp", "money"]: Q[k][:, i + 1:] = rng.rand(10, Q["S"] - i - 1) * 1e4
        Q["al"][:, i + 1:] = rng.rand(10, Q["S"] - i - 1) > .5; Q["hb"][:, i + 1:] = rng.rand(10, Q["S"] - i - 1) > .5
        Q["lpl"][:, i + 1:] = rng.randint(0, 26, (10, Q["S"] - i - 1)); Q["wc"][:, i + 1:] = rng.randint(0, I.NW, (10, Q["S"] - i - 1))
        for e in ["hurt", "kill"]:
            Q[e] = [t for t in Q[e] if t[0] <= lim] + [(lim + 1 + int(rng.randint(0, 999)), int(rng.randint(0, 10)), int(rng.randint(0, 10))) for _ in range(6)]
        Q["plant"] = [t for t in Q["plant"] if t[0] <= lim] + [(lim + 5, 1, 1)]; Q["defuse"] = [(lim + 9, 2)]; Q["nade"] = [t for t in Q["nade"] if t[0] <= lim] + [(lim + 3, slot)]
        a, ma = I.feats(R, slot, i, 0, I.K, C); b, mb = I.feats(Q, slot, i, 0, I.K, C)
        assert np.array_equal(a, b) and np.array_equal(ma, mb), (slot, i, np.where(a != b)[0])
        n += 1
assert n >= 4, n
print("ok", n, "cases; feature count", len(a), "doc", len(I.feat_doc(C)))
assert len(a) == len(I.feat_doc(C))


def test_t6_feature_leak(n=60):  # T6: features at step i bit-identical if rows with tick>t are garbage or deleted
    rg = np.random.RandomState(1); k = 0
    for _ in range(n):
        R = rs[rg.randint(len(rs))]; slot = int(rg.randint(10)); ii = np.where(R["al"][slot])[0]
        if R["team"][slot] == 0 or len(ii) == 0: continue
        i = int(rg.choice(ii)); lim = I.STEP * i; tg = int(rg.randint(4)); pv = int(rg.randint(I.K + 1)); a = I.feats(R, slot, i, tg, pv, C)
        Q = copy.deepcopy(R); m = Q["S"] - i - 1
        for key in ["x", "y", "hp", "money", "lpl", "pl", "wc"]: Q[key][:, i + 1:] = rg.rand(10, m) * 1e4 if key in "xyhpmoney" else rg.randint(0, 26, (10, m)) % (I.NW if key == "wc" else 26)
        Q["al"][:, i + 1:] = rg.rand(10, m) > .5; Q["hb"][:, i + 1:] = rg.rand(10, m) > .5
        for e in ["hurt", "kill"]: Q[e] = [t for t in Q[e] if t[0] <= lim] + [(lim + 1 + int(rg.randint(0, 999)), int(rg.randint(0, 10)), int(rg.randint(0, 10))) for _ in range(6)]
        Q["plant"] = [t for t in Q["plant"] if t[0] <= lim] + [(lim + 5, 1, 1)]; Q["defuse"] = [(lim + 9, 2)]
        Dl = copy.deepcopy(R); Dl["S"] = i + 1
        for key in ["x", "y", "hp", "money", "al", "hb", "lpl", "pl", "wc"]: Dl[key] = Dl[key][:, :i + 1]
        for e in ["hurt", "kill", "plant", "defuse", "nade"]: Dl[e] = [t for t in Dl[e] if t[0] <= lim]
        for V in (Q, Dl):
            b = I.feats(V, slot, i, tg, pv, C); assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), (slot, i, np.where(a[0] != b[0])[0])
        k += 1
    assert k >= 30, k
    print("T6 leak ok", k)
test_t6_feature_leak()


def test_film_gradcheck():  # finite-difference check of FiLM backward, float64 tiny net
    import numpy as np, sys; sys.path.insert(0, "scripts"); import intent as I
    r = np.random.RandomState(1); nin, nu, H, P1, d, B = 6, 3, 5, 4, 3, 7
    n = I.FNet(nin, nu, H, P1, d, 0, False)
    for k in n.p: n.p[k] = n.p[k].astype(np.float64) + (r.randn(*n.p[k].shape) * .3 if k in ("th", "A", "Bm", "b1") else 0)
    X = r.randn(B, nin); X[0] = 0; X[0, 0] = 1e-3  # keep relu kinks away from 0 below
    yi = r.randint(0, I.K, B); yt = r.randint(0, P1, B); u = r.randint(0, nu, B); sd = np.zeros(B, int); lam, N = 3.0, 50
    def loss():
        T = n.teff(u, sd); _, Li, Lt = n.fwd(X, T); a = np.log(I.smax(Li)[np.arange(B), yi]); b = np.log(I.smax(Lt)[np.arange(B), yt])
        return -(a.mean() + b.mean()) + lam * (n.p["th"] ** 2).sum() / N + .5e-4 * ((n.p["Ui"] ** 2).sum() + (n.p["Ut"] ** 2).sum())
    g = n.grads(X, yi, yt, u, sd, lam, N)
    for k in ("A", "Bm", "th", "W1", "b1"):
        num = np.zeros_like(n.p[k]); it = np.nditer(n.p[k], flags=["multi_index"])
        for _ in it:
            i = it.multi_index; o = n.p[k][i]; n.p[k][i] = o + 1e-6; lp = loss(); n.p[k][i] = o - 1e-6; lm = loss(); n.p[k][i] = o; num[i] = (lp - lm) / 2e-6
        rel = np.abs(num - g[k]).max() / (np.abs(num).max() + 1e-12); assert rel < 1e-4, (k, rel)
    print("film gradcheck ok")
test_film_gradcheck()
