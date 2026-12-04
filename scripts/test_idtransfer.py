import numpy as np, idtransfer as I
rng = np.random.default_rng(0)
# sampler: valid chain from a profile fit on two rounds
r = lambda: I.segs_to_rd([("Spawn", 0, 5, 200.), ("Mid", 5, 10, 220.), ("BombsiteA", 15, 20, 50.)], 35.)
prof = I.fit_profile([r(), r()]); g = I.sample_round(prof, rng)
assert g["first3"] == ["Spawn", "Mid", "BombsiteA"] and abs(g["tsite"] - 15) < 1e-9, g
assert abs(g["path20"] - (200 * 5 + 220 * 10 + 50 * 5)) < 1e-6, g["path20"]
# identifier: separable synthetic slots recognised
tr = [(k, s, np.eye(10)[k] * 3 + rng.normal(size=10) * .3) for k in range(10) for s in ("T", "CT") for _ in range(8)]
te = [(k, "T", np.eye(10)[k] * 3 + rng.normal(size=10) * .3) for k in range(10)]
assert I.identify(tr, te) == list(range(10))
print("ok")
