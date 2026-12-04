# Per-feature mean/sd over real decision points (periodic 2 s grid, 5 matches) -> data/derived/feat_stats.txt
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import intent as I
C = I.consts(); X = []
for d in sorted(glob.glob(f"{I.SRC}/*/"))[:5]:
    for R in I.load_rounds(d):
        if R["S"] <= 80: continue
        for i in range(8, R["S"], 4):
            for slot in range(10):
                if R["team"][slot] and R["al"][slot, i]:
                    X.append(I.feats(R, slot, i, 0, I.K, C)[0])
X = np.array(X, dtype=np.float64); mu, sd = X.mean(0), X.std(0)
out = f"{I.ROOT}/data/derived/feat_stats.txt"
with open(out, "w") as f:
    f.write(f"# n={len(X)} nf={X.shape[1]}\n")
    for m, s in zip(mu, sd): f.write(f"{m:.6g} {s:.6g}\n")
print(len(X), X.shape[1], out)
