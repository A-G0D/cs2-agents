# 20 real decision points from one match -> sim/tests/parity20.txt (raw state + Python feature vector). Rust test: intent::tests::parity20.
import glob, os, sys, random
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import intent as I
C = I.consts(); d = sorted(glob.glob(f"{I.SRC}/*/"))[0]
rounds = [R for R in I.load_rounds(d) if R["S"] > 80]; rng = random.Random(7); out = []
for n in range(20):
    R = rounds[n % len(rounds)]; slot = rng.choice([q for q in range(10) if R["team"][q] and R["al"][q].any()])
    ev = sorted({min(r // I.STEP + 1, R["S"] - 1) for r, _, _ in R["kill"] + R["plant"]} | {rng.randrange(8, R["S"])})
    c = [i for i in ev if R["al"][slot, i]] or [i for i in range(R["S"]) if R["al"][slot, i]]
    i = rng.choice(c[len(c) // 2:] if n % 2 else c); trig = rng.randrange(4); prev = rng.randrange(I.K + 1)
    x, _ = I.feats(R, slot, i, trig, prev, C)
    L = [f"P {slot} {i} {trig} {prev}", "T " + " ".join(map(str, R["team"])), "PS " + " ".join(map(str, C["psite"])),
         "H " + " ".join(f"{r},{a},{v}" for r, a, v in R["hurt"]), "K " + " ".join(f"{r},{a},{v}" for r, a, v in R["kill"]),
         "PL " + " ".join(f"{r},{s}" for r, p, s in R["plant"])]
    for j in range(i + 1):
        L.append("S " + " ".join(f"{R['x'][q,j]} {R['y'][q,j]} {int(R['al'][q,j])} {np.nan_to_num(R['hp'][q,j])} {np.nan_to_num(R['money'][q,j])} {R['wc'][q,j]} {int(R['hb'][q,j])} {R['lpl'][q,j]}" for q in range(10)))
    L.append("X " + " ".join(repr(float(v)) for v in x)); out.append("\n".join(L))
p = f"{I.ROOT}/sim/tests/parity20.txt"; open(p, "w").write("\n".join(out) + "\n"); print(len(out), len(open(p).read()))
