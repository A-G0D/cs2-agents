import numpy as np, idparam as P
rng = np.random.default_rng(1)
A = dict(p0=.4, mu1=-1.0, sd1=.8, mu2=3.0, sd2=.5, flick_rate=1.5, flick_len=3., walk_m=.3, jump_rate=.2, jump_len=8., duck_rate=.3, duck_len=20., shots_s=1., burst_len=6., awp=.1, walk_k=50.)
B = dict(A, p0=.6, flick_rate=.7, walk_m=.5, jump_rate=.1)
def rounds(Q): return [P.round_stats(**P.sample_ticks(Q, 6000, rng)) for _ in range(60)]
ra, rb = rounds(A), rounds(B)
F = P.fit_aim(ra, ra + rb)
for k in P.PN:
    tol = .1 * abs(A[k]) + (.03 if A[k] < 1 else .1)  # shrinkage toward the mixed pool + merged-run bias
    assert abs(F[k] - A[k]) <= tol, (k, F[k], A[k])
print("ok")
