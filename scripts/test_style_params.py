import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); import style_params as sp
n = 400; rng = np.random.default_rng(0)
def mk(walk):
    return pd.DataFrame(dict(speed=rng.uniform(50, 250, n), walk=float(walk), duck=0.0, jump=0.0, duck_amount=0.0,
        delta_yaw=rng.normal(0, 1, n), delta_pitch=rng.normal(0, .5, n), pitch=rng.normal(0, 5, n),
        shot_edge=rng.random(n) < .05, active_weapon_id=7))
rl = pd.DataFrame({c: [1.0, 2.0] for c in ("ff_speed ff_gap first_move_s arrival_s mate_dist mate_dist_q10 a20 mid20 b20 "
    "n_places20 changes spawn_share first_death first_fire throws alive_s").split()})
a, b = sp.params(mk(1), rl), sp.params(mk(0), rl)
assert abs(a["walk_rate"] - 1) < 0.05, a["walk_rate"]
assert b["walk_rate"] < 0.05 and len(a) >= 40, len(a)
print("ok", len(a), "params")
