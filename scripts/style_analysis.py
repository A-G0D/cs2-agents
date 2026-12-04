# Identity test + cross-match linking. Run after style_params.py.
import glob, itertools, os, sys
import duckdb, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(__file__)); import style_params as sp

R = sp.ROOT; con = duckdb.connect()
df = pd.read_parquet(f"{R}/data/derived/style_params.parquet")
feats = [c for c in df.columns if c not in ("match_dir", "match_id", "team1", "team2", "slot", "side", "part", "n_rounds")]
out = [f"features: {len(feats)}"]
al = df[df.side == "ALL"]
oe = {p: al[al.part == p].set_index(["match_dir", "slot"])[feats] for p in ("odd", "even")}
idx = oe["odd"].index.intersection(oe["even"].index)
O, E = oe["odd"].loc[idx], oe["even"].loc[idx]
med = pd.concat([O, E]).median(); O, E = O.fillna(med), E.fillna(med)
mu, sd = pd.concat([O, E]).mean(), pd.concat([O, E]).std().replace(0, 1)
Z1, Z2 = ((O - mu) / sd).values, ((E - mu) / sd).values
n = len(idx)

def acc(A, B):
    d = ((A[:, None] - B[None]) ** 2).sum(-1); rk = (d < np.diag(d)[:, None]).sum(1)
    return (rk == 0).mean(), (rk < 5).mean()
a, b = acc(Z1, Z2), acc(Z2, Z1)
out += [f"units={n}  top1 odd->even {a[0]:.3f} even->odd {b[0]:.3f} mean {(a[0]+b[0])/2:.3f} (chance {1/n:.4f})",
        f"top5 odd->even {a[1]:.3f} even->odd {b[1]:.3f} mean {(a[1]+b[1])/2:.3f} (chance {5/n:.4f})"]
M = (Z1 + Z2) / 2; between = M.var(0, ddof=1); within = ((Z1 - Z2) ** 2).mean(0) / 2
ratio = pd.Series(between / np.maximum(within, 1e-9), index=feats).sort_values(ascending=False)
out.append("top10 individual (between/within var): " + ", ".join(f"{k}={v:.2f}" for k, v in ratio.head(10).items()))

# --- linking
dirs = sorted(glob.glob(f"{R}/data/cs1k/de_dust2/*")); mp = {os.path.basename(d): sp.match_info(d, con) for d in dirs}
df["match_id"] = df.match_dir.map(mp)
meta = con.sql(f"select distinct match_id,team1,team2,score1,score2,rounds_played from '{R}/data/meta/matches.parquet' where map_name='de_dust2'").df().set_index("match_id")
rp = con.sql(f"select match_id,round,player_slot s,start_side from '{R}/data/meta/round_player.parquet' where map_name='de_dust2' and round=1").df()
rnd = con.sql(f"select match_id,round,winner_side from '{R}/data/meta/rounds.parquet' where map_name='de_dust2'").df()
out.append(f"dir->match_id mapped {sum(v is not None for v in mp.values())}/{len(mp)}")
ZALL = al.copy(); ZALL = ZALL[ZALL.part == "all"]; ZALL[feats] = ZALL[feats].fillna(med); ZALL[feats] = (ZALL[feats] - mu) / sd
teams = {}  # team -> [(match_dir, [5 slots])]
for md, g in ZALL.groupby("match_dir"):
    mid = mp[md]
    if mid is None or mid not in meta.index: continue
    m = meta.loc[mid]; st = rp[rp.match_id == mid].set_index("s").start_side
    if len(st) < 10 or m.rounds_played > 24: continue
    gT = [s for s in range(10) if st[s] == "t"]
    rr = rnd[rnd.match_id == mid].set_index("round").winner_side
    w = sum(1 for r, x in rr.items() if (r <= 12 and x == "t") or (13 <= r <= 24 and x == "ct"))
    if w == m.score1 == m.score2: continue
    t1 = gT if w == m.score1 else [s for s in range(10) if s not in gT]
    for name, sl in ((m.team1, t1), (m.team2, [s for s in range(10) if s not in t1])):
        teams.setdefault(name, []).append((md, sorted(sl)))
V = lambda md, sl: ZALL[(ZALL.match_dir == md)].set_index("slot").loc[sl, feats].values
def perm(a, b):
    c = ((V(*a)[:, None] - V(*b)[None]) ** 2).sum(-1); r, cc = linear_sum_assignment(c); return tuple(cc[np.argsort(r)])
trip = ok = pairs = ident = slotsame = tot_s = 0; tm_used = 0; tm_ok = 0; tm3 = 0
for t, ms in teams.items():
    ms = list({m[0]: m for m in ms}.values())
    if len(ms) < 2: continue
    tm_used += 1; P = {}
    for i, j in itertools.combinations(range(len(ms)), 2):
        p = perm(ms[i], ms[j]); P[i, j] = p; pairs += 1; ident += p == (0, 1, 2, 3, 4)
        slotsame += sum(1 for k in range(5) if ms[i][1][k] % 5 == ms[j][1][p[k]] % 5 and (ms[i][1][k] < 5) == (ms[j][1][p[k]] < 5)) if False else 0
    # slot-number stability: do the same slot numbers (set) hold across matches for this team
    for i, j in itertools.combinations(range(len(ms)), 2):
        tot_s += 1; slotsame += ms[i][1] == ms[j][1]
    if len(ms) >= 3:
        tm3 += 1; good = True
        for i, j, k in itertools.combinations(range(len(ms)), 3):
            comp = tuple(P[j, k][P[i, j][x]] for x in range(5)); trip += 1; c = comp == P[i, k]; ok += c; good &= c
        tm_ok += good
out += [f"teams with >=2 matches: {tm_used}; matches-pairs {pairs}; Hungarian perm == identity in sorted-slot order: {ident}/{pairs} ({ident/max(pairs,1):.2f}); chance of random perm identical 1/120",
        f"triples (>=3 matches/team): {trip}; transitively consistent {ok} ({ok/max(trip,1):.2f}; chance ~1/120={1/120:.3f}); teams with >=3 matches {tm3}, all triples consistent {tm_ok}",
        f"slot-set stability (team keeps same slot numbers across a pair of matches): {slotsame}/{tot_s} ({slotsame/max(tot_s,1):.2f}; random ~ {1/252:.3f}-0.5 depending on side)"]
open(f"{R}/style_result.txt", "a").write("\n".join(out) + "\n"); print("\n".join(out))
