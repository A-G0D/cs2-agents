# dir hash -> match_id by overlap of death ticks (meta round labels are unreliable; ticks are shared). Tolerance +-2.
import glob, os, duckdb, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); c = duckdb.connect()
K = c.sql(f"select match_id,tick from '{R}/data/meta/kills.parquet'").df()
kt = {m: np.sort(g.tick.values) for m, g in K.groupby("match_id")}
def mapping():
    out = {}
    for d in sorted(glob.glob(f"{R}/data/cs1k/de_dust2/*")):
        t = c.sql(f"select tick from '{d}/events.parquet' where event='player_death'").df().tick.values
        sc = {}
        for m, k in kt.items():
            i = np.searchsorted(k, t); lo = k[np.clip(i - 1, 0, len(k) - 1)]; hi = k[np.clip(i, 0, len(k) - 1)]
            sc[m] = int((np.minimum(abs(t - lo), abs(t - hi)) <= 2).sum())
        m = max(sc, key=sc.get); out[os.path.basename(d)] = (m, sc[m] / len(t), len(t))
    return out
if __name__ == "__main__":
    mp = mapping(); ids = [v[0] for v in mp.values()]
    assert len(ids) == len(set(ids)), "mapping not 1:1"
    print("1:1 ok; mapped", len(ids), "mean overlap share", np.mean([v[1] for v in mp.values()]), "min", min(v[1] for v in mp.values()))
