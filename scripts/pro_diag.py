# Pro duel diagnostics: kill share by side (all / first 30s), first-kill victim place, first-kill time quantiles.
import pathlib, json, duckdb, numpy as np, pandas as pd, collections
D = pathlib.Path(__file__).resolve().parent.parent / "data/cs1k/de_dust2"; c = duckdb.connect(); TICK = 64.0
K = []; places = collections.Counter(); fkt = []
for d in sorted(p for p in D.iterdir() if (p / "events.parquet").exists()):
    ev = c.sql(f"select tick, round_idx r, event, player_id v, attacker_id a from '{d}/events.parquet' where event in ('round_freeze_end','player_death')").df()
    fe = ev[ev.event == "round_freeze_end"].groupby("r").tick.min()
    st = c.sql(f"select round_idx r, player_id p, any_value(team_num) tn from '{d}/states.parquet' where team_num in (2,3) group by 1,2").df()
    team = {(r, p): t for r, p, t in zip(st.r, st.p, st.tn)}
    dt = ev[(ev.event == "player_death") & ev.a.notna() & (ev.a != ev.v)].sort_values("tick")
    first = dt.groupby("r").head(1)
    pl = c.sql(f"select s.round_idx r, s.player_id p, s.tick, s.last_place_name pn from '{d}/states.parquet' s join (select round_idx, player_id, tick from '{d}/events.parquet' where event='player_death') e on s.round_idx=e.round_idx and s.player_id=e.player_id and s.tick between e.tick-8 and e.tick").df()
    pn = {(r, p): n for r, p, n in zip(pl.r, pl.p, pl.pn)}
    for r, v, a, t in zip(dt.r, dt.v, dt.a, dt.tick):
        if r not in fe.index: continue
        K.append((team.get((r, a)) == 2, (t - fe[r]) / TICK))
    for r, v, a, t in zip(first.r, first.v, first.a, first.tick):
        if r in fe.index: places[(("T" if team.get((r, a)) == 2 else "CT"), pn.get((r, v)))] += 1; fkt.append((t - fe[r]) / TICK)
k = pd.DataFrame(K, columns=["tk", "t"])
print("T kill share all", k.tk.mean().round(3), " first30s", k[k.t < 30].tk.mean().round(3), " n30", (k.t < 30).sum())
print("first-kill time q10/25/50/75/90", np.quantile(fkt, [.1, .25, .5, .75, .9]).round(1))
print("first-kill (killer side, victim place):"); [print(" ", kk, n) for kk, n in places.most_common(18)]
