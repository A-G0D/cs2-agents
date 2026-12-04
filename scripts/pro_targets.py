# Pro round-level target table from raw per-match events/states parquet. usage: uv run -q --with duckdb --with pandas --with numpy python scripts/pro_targets.py
# writes data/derived/pro_targets.json. One match at a time, only needed columns.
import pathlib, json, duckdb, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent.parent
D = ROOT / "data/cs1k/de_dust2"
RIFLES = [7, 9, 16, 60, 13, 10, 8, 39]
TICK = 64.0
c = duckdb.connect()
c.sql("set memory_limit='1500MB'; set threads=2")
G = json.load(open(ROOT / "data/derived/dust2_grid.json"))
SA, SB = np.array(G["site_a"]).mean(0), np.array(G["site_b"]).mean(0)
def zone(x, y): da, db = np.hypot(x - SA[0], y - SA[1]), np.hypot(x - SB[0], y - SB[1]); return np.where(da < db, 0, 1), np.minimum(da, db)
def snap(d, r, tick, team):  # alive players of team nearest tick, positions
    return c.sql(f"select player_id, arg_max(pos_x, tick) x, arg_max(pos_y, tick) y from '{d}/states.parquet' where round_idx={r} and tick between {tick-8} and {tick} and team_num={team} and player_alive group by 1").df()
rows = []
for d in sorted(p for p in D.iterdir() if (p / "events.parquet").exists()):
    ev = c.sql(f"select tick, round_idx r, event, player_id v, attacker_id a, winner, reason, site from '{d}/events.parquet' where event in ('round_freeze_end','round_end','bomb_planted','player_death')").df()
    fe = ev[ev.event == "round_freeze_end"].groupby("r").tick.min()
    st = c.sql(f"""select s.round_idx r, s.player_id p, any_value(team_num) tn, max(armor_value>0) arm, max(list_has_any(inventory_ids, {RIFLES})) rif
        from '{d}/states.parquet' s join (select round_idx, min(tick) f from '{d}/events.parquet' where event='round_freeze_end' group by 1) e
        on s.round_idx=e.round_idx and s.tick between e.f and e.f+3 where team_num in (2,3) group by 1,2""").df()
    for r, f in fe.items():
        e = ev[ev.r == r]; end = e[e.event == "round_end"]
        if end.empty: continue
        end = end.iloc[0]
        s = st[st.r == r]; team = dict(zip(s.p, s.tn))
        full = {t: int(((s.tn == t) & s.arm & s.rif).sum()) >= 4 for t in (2, 3)}
        pl = e[e.event == "bomb_planted"]
        dt = e[(e.event == "player_death") & e.a.notna() & (e.a != e.v)].sort_values("tick")
        ad = e[e.event == "player_death"]; vt = ad.v.map(team)
        ta = ca = ca_end = np.nan
        if len(pl):
            pt = pl.iloc[0].tick; b = ad.tick < pt
            ta = 5 - int(((vt == 2) & b).sum()); ca = 5 - int(((vt == 3) & b).sum()); ca_end = 5 - int(((vt == 3) & (ad.tick <= end.tick)).sum())
        z = snap(d, r, int(f) + 20 * 64, 3); zz, dd = zone(z.x.values, z.y.values)
        ct_a = int((zz == 0).sum()); ct_b = int((zz == 1).sum())
        # T split: alive Ts within 900 of the site NOT planted, 5 s before plant (fake / split signal)
        tsplit = np.nan
        if len(pl):
            zt = snap(d, r, int(pl.iloc[0].tick) - 5 * 64, 2); a, dt_ = zone(zt.x.values, zt.y.values)
            ps = 0 if pl.iloc[0].site[-1] == "A" else 1
            tsplit = int(((a != ps) & (dt_ < 900)).sum())
        rows.append(dict(ct_a=ct_a, ct_b=ct_b, tsplit=tsplit, ta=ta, ca=ca, ca_end=ca_end, m=d.name, r=r, tw=end.winner == "T", reason=end.reason, dur=(end.tick - f) / TICK,
            planted=len(pl) > 0, psite=(pl.iloc[0].site[-1] if len(pl) else None), ptime=((pl.iloc[0].tick - f) / TICK if len(pl) else np.nan),
            kills=len(dt), tfk=(team.get(dt.iloc[0].a) == 2 if len(dt) else None), fk=((dt.iloc[0].tick - f) / TICK if len(dt) else np.nan),
            full=full[2] and full[3]))
df = pd.DataFrame(rows)
df = df[df.reason.notna() & df.tw.notna()]
def prop(x): x = np.asarray(x, float); n = len(x); p = x.mean(); return dict(v=p, n=n, se=max(np.sqrt(p * (1 - p) / n), 0.5 / n))
def med(x): x = np.asarray(x, float); x = x[~np.isnan(x)]; return dict(v=float(np.median(x)), n=len(x), se=float(1.2533 * x.std() / np.sqrt(len(x))))
out = {"t_win": prop(df.tw), "t_win_full": prop(df[df.full].tw), "full_share": prop(df.full), "plant_rate": prop(df.planted),
       "plant_A": prop(df[df.planted].psite == "A"), "median_dur": med(df.dur), "median_first_kill": med(df.fk),
       "kills_per_round": dict(v=float(df.kills.mean()), n=len(df), se=float(df.kills.std() / np.sqrt(len(df)))),
       "first_kill_T": prop(df[df.tfk.notna()].tfk.astype(bool)), "postplant_t_win": prop(df[df.planted].tw)}
for k, nm in [("t_killed", "t_elim"), ("bomb_exploded", "explode"), ("ct_killed", "ct_elim"), ("bomb_defused", "defuse"), ("time_ran_out", "timeout")]:
    out["win_" + nm] = prop(df.reason == k)
pp = df[df.planted]; diff = (pp.ta - pp.ca).astype(int).clip(-3, 3)
out["alive_T_plant"] = dict(v=float(pp.ta.mean()), n=len(pp)); out["alive_CT_plant"] = dict(v=float(pp.ca.mean()), n=len(pp))
out["alive_diff_dist"] = {str(k): float(v) for k, v in diff.value_counts(normalize=True).sort_index().items()}
out["pp_twin_by_diff"] = {str(k): dict(v=float(g.tw.mean()), n=len(g)) for k, g in pp.groupby(diff)}
out["ct_no_touch"] = prop(((pp.reason == "bomb_exploded") & (pp.ca_end > 0)) | False)
out["ct_no_touch_by_diff"] = {str(k): float((((g.reason == "bomb_exploded") & (g.ca_end > 0))).mean()) for k, g in pp.groupby(diff)}
out["reasons"] = df.reason.value_counts().to_dict()
pl = df[df.planted].ptime
out["plant_time_quantiles"] = pl.quantile([.1, .25, .5, .75, .9]).tolist()
early = df.planted & (df.ptime < 45)
out["t_plan_mix"] = {"rush_a": float((early & (df.psite == "A")).mean()), "rush_b": float((early & (df.psite == "B")).mean())}
out["t_plan_mix"]["default"] = 1 - sum(out["t_plan_mix"].values())
out["ct_a_share_hist"] = {str(k): float(v) for k, v in (df[(df.ct_a + df.ct_b) >= 3].pipe(lambda g: (5 * g.ct_a / (g.ct_a + g.ct_b)).round().astype(int)).value_counts(normalize=True).sort_index()).items()}
out["plant_time_by_site"] = {k: g.ptime.quantile([.1, .25, .5, .75, .9]).tolist() for k, g in pp.groupby("psite")}
out["tsplit_dist"] = {str(k): float(v) for k, v in pp.tsplit.dropna().astype(int).clip(0, 3).value_counts(normalize=True).sort_index().items()}
(ROOT / "data/derived/pro_targets.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
