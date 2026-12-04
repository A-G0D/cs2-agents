# Style parameters per (match, slot, side, half). Run: nice uv run --with duckdb --with pandas --with numpy python scripts/style_params.py
import glob, os, resource, sys
import duckdb, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS = 64
A = {"BombsiteA", "ExtendedA", "LongA", "LongDoors", "OutsideLong", "Pit", "ARamp", "UnderA", "Catwalk", "ShortStairs"}
MID = {"Middle", "MidDoors", "TopofMid", "Side"}
B = {"BombsiteB", "BDoors", "UpperTunnel", "LowerTunnel", "OutsideTunnel", "TunnelStairs", "Hole"}
GREN = set(range(43, 49)); RIFLE = {7, 16, 60, 8, 39, 10, 13}; NONGUN = {41, 42, 49, 59} | GREN
MOVE = ["forward", "back", "left", "right"]


def params(tk, rl):
    """tk: live alive tick rows of one player subset; rl: per-round rows of same subset -> dict of ~42 params."""
    p = {}
    if len(tk) == 0 or len(rl) == 0:
        return p
    s = tk.speed.values
    for q in (25, 50, 75, 90): p[f"spd_q{q}"] = np.percentile(s, q)
    p["spd_mean"] = s.mean()
    mv = s > 10
    p["stop_share"] = 1 - mv.mean()
    p["walk_rate"] = tk.walk.mean(); p["duck_rate"] = tk.duck.mean(); p["jump_rate"] = tk.jump.mean()
    p["walk_when_moving"] = tk.walk[mv].mean() if mv.any() else np.nan
    p["duck_amt_mean"] = tk.duck_amount.mean()
    ay = tk.delta_yaw.abs().values
    for q in (50, 90, 99): p[f"yawspd_q{q}"] = np.percentile(ay, q)
    p["flick_rate"] = (ay > 5).mean()
    p["pitchspd_q90"] = np.percentile(tk.delta_pitch.abs().values, 90)
    p["pitch_mean"] = tk.pitch.mean(); p["pitch_std"] = tk.pitch.std()
    sh = tk[tk.shot_edge]
    p["shot_speed_med"] = sh.speed.median() if len(sh) else np.nan
    p["shot_still_share"] = (sh.speed < 30).mean() if len(sh) else np.nan
    p["shots_per_s"] = len(sh) / (len(tk) / FPS)
    for c in ("ff_speed", "ff_gap", "first_move_s", "arrival_s", "mate_dist", "mate_dist_q10"):
        p[{"ff_speed": "firstfire_speed", "ff_gap": "firstfire_move_gap_ticks"}.get(c, c)] = rl[c].mean()
    p["first_move_s_med"] = rl.first_move_s.median()
    for c in ("a20", "mid20", "b20", "n_places20", "changes", "spawn_share", "first_death", "first_fire", "throws", "alive_s"):
        p[c] = rl[c].mean()
    w = tk.active_weapon_id
    p["gren_hold_share"] = w.isin(GREN).mean(); p["knife_share"] = w.isin({42, 59}).mean() + (w >= 500).mean()
    p["awp_share"] = (w == 9).mean(); p["rifle_share"] = w.isin(RIFLE).mean()
    return p


def match_info(d, con):
    """Dir hash -> match_id: per-round per-slot deaths from events vs round_player (round = round_idx+1); best exact-round count."""
    ev = con.sql(f"select round_idx+1 r, player_id s, count(*) n from '{d}/events.parquet' where event='player_death' group by 1,2").df()
    mine = {r: tuple(int(g.set_index('s').n.get(i, 0)) for i in range(10)) for r, g in ev.groupby("r")}
    rp = con.sql(f"select match_id,round r,player_slot s,deaths from '{ROOT}/data/meta/round_player.parquet' where map_name='de_dust2'").df()
    best = (0, None)
    for mid, g in rp.groupby("match_id"):
        pv = g.pivot(index="r", columns="s", values="deaths").fillna(0).astype(int)
        sc = sum(1 for r, v in mine.items() if r in pv.index and tuple(pv.loc[r].reindex(range(10), fill_value=0)) == v)
        best = max(best, (sc, mid), key=lambda t: t[0])
    return best[1] if best[0] >= 0.8 * len(mine) else None


def one_match(d, odd_only=False):
    con = duckdb.connect(); con.execute("set memory_limit='1GB'; set threads=2")
    ev = con.sql(f"select tick,round_idx,event,player_id,weapon_id from '{d}/events.parquet' where event in ('round_freeze_end','round_end','player_death','weapon_fire','grenade_thrown')").df()
    fe = ev[ev.event == "round_freeze_end"].set_index("round_idx").tick
    re_ = ev[ev.event == "round_end"].groupby("round_idx").tick.min()
    tk = con.sql(f"""select s.tick,s.player_id slot,s.round_idx rd,s.pitch,s.yaw,s.pos_x x,s.pos_y y,s.vel_x,s.vel_y,s.duck_amount,
        s.active_weapon_id,s.last_place_name place,s.team_num,a.delta_yaw,a.delta_pitch,a.forward,a.back,a.left,a.right,a.jump,a.duck,a.walk,a.fire
        from '{d}/states.parquet' s join '{d}/actions.parquet' a using(tick,player_id)
        where s.player_alive and s.team_num in (2,3)""").df().rename(columns={})
    tk["t0"] = tk.rd.map(fe); tk["t1"] = tk.rd.map(re_)
    tk = tk[(tk.tick >= tk.t0) & (tk.tick <= tk.t1)].sort_values(["rd", "slot", "tick"]).reset_index(drop=True)
    tk["speed"] = np.hypot(tk.vel_x, tk.vel_y)
    for c in MOVE + ["jump", "duck", "walk", "fire"]: tk[c] = tk[c].astype(bool)
    g = tk.groupby(["rd", "slot"], sort=False)
    tk["shot_edge"] = tk.fire & ~g.fire.shift(1, fill_value=False)
    mvk = tk[MOVE].any(axis=1)
    tk["lm"] = g.tick.transform(lambda x: x)  # placeholder to keep index aligned
    tk["lm"] = tk.tick.where(mvk); tk["lm"] = tk.groupby(["rd", "slot"], sort=False).lm.ffill()
    tk["gap"] = (tk.tick - tk.lm).fillna(128).clip(upper=128)
    tk["rel"] = (tk.tick - tk.t0) / FPS
    tk["zone"] = np.select([tk.place.isin(A), tk.place.isin(MID), tk.place.isin(B)], ["A", "M", "B"], "")
    # nearest teammate every 16 ticks
    sm = tk[tk.tick % 16 == 0][["tick", "slot", "team_num", "x", "y"]]
    mm = sm.merge(sm, on=["tick", "team_num"], suffixes=("", "_o")); mm = mm[mm.slot != mm.slot_o]
    mm["dist"] = np.hypot(mm.x - mm.x_o, mm.y - mm.y_o)
    nn = mm.groupby(["tick", "slot"]).dist.min().reset_index().merge(tk[["tick", "slot", "rd"]], on=["tick", "slot"])
    nnr = nn.groupby(["rd", "slot"]).dist.agg(mate_dist="mean", mate_dist_q10=lambda x: x.quantile(.1))
    # per-round facts
    deaths = ev[ev.event == "player_death"].sort_values("tick").groupby("round_idx").head(1).set_index("round_idx")
    gf = ev[(ev.event == "weapon_fire") & ~ev.weapon_id.isin(NONGUN) & ~(ev.weapon_id >= 500)].sort_values("tick").groupby("round_idx").head(1).set_index("round_idx")
    thr = ev[ev.event == "grenade_thrown"].groupby(["round_idx", "player_id"]).size()
    rows = []
    for (rd, slot), r in tk.groupby(["rd", "slot"], sort=False):
        e = r[r.rel < 20]
        shots = r[r.shot_edge]
        movedt = r[(r[MOVE].any(axis=1)) | (r.speed > 20)]
        dp = deaths.place.get(rd) if "place" in deaths else None
        arr = np.nan
        if rd in deaths.index:
            vt = tk[(tk.rd == rd) & (tk.slot == deaths.player_id[rd]) & (tk.tick <= deaths.tick[rd])]
            if len(vt):
                cp = vt.place.iloc[-1]; hit = r[r.place == cp]
                if len(hit) and cp: arr = hit.rel.iloc[0]
        rows.append(dict(rd=rd, slot=slot, side="T" if r.team_num.iloc[0] == 2 else "CT",
            ff_speed=shots.speed.iloc[0] if len(shots) else np.nan, ff_gap=shots.gap.iloc[0] if len(shots) else np.nan,
            first_move_s=movedt.rel.iloc[0] if len(movedt) else np.nan,
            a20=float((e.zone == "A").any()), mid20=float((e.zone == "M").any()), b20=float((e.zone == "B").any()),
            n_places20=e.place.nunique(), changes=(r.place != r.place.shift()).sum() - 1,
            spawn_share=r.place.isin(["TSpawn", "CTSpawn"]).mean(), alive_s=r.rel.iloc[-1],
            first_death=float(rd in deaths.index and deaths.player_id[rd] == slot),
            first_fire=float(rd in gf.index and gf.player_id[rd] == slot), throws=float(thr.get((rd, slot), 0)),
            arrival_s=arr))
    rl = pd.DataFrame(rows).merge(nnr.reset_index(), on=["rd", "slot"], how="left")
    order = {r: i for i, r in enumerate(sorted(tk.rd.unique()))}
    rl["half"] = rl.rd.map(order) % 2; tk["half"] = tk.rd.map(order) % 2; tk["side"] = np.where(tk.team_num == 2, "T", "CT")
    out = []
    for slot in range(10):
        for side in ("ALL", "T", "CT"):
            for half, hn in (((1, "odd"),) if odd_only else ((None, "all"), (1, "odd"), (0, "even"))):
                m = (tk.slot == slot) & ((tk.side == side) if side != "ALL" else True) & ((tk.half == half) if half is not None else True)
                mr = (rl.slot == slot) & ((rl.side == side) if side != "ALL" else True) & ((rl.half == half) if half is not None else True)
                p = params(tk[m], rl[mr])
                if p: out.append(dict(slot=slot, side=side, part=hn, n_rounds=int(mr.sum()), **p))
    return pd.DataFrame(out)


if __name__ == "__main__":
    odd = "--odd" in sys.argv; dirs = [a for a in sys.argv[1:] if not a.startswith("--")]
    if odd and not dirs:  # leak-free: odd rounds only, one subprocess (one match) at a time -> style_params_odd.parquet
        import subprocess
        os.makedirs(f"{ROOT}/data/derived/odd", exist_ok=True)
        for d in sorted(glob.glob(f"{ROOT}/data/cs1k/de_dust2/*")):
            if not os.path.exists(f"{ROOT}/data/derived/odd/{os.path.basename(d)}.parquet"):
                subprocess.run(["nice", sys.executable, __file__, "--odd", d], check=True)
        pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{ROOT}/data/derived/odd/*.parquet"))]).to_parquet(f"{ROOT}/data/derived/style_params_odd.parquet"); sys.exit()
    if odd:
        df = one_match(dirs[0], True); df.insert(0, "match_dir", os.path.basename(dirs[0]))
        df.to_parquet(f"{ROOT}/data/derived/odd/{os.path.basename(dirs[0])}.parquet"); print(os.path.basename(dirs[0]), len(df), "rss_MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 2**20, flush=True); sys.exit()
    con = duckdb.connect(); res = []
    meta = con.sql(f"select distinct match_id,team1,team2 from '{ROOT}/data/meta/matches.parquet'").df().set_index("match_id")
    for d in sorted(glob.glob(f"{ROOT}/data/cs1k/de_dust2/*")):
        df = one_match(d); mid = match_info(d, con)
        df.insert(0, "match_dir", os.path.basename(d)); df.insert(1, "match_id", mid)
        df.insert(2, "team1", meta.team1.get(mid)); df.insert(3, "team2", meta.team2.get(mid))
        res.append(df); print(os.path.basename(d), mid, len(df), "rss_MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 2**20, flush=True)
    os.makedirs(f"{ROOT}/data/derived", exist_ok=True)
    pd.concat(res).to_parquet(f"{ROOT}/data/derived/style_params.parquet")
