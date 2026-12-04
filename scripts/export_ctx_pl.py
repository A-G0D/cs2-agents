# usage: nice uv run --with duckdb --with numpy scripts/export_ctx_pl.py : writes data/mv_all/<m>.pl and <m>.ctx (local data only), places.txt
import pathlib, duckdb, numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "data/cs1k/de_dust2", ROOT / "data/mv_all"
PL = {n: i + 1 for i, n in enumerate((ROOT / "data/mv/places.txt").read_text().split())}
for m in sorted(p.name for p in SRC.iterdir() if p.is_dir()):
    con = duckdb.connect(); con.execute("SET memory_limit='1GB'; SET threads=2")
    s, a, e = f"'{SRC/m}/states.parquet'", f"'{SRC/m}/actions.parquet'", f"'{SRC/m}/events.parquet'"
    names = [x[0] for x in con.execute(f"select distinct last_place_name from {s} where last_place_name is not null and last_place_name<>''").fetchall()]
    assert all(n in PL for n in names), (m, names)
    vals = ",".join("('" + n.replace("'", "''") + f"',{PL[n]})" for n in names) or "('',0)"
    con.execute(f"create temp table pm(name varchar,id int); insert into pm values {vals}")
    r = con.execute(f"""SELECT coalesce(pm.id,0),coalesce(s.team_num,0) FROM {s} s JOIN {a} a USING(tick,player_id)
        LEFT JOIN pm ON pm.name=s.last_place_name WHERE s.player_alive ORDER BY s.player_id,s.tick""").fetchall()
    arr = np.array(r, dtype="u1").reshape(-1, 2)[:, ::-1]
    assert (OUT / f"{m}.bin").stat().st_size // 52 == len(arr), m
    arr.tofile(OUT / f"{m}.pl")
    # per round: scores + team balance sums at the round's first tick; winner from round_end events
    q = con.execute(f"""WITH f AS (SELECT round_idx, min(tick) t0 FROM {s} GROUP BY 1)
        SELECT f.round_idx, max(s.t_score), max(s.ct_score), coalesce(sum(s.balance) FILTER (s.team_num=2),0), coalesce(sum(s.balance) FILTER (s.team_num=3),0)
        FROM f JOIN {s} s ON s.round_idx=f.round_idx AND s.tick=f.t0 GROUP BY 1 ORDER BY 1""").fetchall()
    win = {k: v for k, v in con.execute(f"select round_idx, winner from {e} where event='round_end' and winner is not null").fetchall()}
    lines = []
    for ri, ts, cs, bt, bc in q:
        pv = {"T": 1, "CT": 2}.get(win.get(ri - 1), 0)
        lines.append(f"{ri} {ts} {cs} {bt} {bc} {int(ri == 0 or ts + cs == 12)} {pv}")
    (OUT / f"{m}.ctx").write_text("\n".join(lines) + "\n")
    print(m, len(arr), len(lines), flush=True)
