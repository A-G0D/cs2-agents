# usage: nice uv run --with duckdb --with numpy scripts/export_places.py [N|all]
# Per match: data/mv/<m>.pl = 2 bytes (team_num, place id) per row of <m>.bin, same rows/order. data/mv/places.txt = id order (1-based).
import sys, pathlib, duckdb, numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "data/cs1k/de_dust2", ROOT / "data/mv"
PL = {}
def export(m):
    con = duckdb.connect(); con.execute("SET memory_limit='1GB'; SET threads=2")
    s, a = f"'{SRC/m}/states.parquet'", f"'{SRC/m}/actions.parquet'"
    names = sorted(x[0] for x in con.execute(f"select distinct last_place_name from {s} where last_place_name is not null and last_place_name<>''").fetchall())
    for n in names: PL.setdefault(n, len(PL) + 1)
    assert len(PL) < 255
    vals = ",".join("('" + n.replace("'", "''") + f"',{PL[n]})" for n in names) or "('',0)"
    con.execute(f"create temp table pm(name varchar,id int); insert into pm values {vals}")
    r = con.execute(f"""SELECT coalesce(pm.id,0) AS pl,coalesce(s.team_num,0) AS tm FROM {s} s JOIN {a} a USING(tick,player_id)
        LEFT JOIN pm ON pm.name=s.last_place_name WHERE s.player_alive AND s.round_idx%4=2 ORDER BY s.player_id,s.tick""").fetchnumpy()
    arr = np.stack([np.asarray(r["tm"]), np.asarray(r["pl"])], 1).astype("u1")
    assert (OUT / f"{m}.bin").stat().st_size // 52 == len(arr), m
    arr.tofile(OUT / f"{m}.pl")
    return len(arr)
if __name__ == "__main__":
    ms = sorted(p.name for p in SRC.iterdir() if p.is_dir())
    n = sys.argv[1] if len(sys.argv) > 1 else "2"
    for m in ms if n == "all" else ms[:int(n)]:
        print(m, export(m), flush=True)
    (OUT / "places.txt").write_text("\n".join(sorted(PL, key=PL.get)) + "\n")
