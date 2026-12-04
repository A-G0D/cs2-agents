# usage: nice uv run --with duckdb --with numpy scripts/export_move.py [N_MATCHES|all]
# Per match: data/mv/<m>.bin (52-byte LE rows, alive only, sorted pid,tick, rounds idx%4==2)
#            data/mv/<m>.grid (cx,cy,layer,n,ngrounded,sumz_grounded over ALL rounds).
import sys, os, pathlib, resource
import duckdb, numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC, OUT, NR = ROOT / "data/cs1k/de_dust2", ROOT / os.environ.get("MV_OUT", "data/mv"), 2
RF = "" if os.environ.get("MV_ALL") else " AND s.round_idx%4=2"  # MV_ALL=1: every round
DT = np.dtype([("tick", "<u4"), ("pid", "u1"), ("rnd", "u1"), ("flags", "<u2"), ("wid", "<u2"),
               ("hp", "u1"), ("duck", "u1")] + [(k, "<f4") for k in
               "x y z vx vy vz yaw pitch dyaw dpitch".split()])
assert DT.itemsize == 52
FL = "grounded is_scoped forward back left right jump duck walk".split()
def export(m):
    con = duckdb.connect(); con.execute("SET memory_limit='1GB'; SET threads=2")
    s, a = f"'{SRC/m}/states.parquet'", f"'{SRC/m}/actions.parquet'"
    flags = " + ".join(f"(CASE WHEN {'s' if i < 2 else 'a'}.{c} THEN {1<<i} ELSE 0 END)" for i, c in enumerate(FL))
    r = con.execute(f"""SELECT s.tick,s.player_id,s.round_idx,{flags},s.active_weapon_id,
        least(greatest(s.health,0),255),round(s.duck_amount*255),s.pos_x,s.pos_y,s.pos_z,s.vel_x,s.vel_y,s.vel_z,
        s.yaw,s.pitch,a.delta_yaw,a.delta_pitch FROM {s} s JOIN {a} a USING(tick,player_id)
        WHERE s.player_alive{RF} ORDER BY s.player_id,s.tick""").fetchnumpy()
    arr = np.empty(len(r["tick"]), DT)
    for name, col in zip(DT.names, r.values()): arr[name] = np.asarray(col)
    arr.tofile(OUT / f"{m}.bin")
    g = con.execute(f"""SELECT floor(pos_x/8)::INT,floor(pos_y/8)::INT,floor(pos_z/32)::INT,count(*),
        count(*) FILTER (grounded),coalesce(sum(pos_z) FILTER (grounded),0) FROM {s} WHERE player_alive GROUP BY ALL""").fetchall()
    (OUT / f"{m}.grid").write_text("\n".join(",".join(map(str, x)) for x in g))
    return len(arr), len(g)
if __name__ == "__main__":
    ms = sorted(p.name for p in SRC.iterdir() if p.is_dir())
    n = sys.argv[1] if len(sys.argv) > 1 else "2"
    for m in ms if n == "all" else ms[:int(n)]:
        print(m, export(m), f"rss_mb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:.0f}", flush=True)
