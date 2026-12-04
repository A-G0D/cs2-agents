"""Derive a walkable occupancy grid of de_dust2 from pro player positions.

v1 note: one z per cell (median of alive samples). Dust2 has two vertical
levels in a few spots (catwalk/tunnels), so those cells get a blended z.
shortcut: single z per cell, upgrade by keying cells on (ix, iy, z-band).
"""
import os; _R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
import glob
import json
import os
import tempfile
from collections import deque

import duckdb
import numpy as np

ROOT = _R
DATA = os.path.join(ROOT, "data/cs1k/de_dust2")
OUT_DIR = os.path.join(ROOT, "data/derived")
CELL = 32.0
MIN_SAMPLES = 3
SITE_RADIUS = 300.0


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='1GB'")
    states = os.path.join(DATA, "*/states.parquet")
    events = os.path.join(DATA, "*/events.parquet")
    con.execute(
        f"""create view s as select filename, tick, round_idx, player_id, pos_x, pos_y, pos_z,
        last_place_name, player_alive, team_num
        from read_parquet('{states}', union_by_name=true, filename=true)"""
    )
    con.execute(
        f"""create view ev as select filename, event, site,
        coalesce(event_x, player_x) ex, coalesce(event_y, player_y) ey
        from read_parquet('{events}', union_by_name=true, filename=true)
        where event = 'bomb_planted'"""
    )

    x0, y0, mx, my = con.execute(
        "select min(pos_x), min(pos_y), max(pos_x), max(pos_y) from s where player_alive"
    ).fetchone()
    x0 = float(np.floor(x0 / CELL) * CELL)
    y0 = float(np.floor(y0 / CELL) * CELL)
    w = int(np.floor((mx - x0) / CELL)) + 1
    h = int(np.floor((my - y0) / CELL)) + 1

    cell_sql = (
        f"cast(floor((pos_x - {x0}) / {CELL}) as int) ix, "
        f"cast(floor((pos_y - {y0}) / {CELL}) as int) iy"
    )
    # shortcut: z medians come from a per-cell histogram of round(z) (error < 0.5 units);
    # exact duckdb median()/approx_quantile() exhausted the 1GB cap on the full table.
    cnt = np.zeros((h, w), dtype=int)
    zhist = {}
    for ix, iy, z, n in con.execute(
        f"select ix, iy, round(pos_z)::int, count(*) from (select {cell_sql}, pos_z from s where player_alive) "
        "group by 1, 2, 3"
    ).fetchall():
        cnt[iy, ix] += n
        zhist.setdefault((iy, ix), []).append((z, n))
    zmed = np.full((h, w), np.nan)
    for (iy, ix), pairs in zhist.items():
        pairs.sort()
        half = sum(n for _, n in pairs) / 2
        acc = 0
        for z, n in pairs:
            acc += n
            if acc >= half:
                zmed[iy, ix] = z
                break

    places = [""] + sorted(
        r[0] for r in con.execute(
            "select distinct last_place_name from s where last_place_name is not null and last_place_name <> ''"
        ).fetchall()
    )
    pidx = {p: i for i, p in enumerate(places)}
    place = np.zeros((h, w), dtype=int)
    best = np.zeros((h, w), dtype=int)
    for iy, ix, name, c in con.execute(
        f"select iy, ix, last_place_name, count(*) c from (select {cell_sql}, last_place_name from s "
        "where player_alive and last_place_name is not null and last_place_name <> '') "
        "group by 1, 2, 3"
    ).fetchall():
        if c > best[iy, ix]:
            best[iy, ix] = c
            place[iy, ix] = pidx[name]

    walk = (cnt >= MIN_SAMPLES) & ~np.isnan(zmed)
    keep = largest_component(walk)

    spawns = {"spawn_t": set(), "spawn_ct": set()}
    for x, y, team in con.execute(
        """select (p).x, (p).y, team_num from (
            select team_num, arg_min(struct_pack(x := pos_x, y := pos_y, a := player_alive), tick) p
            from s group by filename, round_idx, player_id, team_num)
        where (p).a"""
    ).fetchall():
        key = "spawn_t" if team == 2 else "spawn_ct" if team == 3 else None
        if key is None:
            continue
        c = cell_of(x, y, x0, y0)
        if c and keep[c[1], c[0]]:
            spawns[key].add(c)

    sites = {"site_a": set(), "site_b": set()}
    for site, ex, ey in con.execute("select site, ex, ey from ev").fetchall():
        key = {"BombsiteA": "site_a", "BombsiteB": "site_b"}.get(site)
        if key is None or ex is None or ey is None:
            continue
        for iy in range(h):
            for ix in range(w):
                if not keep[iy, ix]:
                    continue
                cx = x0 + (ix + 0.5) * CELL
                cy = y0 + (iy + 0.5) * CELL
                if (cx - ex) ** 2 + (cy - ey) ** 2 <= SITE_RADIUS ** 2:
                    sites[key].add((ix, iy))

    def centers(cells):
        return [[x0 + (ix + 0.5) * CELL, y0 + (iy + 0.5) * CELL] for ix, iy in sorted(cells)]

    z_out = [
        [float(zmed[r, c]) if keep[r, c] else None for c in range(w)] for r in range(h)
    ]
    out = {
        "cell": CELL,
        "origin": [x0, y0],
        "w": w,
        "h": h,
        "z": z_out,
        "place": [[int(place[r, c]) if keep[r, c] else 0 for c in range(w)] for r in range(h)],
        "places": places,
        "spawn_t": centers(spawns["spawn_t"]),
        "spawn_ct": centers(spawns["spawn_ct"]),
        "site_a": centers(sites["site_a"]),
        "site_b": centers(sites["site_b"]),
    }
    with open(os.path.join(OUT_DIR, "dust2_grid.json"), "w") as f:
        json.dump(out, f)
    write_ppm(os.path.join(OUT_DIR, "dust2_grid.ppm"), keep, place, len(places))
    print(f"walkable={int(keep.sum())} places={len(places)} grid={w}x{h}")


def cell_of(x, y, x0, y0):
    ix = int(np.floor((x - x0) / CELL))
    iy = int(np.floor((y - y0) / CELL))
    return (ix, iy)


def largest_component(walk):
    h, w = walk.shape
    seen = np.zeros_like(walk, dtype=bool)
    best = []
    for r in range(h):
        for c in range(w):
            if not walk[r, c] or seen[r, c]:
                continue
            comp = []
            q = deque([(r, c)])
            seen[r, c] = True
            while q:
                y, x = q.popleft()
                comp.append((y, x))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and walk[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            q.append((ny, nx))
            if len(comp) > len(best):
                best = comp
    keep = np.zeros_like(walk, dtype=bool)
    for y, x in best:
        keep[y, x] = True
    return keep


def write_ppm(path, keep, place, nplaces):
    h, w = keep.shape
    rng = np.random.default_rng(0)
    palette = rng.integers(40, 255, size=(max(nplaces, 1), 3), dtype=np.uint8)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[keep] = palette[place[keep]]
    img = img[::-1]  # y up
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(img.tobytes())


if __name__ == "__main__":
    main()
