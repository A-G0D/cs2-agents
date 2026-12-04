# usage: nice uv run --with duckdb --with numpy scripts/grid_places.py
# Majority last_place_name per sim grid cell -> data/derived/grid_places.txt
# format: "w h cell ox oy" / "N" / N place names / then one line per cell "idx place_id" (1-based; walkable gaps BFS-filled)
import json, pathlib, duckdb, collections
ROOT = pathlib.Path(__file__).resolve().parent.parent
g = json.load(open(ROOT / "data/derived/dust2_grid.json"))
w, h, cell, (ox, oy) = g["w"], g["h"], g["cell"], g["origin"]
con = duckdb.connect(); con.execute("SET memory_limit='1GB'; SET threads=2")
src = str(ROOT / "data/cs1k/de_dust2/*/states.parquet")
rows = con.execute(f"""select cast(floor((pos_x - ({ox}))/{cell}) as int) cx, cast(floor((pos_y - ({oy}))/{cell}) as int) cy, last_place_name, count(*) n
 from read_parquet('{src}') where last_place_name is not null and last_place_name<>'' and pos_x is not null group by 1,2,3""").fetchall()
cnt = collections.defaultdict(collections.Counter)
for cx, cy, p, n in rows:
    if 0 <= cx < w and 0 <= cy < h: cnt[(cx, cy)][p] += n
names = sorted({p for c in cnt.values() for p in c}); pid = {p: i + 1 for i, p in enumerate(names)}
lab = {k: pid[c.most_common(1)[0][0]] for k, c in cnt.items()}
walk = [[v is not None for v in r] for r in g["z"]]
q = collections.deque(lab); seen = set(lab)
while q:
    x, y = q.popleft()
    for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
        a, b = x + dx, y + dy
        if 0 <= a < w and 0 <= b < h and walk[b][a] and (a, b) not in seen: seen.add((a, b)); lab[(a, b)] = lab[(x, y)]; q.append((a, b))
out = [f"{w} {h} {cell} {ox} {oy}", str(len(names)), *names] + [f"{y*w+x} {l}" for (x, y), l in sorted(lab.items(), key=lambda t: (t[0][1], t[0][0])) if walk[y][x]]
(ROOT / "data/derived/grid_places.txt").write_text("\n".join(out) + "\n")
print(len(names), "places;", sum(map(sum, walk)), "walkable;", len(cnt), "observed cells")
