"""Assert-based checks for data/derived/dust2_grid.json (run after build_grid.py)."""
import os; _R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
import json
import math

PATH = _R + "/data/derived/dust2_grid.json"


def walkable(g, xy):
    x, y = xy
    ix = math.floor((x - g["origin"][0]) / g["cell"])
    iy = math.floor((y - g["origin"][1]) / g["cell"])
    return 0 <= ix < g["w"] and 0 <= iy < g["h"] and g["z"][iy][ix] is not None


def main():
    with open(PATH) as f:
        g = json.load(f)
    assert len(g["z"]) == g["h"] and all(len(r) == g["w"] for r in g["z"])
    n = sum(v is not None for r in g["z"] for v in r)
    assert 2000 <= n <= 40000, n
    for key in ("spawn_t", "spawn_ct", "site_a", "site_b"):
        assert g[key], key
        assert all(walkable(g, p) for p in g[key]), key
    names = g["places"]
    print("places:", names)
    assert any("long" in p.lower() for p in names), "no LongA-like place"
    assert any("bombsitea" in p.lower().replace(" ", "") for p in names), "no BombsiteA"
    assert any("bombsiteb" in p.lower().replace(" ", "") for p in names), "no BombsiteB"
    print(f"walkable={n} places={len(names)}")


if __name__ == "__main__":
    main()
