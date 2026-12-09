# Limits

- One map. The grid, places and targets are all Dust2.
- The simulator is 2D with one height per cell. It has no economy carried between rounds, no half-time and no grenade line-ups.
- Rounds in `oracle`, `probench` and `exploit` start from a new match: each player has $800, which buys a pistol and armour. `scorecard` does the same unless run with `--econ full`. The pro statistics they are compared with cover every round, and pros hold a rifle or sniper in 0.73 of T and 0.72 of CT player-rounds (`data/derived/loadouts.json`). The Nash mix was solved on pistol starts. `league3` has full-buy scenarios.
- Fights in the simulator kill more than pro fights do. T players get 4.05 to 4.24 kills a round against 3.14 for the pros. A round ends with both sides alive in 0.007 to 0.025 of grid rounds, against 0.21 for the pros. Between 0.15 and 0.27 of kills come from 1,500 to 2,500 units away, against 0.07. The duel table has no Glock data at that range, so a Glock duel there uses the fallback kill time, a median of 0.6 s. The `fights` block of each scorecard file has the full comparison.
- The agents have not played in the real game. The demo clip shows the game's own bots.
- `cs2bridge/` has never been run against a server.
- Bots driven by the intent model lose to the Nash plans (0.390 round win on the grid from a pistol start), and their mix of intents is 0.231 total variation away from the pros' from a pistol start and 0.131 from a full buy.
- Per-player movement is not captured: a player's own motion library predicts them no better than a teammate's.
- The league ran for one generation. Its imitation term reads a per-player parameter table that is not in the repo, so `league3 --imit` falls back to synthetic rows.
- The raw matches are not in the repo. `scripts/fetch.sh de_dust2 64` downloads them; the scripts that rebuild the derived files have not been run from a clean clone.
- The map-geometry world (`realworld.rs`, the `valve-maps` feature) needs Dust2's navigation file and collision triangles under `data/valve/`. They belong to Valve and are not included. `scripts/vpkx.py`, `navdump.py` and `export_tris.py` read them out of your own install; that route has not been run from a clean clone, and without the files the feature's tests and the map-geometry half of `scorecard` do not run.
