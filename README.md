# cs2-agents

Team-strategy agents for Counter-Strike on Dust2, for people who study game AI. A round simulator in Rust with no dependencies is fit to 64 pro matches; round plans are solved to a Nash equilibrium mix on top of it; a small model predicts what each player intends to do next.

![Demo: wireframe view of a round turning into game footage](media/demo.gif)

The clip is a local replay of the game's built-in bots, filmed and cut by the scripts in `clips/`. The agents in this repo run in the simulator and do not drive the game yet.

## Status

| Stage | What exists | State |
|---|---|---|
| Simulator | 5v5 bomb rounds on a Dust2 grid, 16 ticks per second | Parameters fit to the pro matches; T round win and play after the bomb plant do not match the pros (see Results) |
| Round plans | Double oracle over 6-number plans, solved to a Nash mix | Beats teams sampled from pro statistics as T, not as CT |
| Safe exploitation | Adapts across a 24-round half inside a fixed loss budget | Gains against scripted teams on both sides; loses under 2 points of round win to an adversary |
| Intent model | 13 intents and 26 map places from 150 features, one 12-number vector per player | Trained; weights in `weights/` |
| Per-player bots | Route and aim generators fit to each player | Identifiable above chance; second-by-second movement is not individual |
| League | Self-play with exploiters over economy scenarios | One generation run |
| Game bridge | Server plugin and UDP link in `cs2bridge/` | Written, never run against a server |
| Duel solver | A 1v1 gunfight as a zero-sum game over weapon, distance, health, movement and burst, solved by value iteration in `sim/src/duel.rs` | Solved; a best-responding opponent gains at most 0.00001 of a duel (see Results) |
| Browser game | `counterslap/`: the duel policy and a small game core compiled to WebAssembly, with a 2D page | Runs from a local server; not deployed |

## Quickstart

The simulator needs stable Rust. Reading the weights needs Python 3 with numpy.

```sh
git clone https://github.com/A-G0D/cs2-agents
cd cs2-agents/sim
cargo test --release                                                  # 66 tests
cargo run --release --bin probench -- --threads 2 --halves 20         # about a minute
cargo run --release --bin scorecard -- 40 2                           # rounds, threads
cargo run --release --bin oracle -- --minutes 1 --total 2 --threads 2
```

`probench` prints the table in `results/probench_result.txt`; that file used `--halves 200`. `scorecard` compares simulator rounds with the pro statistics and rewrites `results/scorecard_result.txt`; with `--econ full` added, every player starts with a rifle and armour and the report goes to `results/scorecard_full_result.txt`. `oracle` searches for round plans and writes the Nash mix to `oracle_policy.txt` in the current folder; the other programs read the shipped `weights/oracle_policy.txt`. The remaining programs are in `sim/src/bin/`.

To load the intent model:

```python
import numpy as np
z = np.load("weights/intent_model.npz")
x = np.zeros(150)                      # one feature row; data/derived/intent_features.txt defines each entry
u, is_t = 0, 1                         # player index 0..639; is_t is 1 for T, 0 for CT
theta = z["th"][u] + z["ths"][2 * u + is_t]         # player vector plus its per-side offset
h = np.maximum(0, x @ z["W1"] + z["b1"])
intent = h @ z["W2"] + z["b2"] + z["Ui"] @ theta      # 13 logits, names in z["intents"]
place  = h @ z["W3"] + z["b3"] + z["Ut"] @ theta      # 26 logits, names in z["places"]
```

## How it works

```
64 pro matches on Dust2 (positions, actions, events)
  |
  |-- scripts/build_grid.py, fit_combat.py, pro_targets.py
  |       walkable grid, duel model, round targets
  |                 |
  |                 v
  |        sim/  5v5 round simulator  <------------------+
  |                 |                                    |
  |                 |-- oracle     Nash mix of plans     |
  |                 |-- exploit    adapts across a half  |
  |                 |-- probench   vs pro-fitted teams   |
  |                 |-- scorecard  sim vs pro, by metric |
  |                 '-- league3    self-play league      |
  |                                                      |
  '-- scripts/intent.py                                  |
          intent labels -> intent model -> model bots ---'
```

1. `scripts/` turns the matches into a walkable grid built from where players stood, a duel model, and a table of round targets such as T win rate and plant timing. `postplant_targets.py` and `loadouts.py` add two more tables from the same matches: play around the bomb plant, and what each player holds at the start of a round. The simulator does not read them yet.
2. `sim/` plays 5v5 bomb rounds on that grid. A round is 115 seconds at 16 ticks per second, with rifles, armour, kits, smokes and flashes.
3. A round plan is 6 numbers in [0, 1]. `oracle` grows a set of plans for each side by adding the best response to the current mix, found by cross-entropy search, then solves the matrix game.
4. `exploit` starts from the Nash mix and shifts toward the opponent's observed weakness during a half. It may give up a fixed budget of expected loss against Nash: 0.02 rounds per round played as T, 0.01 as CT, over 24 rounds. The idea is [safe opponent exploitation](https://dl.acm.org/doi/10.1145/2716322) by Ganzfried and Sandholm.
5. `scripts/intent.py` labels 444,608 decision points with one of 13 intents by rule and trains a one-hidden-layer network to predict the intent and target place from what the player can observe. Each player gets a 12-number vector added to the logits.
6. `league3` trains a main agent and an exploiter per generation and promotes the main agent only if it passes a held-out benchmark, in the style of [PSRO](https://arxiv.org/abs/1711.00832).

### The clip

`clips/demoevents.py` reads the kill events out of a replay file. `clips/film.py` plays that replay in the game and records each chosen moment, with sound: the kills from the shooter's view, and six moments without a kill (a jump, hiding, crouching, lighting a molotov) from a third-person camera. `clips/edit2.py` builds the wireframe opening, alternates fights of about a second with those scenes, and lays music under the game sound. The GIF above has no sound. It needs macOS, the legacy CS:GO build, ffmpeg, numpy and Pillow.

## Results

Every number below was measured inside the simulator or on held-out matches, and each row names the file in `results/` it comes from. "Pro-fitted" teams are samplers fit to the pro matches' site choice, timing and CT split. They are not recordings of real players.

| Metric | Ours | Reference | Goal |
|---|---|---|---|
| T round win against pro-fitted CT (`probench_result.txt`, 200 halves of 24 rounds) | 72.5% Nash, 78.1% with safe exploitation | 55.9% pro-fitted T | Above reference: met |
| CT round win against pro-fitted T (`probench_result.txt`) | 38.7% Nash, 43.6% with safe exploitation | 44.1% pro-fitted CT | Above reference: not met |
| Safe exploitation as T, round win in points over playing Nash (`exploit_result.txt`, 200 halves each) | +10.0, +6.6, +5.8, +1.0 against four scripted CTs; -0.3 against Nash; -1.7 against an adversary | 0 = Nash | Gain with a loss under 2: met |
| Safe exploitation as CT (`exploit_result.txt`) | +10.6, +2.5, +1.2 against three scripted Ts; -0.3 against Nash; -1.9 against an adversary | 0 = Nash | Loss under 2: met. Two of the three gains are inside their error bars |
| T round win, Nash against Nash (`scorecard_result.txt` from a pistol start, `scorecard_full_result.txt` from a full buy; 400 rounds per world) | Pistol start: 0.670 grid, 0.632 map geometry. Full buy: 0.565 grid, 0.615 map geometry | 0.517 in the [pro matches](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset) | Match the pros: not met. 0.517 is inside the 95% interval of the full-buy grid run only |
| T win after the plant (same two files) | Pistol start: 0.617 grid, 0.745 map geometry. Full buy: 0.500 grid, 0.678 map geometry | 0.82 pros | Match the pros: not met |
| Rounds ending in an explosion (same two files) | Pistol start: 0.010 grid, 0.135 map geometry. Full buy: 0.005 grid, 0.068 map geometry | 0.17 pros | Match the pros: not met on the grid. 0.17 is inside the 95% interval of the pistol-start map-geometry run |
| Kills per round, T / CT (same two files) | Pistol start: 4.24 / 3.12 grid, 4.06 / 3.26 map geometry. Full buy: 4.05 / 3.62 grid, 4.10 / 3.48 map geometry | 3.14 / 3.48 pros | Match the pros: not met for T |
| Intent top-1 on 16 held-out matches (`intent_tests.txt`) | 0.489 | 0.278 majority class | Above the majority class: met |
| Calibration error of the intent model (`intent_tests.txt`) | 0.0019 | 0.05 pass line | Met |
| Player picked out of 10 from generated routes (`idtransfer_result.txt`) | 0.183 | 0.100 chance, 0.213 from real routes | Above chance: met |
| Position error 5 s ahead, motion matching (`motionmatch_result.txt`) | 201.8 units | 286.2 standing still | Own-player library better than a teammate's: not met (0.3 units apart) |
| Model-driven bots against Nash plans (same two files) | Round win from a pistol start: 0.390 grid, 0.328 map geometry. Full buy: 0.345 grid, 0.285 map geometry | 0.5 = even | Not met |
| Duel solver, most a best-responding opponent gains in any matchup (`duelbench_result.txt`) | 0.00001 of a duel | 0.02 pass line | Met; every best-response check converged |
| Browser game core, WebAssembly build against the native build (`counterslap/core/tests/core.rs`, 3 seeds of 2,000 ticks) | 0 differing ticks | 0 | Met |
| League, generation 1 (`league3_result.txt`) | Exploitability 0.525, benchmark 0.471 | none | none set |

`scorecard` plays in two worlds. The grid world is built from where pro players stood and ships in `data/derived/`. The map-geometry world reads navigation and collision files from a Counter-Strike install; those are not in the repo, so a clean clone reproduces the grid numbers only.

`scorecard` reads the duel table fitted to the pro matches (`data/derived/combat.json`), as `oracle`, `probench` and `exploit` do. Correction, 2026-12-04: this README used to report T round win as 0.475 on the grid and 0.547 on map geometry and called that a match with the pros. Those runs read a four-weapon placeholder table (`sim/stubs/combat.json`) in which every weapon killed at the same speed at every distance. The figures are withdrawn; the scorecard rows above are reruns on the fitted table.

`idtransfer_result.txt` keeps an earlier run whose identifier was trained on the same rounds the generators were fit on. It is labelled as leaky and its numbers are not used here.

## Weights

| File | Contents | Size |
|---|---|---|
| `weights/intent_model.npz` | Intent model: 150 features, 64 hidden units, 13 intents, 26 places, vectors for 640 players | 305 KB |
| `sim/stubs/intent_model.txt` | The same model as text, read by the simulator | 245 KB |
| `weights/oracle_policy.txt` | Nash mix over round plans for both sides; the T side mixes 3 plans at 0.578, 0.136 and 0.286 | 1 KB |
| `weights/league3_state.txt` | League checkpoint after generation 1 | 26 KB |

## Limits

- One map. The grid, places and targets are all Dust2.
- The simulator is 2D with one height per cell. It has no economy carried between rounds, no half-time and no grenade line-ups.
- Rounds in `oracle`, `probench` and `exploit` start from a new match: each player has $800, which buys a pistol and armour. `scorecard` does the same unless run with `--econ full`. The pro statistics they are compared with cover every round, and pros hold a rifle or sniper in 0.73 of T and 0.72 of CT player-rounds (`data/derived/loadouts.json`). The Nash mix was solved on pistol starts. `league3` has full-buy scenarios.
- Fights in the simulator kill more than pro fights do. T players get 4.05 to 4.24 kills a round against 3.14 for the pros. A round ends with both sides alive in 0.007 to 0.025 of grid rounds, against 0.21 for the pros. Between 0.15 and 0.27 of kills come from 1,500 to 2,500 units away, against 0.07. The duel table has no Glock data at that range, so a Glock duel there uses the fallback kill time, a median of 0.6 s. The `fights` block of each scorecard file has the full comparison.
- The solved duel policy does not shoot like the pros. In a rifle mirror at 900 units it fires 0.967 of its shots standing still, against 0.650 for the pros, and its median burst is 5 shots against 2 (`duelbench_result.txt`, section 4).
- The agents have not played in the real game. The demo clip shows the game's own bots.
- `cs2bridge/` has never been run against a server.
- Bots driven by the intent model lose to the Nash plans (0.390 round win on the grid from a pistol start), and their mix of intents is 0.231 total variation away from the pros' from a pistol start and 0.131 from a full buy.
- Per-player movement is not captured: a player's own motion library predicts them no better than a teammate's.
- The league ran for one generation. Its imitation term reads a per-player parameter table that is not in the repo, so `league3 --imit` falls back to synthetic rows.
- The raw matches are not in the repo. `scripts/fetch.sh de_dust2 64` downloads them; the scripts that rebuild the derived files have not been run from a clean clone.
- The map-geometry world (`realworld.rs`, the `valve-maps` feature) needs Dust2's navigation file and collision triangles under `data/valve/`. They belong to Valve and are not included. `scripts/vpkx.py`, `navdump.py` and `export_tris.py` read them out of your own install; that route has not been run from a clean clone, and without the files the feature's tests and the map-geometry half of `scorecard` do not run.

## Data and licence

Code is MIT (see `LICENSE`).

The weights and the files under `sim/stubs/` and `data/derived/`, and `counterslap/web/policy.bin.gz`, are derived from [CounterStrike-Dataset](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset) by ArnieRamesh, licensed CC BY-NC 4.0, and carry that licence: non-commercial use, with attribution. Players appear only as index numbers. Counter-Strike, its maps and its assets are Valve's property; none are included.

The music in the clip is "Determined Pursuit (epic orchestra loop)" by Emma_MA, released under CC0. A 25-second cut of it is in `clips/assets/music/`.

The agents are for offline and local use. Do not run them on matchmaking or any anti-cheat protected server.
