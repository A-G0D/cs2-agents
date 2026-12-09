# cs2-agents

Team-strategy bots for Counter-Strike on Dust2: a Rust round simulator fit to 64 pro matches, round plans solved to a Nash mix on top of it, and a model of what each player intends to do next.

![Wireframe view of a round turning into game footage](media/demo.gif)

The clip is the game's built-in bots, replayed and filmed by the scripts in `clips/`. The agents in this repo run in the simulator only and have not played in the real game.

## Results

Measured inside the simulator or on held-out matches. "Pro-fitted" teams are samplers fit to the pro matches, not recordings of real players.

| Metric | Ours | Reference |
|---|---|---|
| T round win against pro-fitted CT | 72.5% Nash, 78.1% with safe exploitation | 55.9% pro-fitted T |
| CT round win against pro-fitted T | 38.7% Nash, 43.6% with safe exploitation | 44.1% pro-fitted CT |
| Intent top-1 on 16 held-out matches | 0.489 | 0.278 majority class |

The simulator does not yet match the pros on T win rate or play after the plant. [All rows and the correction notice](docs/results.md), [known limits](docs/limits.md).

## Run it

The simulator needs stable Rust. Reading the weights needs Python 3 with numpy.

```sh
git clone https://github.com/A-G0D/cs2-agents
cd cs2-agents/sim
cargo test --release                                                  # 56 tests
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

More: [status by stage](docs/status.md), [how it works](docs/how-it-works.md), [weights](docs/weights.md).

## Data and licence

Code is MIT (see `LICENSE`).

The weights and the files under `sim/stubs/` and `data/derived/` are derived from [CounterStrike-Dataset](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset) by ArnieRamesh, licensed CC BY-NC 4.0, and carry that licence: non-commercial use, with attribution. Players appear only as index numbers. Counter-Strike, its maps and its assets are Valve's property; none are included.

The music in the clip is "Determined Pursuit (epic orchestra loop)" by Emma_MA, released under CC0. A 25-second cut of it is in `clips/assets/music/`.

The agents are for offline and local use. Do not run them on matchmaking or any anti-cheat protected server.
