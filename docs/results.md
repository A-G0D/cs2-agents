# Results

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
| League, generation 1 (`league3_result.txt`) | Exploitability 0.525, benchmark 0.471 | none | none set |

`scorecard` plays in two worlds. The grid world is built from where pro players stood and ships in `data/derived/`. The map-geometry world reads navigation and collision files from a Counter-Strike install; those are not in the repo, so a clean clone reproduces the grid numbers only.

`scorecard` reads the duel table fitted to the pro matches (`data/derived/combat.json`), as `oracle`, `probench` and `exploit` do. Correction, 2026-12-04: this README used to report T round win as 0.475 on the grid and 0.547 on map geometry and called that a match with the pros. Those runs read a four-weapon placeholder table (`sim/stubs/combat.json`) in which every weapon killed at the same speed at every distance. The figures are withdrawn; the scorecard rows above are reruns on the fitted table.

`idtransfer_result.txt` keeps an earlier run whose identifier was trained on the same rounds the generators were fit on. It is labelled as leaky and its numbers are not used here.
