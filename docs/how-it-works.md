# How it works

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
