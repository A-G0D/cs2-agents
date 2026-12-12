# Live spectator

Watch the agents play full matches in a local browser page, driven by the simulator as it runs.

## Status

Compiled locally with Cargo offline in the dev profile. Browser playback and live controls remain unverified. There are no tests for it. `sim.rs`, the plans, the weights and `Cargo.toml` are unchanged, and no dependencies were added.

## Usage

On macOS, open `Watch Match.command` to build offline and open the viewer. For an optimized build from the repository root use

```sh
cargo run --release --manifest-path sim/Cargo.toml --bin spectate -- --open
```

It serves `http://127.0.0.1:8765/`. The match waits until a page is connected. Ctrl-C stops it.

| Option | Values | Default |
|---|---|---|
| `--open` | open the default browser | off |
| `--port`, `--seed` | numbers | 8765, 1 |
| `--t` | `nash` `pro` `model` `rush_a` `rush_b` `default` | `nash` |
| `--ct` | `nash` `pro` `model` `ct_hold` `ct_stack_a` `ct_stack_b` `ct_deep` | `nash` |
| `--econ` | `match` (money carries over), `full` (everyone has a rifle) | `match` |
| `--speed` | `0.5` `1` `2` `4` `8` | 1 |

Keys: Space play/pause, `.` step 0.5 s while paused, `N` finish the round or cut the break, `1`-`5` speed, `V` view, Esc deselect. The page also has plan choices per side and a seed box. A plan change applies from the next round, or at once during a briefing.

## Plan, and what was built

1. **Run real matches.** `show.rs` uses the same decision loop as `plans::rollout`: every agent decides on ticks divisible by 8. Each round draws a plan for each side from the chosen source. Matches have 12-round halves, a side swap and first to 13; 12-12 is a draw.
2. **Explain the play.** Team tactic and agent intent come from the plan's numbers, the last order given and live state. Kills, utility, bomb events and round ends are read from the simulator after each tick.
3. **Stream it.** `server.rs` sends the latest state about 20 times a second as server-sent events. A slow page skips frames but still gets every event of the round.
4. **Draw it.** `web/map.js` builds an original contour map from the walkable grid and its heights, with trails, routes, smokes, shot lines and the bomb. `web/app.js` has the scoreboard, round history, team panels, event feed, plan record and controls.

The code is in `sim/src/bin/spectate/`. The page files are compiled into the program, so rebuild after editing them.

**T view / CT view** shows enemies only where that team last saw them, using the simulator's own shared team memory.

**"Model reads"** is the intent model's top prediction for an agent. It drives the agent only when the plan source is `model`.

**Network safety:** it listens on 127.0.0.1 only and serves a fixed list of routes, never a file path. It refuses other host names and control requests from other sites, and the page may load nothing external.

## Limits

- The Nash mix was solved on pistol starts. With `match` or `full` economy it plays outside those conditions, so scores here are not comparable with `docs/results.md`.
- The adaptive T plan and safe exploitation are not offered as plan sources.
- A kill always takes a player from full health to dead in this simulator, so there are no health bars.
- The briefing and the pause after a round exist only in the viewer.
- For plan-driven agents, the model's "previous intent" input is its own last prediction.
- Changing plans or the seed during a match breaks repeatability. The same options and seed without changes should replay the same match.
- All open pages share one match and its controls.
- T and CT views still show grenades in flight, kills and death marks from both teams.
- Simulator limits in `docs/limits.md` apply.

## Next validation

1. `cd sim && cargo build --release --bin spectate`, then `cargo test --release` to confirm nothing else moved.
2. Start it and check the map shape, A/B sites and spawns, and that facing and movement look right.
3. Play one match at 8x: check the half-time swap, the score, the final card and the automatic next match.
4. Try pause, step, skip, each plan source, both team views, and stopping and restarting the server with the page open.
5. Run one seed twice and compare the round history.
6. Confirm a control request without the `X-Spectate` header, and any request with another `Host`, gets a 403.
