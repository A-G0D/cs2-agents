# Status

| Stage | What exists | State |
|---|---|---|
| Simulator | 5v5 bomb rounds on a Dust2 grid, 16 ticks per second | Parameters fit to the pro matches; T round win and play after the bomb plant do not match the pros (see Results) |
| Round plans | Double oracle over 6-number plans, solved to a Nash mix | Beats teams sampled from pro statistics as T, not as CT |
| Safe exploitation | Adapts across a 24-round half inside a fixed loss budget | Gains against scripted teams on both sides; loses under 2 points of round win to an adversary |
| Intent model | 13 intents and 26 map places from 150 features, one 12-number vector per player | Trained; weights in `weights/` |
| Per-player bots | Route and aim generators fit to each player | Identifiable above chance; second-by-second movement is not individual |
| League | Self-play with exploiters over economy scenarios | One generation run |
| Spectator | `spectate`: live matches from the simulator in a local browser page | Written, not yet compiled or run |
| Game bridge | Server plugin and UDP link in `cs2bridge/` | Written, never run against a server |
