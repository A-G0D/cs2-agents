"""Fit duel/combat stats from CS2 pro match events; writes data/derived/combat.json."""
import os; _R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
import json
import os

import duckdb
import numpy as np
import pandas as pd

D = _R + "/data/cs1k/de_dust2"
OUT = _R + "/data/derived/combat.json"
BINS = [0, 250, 500, 1000, 1500, 2500, 99999]
TICKS_PER_S = 64
MIN_KILLS = 50
MIN_TTK_N = 20
PREFIRE_TICKS = 3 * TICKS_PER_S

ID_NAMES = {7: "ak47", 9: "awp", 16: "m4a4", 60: "m4a1_s", 1: "deagle", 4: "glock", 61: "usp_s",
            13: "galilar", 10: "famas", 3: "fiveseven", 30: "tec9", 32: "p2000", 36: "p250",
            17: "mac10", 34: "mp9", 40: "ssg08", 8: "aug", 39: "sg556"}
# Approximate standard CS2 street prices (USD).
PRICES = {"ak47": 2700, "awp": 4750, "m4a4": 3100, "m4a1_s": 2900, "deagle": 700, "glock": 200,
          "usp_s": 200, "galilar": 1800, "famas": 2050, "fiveseven": 500, "tec9": 500,
          "p2000": 200, "p250": 300, "mac10": 1050, "mp9": 1250, "ssg08": 1700, "aug": 3300,
          "sg556": 3000}


def fnum(x):
    return None if pd.isna(x) else float(x)


con = duckdb.connect()
ev = con.sql(f"""select filename as m, tick, round_idx as r, event, player_id as v,
    attacker_id as a, weapon_id as w, headshot, dmg_health, distance_units as d
    from read_parquet('{D}/*/events.parquet', union_by_name=true, filename=true)""").df()

deaths_all = ev[ev.event == "player_death"].dropna(subset=["a", "w"]).copy()
deaths_all = deaths_all[deaths_all.a != deaths_all.v]
deaths_all["w"] = deaths_all.w.astype(int)
deaths_all["a"] = deaths_all.a.astype(int)
deaths_all["v"] = deaths_all.v.astype(int)
deaths_all["did"] = np.arange(len(deaths_all))
deaths_all["headshot"] = deaths_all.headshot.fillna(False).astype(float)

counts = deaths_all.w.value_counts()
weapon_ids = {n: i for i, n in ID_NAMES.items() if counts.get(i, 0) >= MIN_KILLS}
weapons = list(weapon_ids)
wid_to_name = {i: n for n, i in weapon_ids.items()}
deaths = deaths_all[deaths_all.w.isin(wid_to_name)].copy()

# TTK: attacker's first player_hurt on victim (same round) up to the death, weapon = kill weapon.
hurts = ev[(ev.event == "player_hurt")].dropna(subset=["a", "v", "d"]).copy()
hurts["a"] = hurts.a.astype(int)
hurts["v"] = hurts.v.astype(int)
hm = deaths.merge(hurts[["m", "r", "a", "v", "tick", "d"]], on=["m", "r", "a", "v"],
                  suffixes=("", "_h"))
hm = hm[(hm.tick_h <= hm.tick) & (hm.tick_h >= hm.tick - PREFIRE_TICKS)]
first = hm.sort_values("tick_h").groupby("did").head(1).copy()
first["ttk"] = (first.tick - first.tick_h) / TICKS_PER_S
first["bin"] = pd.cut(first.d_h, BINS, right=False, labels=False)
first["name"] = first.w.map(wid_to_name)

ttk_s, ttk_p90 = {}, {}
for n in weapons:
    row, row90 = [], []
    for b in range(len(BINS) - 1):
        s = first[(first.name == n) & (first.bin == b)].ttk
        row.append(float(s.median()) if len(s) >= MIN_TTK_N else None)
        row90.append(float(s.quantile(0.9)) if len(s) >= MIN_TTK_N else None)
    ttk_s[n] = row
    ttk_p90[n] = row90

# Damage per hit by weapon and distance bin.
dh = ev[ev.event == "player_hurt"].dropna(subset=["w", "d", "dmg_health"]).copy()
dh["name"] = dh.w.astype(int).map(wid_to_name)
dh = dh[dh.name.notna()]
dh["bin"] = pd.cut(dh.d, BINS, right=False, labels=False)
dmg_per_hit = {}
for n in weapons:
    g = dh[dh.name == n].groupby("bin").dmg_health.mean()
    dmg_per_hit[n] = [fnum(g.get(b)) for b in range(len(BINS) - 1)]

hs = deaths.assign(name=deaths.w.map(wid_to_name)).groupby("name").headshot.mean()
hs_rate = {n: float(hs[n]) for n in weapons}

# First-seen: earliest weapon_fire by killer or victim in the 3 s before the death,
# ignoring shots fired after a shooter's own death in that round.
fires = ev[ev.event == "weapon_fire"].dropna(subset=["v"])[["m", "r", "v", "tick"]].copy()
fires["v"] = fires.v.astype(int)
first_death = deaths_all.groupby(["m", "r", "v"]).tick.min().rename("dt").reset_index()
fm = deaths_all[["did", "m", "r", "a", "v", "tick"]].rename(columns={"v": "vic", "tick": "td"}) \
    .merge(fires, on=["m", "r"])
fm = fm[(fm.tick <= fm.td) & (fm.tick >= fm.td - PREFIRE_TICKS) & ((fm.v == fm.a) | (fm.v == fm.vic))]
fm = fm.merge(first_death, left_on=["m", "r", "v"], right_on=["m", "r", "v"], how="left")
fm = fm[fm.dt.isna() | (fm.tick <= fm.dt)]
fst = fm.sort_values("tick").groupby("did").head(1)
first_seen_win = float((fst.v == fst.a).mean()) if len(fst) else None

# TTK from killer's first shot (captures misses/spray): killer alive, within 3 s before the kill.
kd = deaths[["did", "m", "r", "a", "tick", "d", "w"]].rename(columns={"a": "k", "tick": "td"})
kf = kd.merge(fires.rename(columns={"v": "k"}), on=["m", "r", "k"])
kf = kf[(kf.tick <= kf.td) & (kf.tick >= kf.td - PREFIRE_TICKS)]
kf = kf.merge(first_death.rename(columns={"v": "k", "dt": "kdt"}), on=["m", "r", "k"], how="left")
kf = kf[kf.kdt.isna() | (kf.tick <= kf.kdt)]
kf = kf.sort_values("tick").groupby("did").head(1).copy()
kf["ttk"] = (kf.td - kf.tick) / TICKS_PER_S
kf["bin"] = pd.cut(kf.d, BINS, right=False, labels=False)
kf["name"] = kf.w.map(wid_to_name)

ttk_fire_s, ttk_fire_p90 = {}, {}
for n in weapons:
    row, row90 = [], []
    for b in range(len(BINS) - 1):
        s = kf[(kf.name == n) & (kf.bin == b)].ttk
        row.append(float(s.median()) if len(s) >= MIN_TTK_N else None)
        row90.append(float(s.quantile(0.9)) if len(s) >= MIN_TTK_N else None)
    ttk_fire_s[n] = row
    ttk_fire_p90[n] = row90

out = {
    "weapons": weapons,
    "weapon_ids": weapon_ids,
    "dist_bins": BINS,
    "ttk_s": ttk_s,
    "ttk_p90": ttk_p90,
    "ttk_fire_s": ttk_fire_s,
    "ttk_fire_p90": ttk_fire_p90,
    "dmg_per_hit": dmg_per_hit,
    "hs_rate": hs_rate,
    "first_seen_win": first_seen_win,
    "prices": {n: PRICES[n] for n in weapons},
    "n_duels": int(len(deaths_all)),
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(out, f, indent=2)
print(f"wrote {OUT}: weapons={len(weapons)} first_seen_win={first_seen_win} n_duels={out['n_duels']}")
