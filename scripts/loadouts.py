# Pro loadout per round at freeze end. usage: [CS1K=<dir>] python3 -I scripts/loadouts.py
# writes data/derived/loadouts.json. Pure pyarrow + stdlib. No match or player identity is written.
import pathlib, json, math, os, random
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
ROOT = pathlib.Path(__file__).resolve().parent.parent
D = pathlib.Path(os.environ.get("CS1K") or ROOT / "data/cs1k/de_dust2")  # CS1K=<dir> overrides the match folder
CLS = {}  # weapon id -> class (CS2 defindex)
for c, ids in dict(sniper=(9, 40, 11, 38), rifle=(7, 16, 60, 13, 10, 8, 39), smg=(17, 19, 23, 24, 26, 33, 34), heavy=(25, 27, 28, 29, 35, 14),
                   pistol=(1, 2, 3, 4, 30, 32, 36, 61, 63, 64)).items():
    for i in ids: CLS[i] = c
ORDER = ["sniper", "rifle", "smg", "heavy", "pistol"]
SMOKE, FLASH = 45, 43
# stand-ins (same class, in the combat.json list) for weapons the list lacks; heavy has no class in the list so it maps to an smg
STAND = {11: "awp", 38: "awp", 8: "m4a4", 39: "ak47", 19: "mp9", 23: "mp9", 24: "mp9", 26: "mp9", 33: "mp9", 25: "mp9", 27: "mp9", 28: "mp9", 29: "mp9", 35: "mp9", 14: "mp9",
         2: "p250", 32: "usp_s", 63: "tec9", 64: "deagle"}
NOGUN = {2: "glock", 3: "usp_s"}  # no gun held: starting pistol of the side
RNG = random.Random(0); NB = 300
W = json.load(open(ROOT / "data/derived/combat.json")); WL, WID = W["weapons"], W["weapon_ids"]
ID2NAME = {v: k for k, v in WID.items()}

def wilson(k, n):
    p = k / n; z = 1.96; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return dict(v=p, n=n, k=k, lo=max(0.0, c - h), hi=min(1.0, c + h))
def mean_ci(xs):
    m = sum(xs) / len(xs); b = sorted(sum(RNG.choice(xs) for _ in xs) / len(xs) for _ in range(NB))
    return dict(v=m, n=len(xs), lo=b[int(.025 * NB)], hi=b[int(.975 * NB) - 1])

def pick(inv, team):  # -> (class, weapon index, used_stand_in)
    guns = [i for i in inv if i in CLS]
    if not guns: return "pistol", WL.index(NOGUN[team]), True
    best = min(guns, key=lambda i: ORDER.index(CLS[i]))
    if best in ID2NAME: return CLS[best], WL.index(ID2NAME[best]), False
    return CLS[best], WL.index(STAND[best]), True

def match(d):
    ev = pq.read_table(d / "events.parquet", columns=["tick", "round_idx", "event"]).to_pylist()
    fe = {}
    for e in ev:
        if e["event"] == "round_freeze_end": fe[e["round_idx"]] = min(fe.get(e["round_idx"], e["tick"]), e["tick"])
    st = pq.read_table(d / "states.parquet", columns=["tick", "round_idx", "player_id", "team_num", "inventory_ids", "armor_value", "has_defuser"])
    st = st.filter(pc.is_in(st["tick"], pa.array([t + i for t in fe.values() for i in range(4)], st.schema.field("tick").type))).to_pylist()
    first = {}
    for s in st:
        if s["team_num"] in (2, 3) and s["round_idx"] in fe and fe[s["round_idx"]] <= s["tick"] <= fe[s["round_idx"]] + 3:
            k = (s["round_idx"], s["player_id"])
            if k not in first or s["tick"] < first[k]["tick"]: first[k] = s
    out, skipped = [], 0
    for r in sorted(fe):
        ps = {2: [], 3: []}
        for (rr, _), s in first.items():
            if rr == r: ps[s["team_num"]].append(s)
        if len(ps[2]) != 5 or len(ps[3]) != 5: skipped += 1; continue
        side = {}
        for t in (2, 3):
            rows = []
            for s in ps[t]:
                inv = s["inventory_ids"] or []
                c, w, si = pick(inv, t); rows.append((c, w, si, (s["armor_value"] or 0) > 0, bool(s["has_defuser"]), inv.count(SMOKE), inv.count(FLASH)))
            side[t] = rows
        out.append(side)
    return out, skipped

def main():
    ms = sorted(p for p in D.iterdir() if (p / "events.parquet").exists()); assert len(ms) == 64
    R, skipped = [], 0
    for d in ms:
        o, s = match(d); R += o; skipped += s
    assert R and all(len(r[t]) == 5 for r in R for t in (2, 3))
    rows = [[sorted(p[1] for p in r[2]), sorted(p[1] for p in r[3]), sum(p[3] for p in r[2]), sum(p[3] for p in r[3]), sum(p[4] for p in r[3]),
             sum(p[5] for p in r[2]), sum(p[6] for p in r[2]), sum(p[5] for p in r[3]), sum(p[6] for p in r[3])] for r in R]
    nm = {2: "T", 3: "CT"}; S = {}
    S["n_rounds"] = len(R)
    S["class_share_by_side"] = {nm[t]: {c: wilson(sum(p[0] == c for r in R for p in r[t]), 5 * len(R)) for c in ORDER} for t in (2, 3)}
    S["all_ten_pistol_class_share"] = wilson(sum(all(p[0] == "pistol" for t in (2, 3) for p in r[t]) for r in R), len(R))
    def bt(r, t):
        k = sum(p[0] in ("rifle", "sniper") for p in r[t]); return "0" if k == 0 else "1-2" if k <= 2 else "3-4" if k <= 4 else "5"
    S["buy_type_share_by_side"] = {nm[t]: {b: wilson(sum(bt(r, t) == b for r in R), len(R)) for b in ("0", "1-2", "3-4", "5")} for t in (2, 3)}
    S["mean_players_with_armour_by_side"] = {nm[t]: mean_ci([sum(p[3] for p in r[t]) for r in R]) for t in (2, 3)}
    S["mean_ct_kits"] = mean_ci([sum(p[4] for p in r[3]) for r in R])
    npr = 10 * len(R); si = sum(p[2] for r in R for t in (2, 3) for p in r[t])
    meta = dict(weapons=WL, matches=len(ms), rounds_skipped_not_5v5=skipped,
        fields_found=["inventory_ids (all items held)", "armor_value", "has_helmet", "has_defuser", "has_bomb", "active_weapon_id"],
        definition="inventory_ids at freeze end (ticks f..f+3): highest class held, sniper>rifle>smg>heavy>pistol; knife, grenades, c4 ignored; ties by inventory order. armour = armor_value>0; kit = has_defuser; smokes/flashes = count of those ids in the inventories of the side's five players (item ids 45 and 43)",
        row_layout=["T weapon idx x5 sorted", "CT weapon idx x5 sorted", "T armour", "CT armour", "CT kits", "T smokes", "T flashes", "CT smokes", "CT flashes"],
        minus_one_quantities="none (every quantity is held in the data)",
        stand_in_map={ID2NAME.get(k, str(k)): v for k, v in STAND.items()} | {"id%d" % k: v for k, v in STAND.items()},
        no_gun_stand_in="no gun held -> glock (T) / usp_s (CT)", heavy_note="no heavy weapon is in the combat.json list; heavy maps to mp9 (class shares still count it as heavy)",
        stand_in_share_of_player_rounds=wilson(si, npr), intervals="Wilson for shares over player-rounds (rounds for round shares); bootstrap over rounds for means")
    out = dict(meta=meta, summary=S, rounds=rows)
    p = ROOT / "data/derived/loadouts.json"; p.write_text(json.dumps(out, separators=(",", ":")))
    print(p.stat().st_size, "bytes", len(rows), "rounds")
main()
