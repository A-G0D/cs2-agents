"""events json -> clips.json. Usage: pick.py events.json clips.json [target_seconds=75]"""
import json, sys

TR = 64            # fallback tickrate if header is unfinalized
PRE, POST = 4.0, 3.0   # s; research: ~3-5s lead-in, ~2-3s tail (editor convention, unverified)
GAP = 8.0          # s between kills of one player to count as one multi-kill
MK = {1: 1, 2: 4, 3: 10, 4: 20, 5: 40}
SNIPER = {"awp", "ssg08", "scar20", "g3sg1"}
# Dust2 external vantages: PLACEHOLDER coords (x y z pitch yaw) from memory, UNVERIFIED, tune in-game.
VANTAGES = [("long_doors", "1300 2400 120 10 200"), ("mid_doors", "-500 1500 150 10 90"),
            ("b_window", "-1500 2600 200 15 330"), ("a_site", "1100 2600 150 15 270")]


def pick(data, target=75.0, clutches=None):
    """clutches: optional logevents.parse() rounds; a kill-group by the clutch player in that round gets +8*vs."""
    cl = {(r["round"], r["clutch"]["player"]): r["clutch"]["vs"] for r in clutches or [] if r.get("clutch")}
    tr = data["header"].get("tickrate") or TR
    ev = data["events"]
    kills = [e for e in ev if e["event"] == "player_death" and e["tick"] > 0
             and e["attacker"] and e["attacker"] != e["userid"]]
    plant = {e["round"]: e["tick"] for e in ev if e["event"] == "bomb_planted"}
    cands, groups = [], {}
    for k in kills:
        g = groups.setdefault((k["round"], k["attacker"]), [[]])
        if g[-1] and k["tick"] - g[-1][-1]["tick"] > GAP * tr: g.append([])
        g[-1].append(k)
    for (rnd, att), gl in groups.items():
        for g in gl:
            s = MK[min(len(g), 5)] + 0.0
            tags = []
            for k in g:
                if k.get("headshot"): s += 1; tags.append("hs")
                if k.get("penetrated"): s += 2; tags.append("wallbang")
                if k.get("noscope"): s += 3; tags.append("noscope")
                if k["weapon"] in SNIPER: s += 1; tags.append(k["weapon"])
                if k.get("thrusmoke"): s += 1; tags.append("smoke")
                if rnd in plant and k["tick"] >= plant[rnd]: s += 1; tags.append("post-plant")
            if (rnd, g[0].get("attacker_name")) in cl:
                s += 8 * cl[(rnd, g[0]["attacker_name"])]; tags.append("clutch1v%d" % cl[(rnd, g[0]["attacker_name"])])
            label = {1: "kill", 2: "double", 3: "triple", 4: "quad", 5: "ace"}[min(len(g), 5)]
            cands.append({"round": rnd, "player": g[0]["attacker_name"], "player_userid": att,
                          "start_tick": max(1, int(g[0]["tick"] - PRE * tr)),
                          "end_tick": int(g[-1]["tick"] + POST * tr), "kills": len(g),
                          "label": label + (" " + "/".join(sorted(set(tags))) if tags else ""),
                          "score": s})
    chosen, total = [], 0.0
    for c in sorted(cands, key=lambda c: -c["score"]):
        d = (c["end_tick"] - c["start_tick"]) / tr
        if total + d > target: continue
        if any(c["start_tick"] < o["end_tick"] and o["start_tick"] < c["end_tick"] for o in chosen): continue
        chosen.append(c); total += d
    chosen.sort(key=lambda c: c["start_tick"])
    for i, c in enumerate(chosen):
        # shot types: POV always; every 2nd multi-kill gets an external-camera pass of the same ticks
        c["shots"] = [{"type": "pov"}]
        if c["kills"] >= 2 or i % 2:
            n, pos = VANTAGES[i % len(VANTAGES)]
            c["shots"].append({"type": "external", "vantage": n, "pos": pos})
    return {"tickrate": tr, "total_seconds": round(total, 1), "clips": chosen}


if __name__ == "__main__":
    from logevents import parse  # optional 4th arg: server log glob -> clutch bonus
    import glob
    cl = parse(sorted(glob.glob(sys.argv[4]))) if len(sys.argv) > 4 else None
    out = pick(json.load(open(sys.argv[1])), float(sys.argv[3]) if len(sys.argv) > 3 else 75.0, cl)
    json.dump(out, open(sys.argv[2], "w"), indent=1)
