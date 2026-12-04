#!/usr/bin/env python3
"""Drive demo playback with a .vdm script (the game fires commands at chosen demo ticks).
netcon freezes this Mac build and `wait` does not exist, so this is the only timed control."""
import os, json
G = os.path.expanduser("~/Library/Application Support/Steam/steamapps/common/Counter-Strike Global Offensive/csgo")
DEMO = os.environ.get("CS2A_DEMO", "match")   # replay file name in the game folder, without .dem
def names():
    ev = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "gotv_ev.json")))["events"]
    m = {}
    for e in ev:
        if e["event"] == "player_death":
            for k in ("userid", "attacker"):
                n = e.get(k + "_name", "")
                if n and not n.startswith("uid"): m[e[k]] = n
    return m
def write_vdm(skip_to, actions, poll=None, demo=DEMO):
    """actions: [(tick, 'cmd; cmd')]. poll=(from, to, step) adds `exec cs2a_poll` ticks for live commands via g.py."""
    acts = [(1, None)] + sorted(list(actions) + ([(t, "exec cs2a_poll") for t in range(*poll)] if poll else []), key=lambda a: a[0])
    out = ["demoactions", "{"]
    for i, (tick, cmd) in enumerate(acts, 1):
        assert cmd is None or '"' not in cmd, cmd
        out += ['\t"%d"' % i, "\t{"]
        if cmd is None:
            out += ['\t\tfactory "SkipAhead"', '\t\tname "skip"', '\t\tstarttick "1"', '\t\tskiptotick "%d"' % skip_to]
        else:
            out += ['\t\tfactory "PlayCommands"', '\t\tname "c%d"' % i, '\t\tstarttick "%d"' % tick, '\t\tcommands "%s"' % cmd]
        out += ["\t}"]
    out += ["}"]
    with open(os.path.join(G, demo + ".vdm"), "w") as f: f.write("\n".join(out) + "\n")
    return len(acts)
def write_start(extra=""):
    with open(os.path.join(G, "cfg", "cs2a_start.cfg"), "w") as f: f.write(extra + "\nplaydemo %s\n" % DEMO)
if __name__ == "__main__":
    n = names(); print(n)
    assert n.get(18), "hero name missing"
    k = write_vdm(75400, [(75420, "spec_mode 4; spec_player %s; echo CS2A_AT_75420" % n[18])], poll=(75440, 107000, 16))
    write_start("echo CS2A_START\nhelp startmovie\nfind spec_player\nfind demo_gototick\nfind spec_show_xray\nfind fog_override\nfind mat_fullbright\nfind r_drawothermodels\nfind mat_wireframe\nfind host_framerate\nfind spec_goto\nfind mat_luxels\nfind cl_draw_only_deathnotices\nfind mat_drawflat\nfind r_drawworld")
    print("actions", k)
