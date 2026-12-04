#!/usr/bin/env python3
"""Film clips from the replay, one look per playback. Usage: film.py <pass> ... (passes: b = plain colour + sound, e = wire players + HUD radar)."""
import os, sys, time, glob, shutil, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import job
G, DEMO = job.G, job.DEMO
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "film")
PRE = 16  # ticks filmed before the clip start, trimmed in the edit
# name: (start tick, ticks, spectated uid)
CLIPS = {"w2s1": (21562, 256, 18), "s4": (34340, 128, 22), "w1": (75640, 128, 18), "s2": (75800, 128, 18), "s3": (76170, 128, 18), "s5": (9222, 128, 18), "s6": (45490, 128, 15), "s7": (86108, 128, 15), "k1": (3346, 160, 18), "k2": (15525, 160, 16), "k3": (24736, 160, 24), "k4": (37487, 160, 18), "k5": (48428, 160, 23), "k6": (52081, 160, 17), "k7": (53307, 160, 17), "k8": (64399, 160, 23), "k9": (84091, 160, 23), "k10": (96356, 160, 17), "k11": (103024, 160, 17), "k12": (106910, 160, 15),
         "h3": (9282, 208, 15), "p1": (20075, 256, 18), "j3": (23152, 160, 16), "h1": (34288, 240, 24), "df": (34727, 192, 24), "h2": (37328, 208, 17), "h5": (53851, 208, 18), "j1": (58109, 160, 18), "z1": (75710, 416, 15), "n1": (77316, 224, 18), "h6": (81432, 208, 17), "p2": (94724, 256, 24), "n2": (97472, 160, 17), "j2": (105434, 160, 18), "h4": (106822, 208, 15)}
PASS = {"b": ("cl_drawhud 0; r_drawothermodels 1; r_drawviewmodel 1; mat_wireframe 0; spec_show_xray 0", "jpg wav jpeg_quality 95", ["w2s1", "s4", "w1", "s2", "s3"]),
        "c": ("cl_drawhud 0; r_drawothermodels 1; r_drawviewmodel 1; mat_wireframe 0; spec_show_xray 0", "jpg wav jpeg_quality 95", ["s5", "s6", "s7"]),
        "d": ("cl_drawhud 0; r_drawothermodels 1; r_drawviewmodel 1; mat_wireframe 0; spec_show_xray 0", "jpg wav jpeg_quality 95", ["k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8", "k9", "k10", "k11", "k12"]),
        "n": ("cl_drawhud 0; r_drawothermodels 1; r_drawviewmodel 1; mat_wireframe 0; spec_show_xray 0", "jpg wav jpeg_quality 95", ["h3", "p1", "j3", "h1", "df", "h2", "h5", "j1", "z1", "n1", "h6", "p2", "n2", "j2", "h4"]),
        "m": ("cl_drawhud 0; r_drawothermodels 1; r_drawviewmodel 1; mat_wireframe 0; spec_show_xray 0", "jpg jpeg_quality 95", ["h3", "p1", "j3", "h1", "df", "h2", "h5", "j1", "z1", "n1", "h6", "p2", "n2", "j2", "h4"], 5),   # chase camera: the player seen from behind
        "e": ("cl_drawhud 0; r_drawothermodels 2; r_drawviewmodel 0; mat_wireframe 0; spec_show_xray 0", "jpg jpeg_quality 95", ["w2s1", "w1"])}
def vdm(p):
    look, fmt, names = PASS[p][:3]; mode = PASS[p][3] if len(PASS[p]) > 3 else 4; n = job.names(); acts = []; first = True; prev_end = 0
    for c in names:
        t, ln, uid = CLIPS[c]; lock = "spec_autodirector 0; spec_mode %d; spec_player_by_name %s" % (mode, n[uid])   # plain name, no quotes: the only form that locks
        if first or t - 420 > prev_end + 8: acts.append((1 if first else prev_end + 8, ("skip", t - 420)))
        first = False
        acts += [(max(t - 380, 2 if len(acts) < 2 else prev_end + 2), "sv_cheats 1; demo_timescale 1; " + look + "; " + lock), (t - 60, lock),
                 (t - PRE, "host_framerate 32; startmovie cs2a_%s%s_ %s" % (p, c, fmt)),
                 (t + ln + 16, "endmovie; host_framerate 0; echo CS2A_CLIP_%s%s" % (p, c))]
        prev_end = t + ln + 16
    acts.append((prev_end + 20, "cl_drawhud 1; r_drawothermodels 1; echo CS2A_PASS_DONE_%s" % p))
    acts += [(t, "exec cs2a_poll") for t in range(prev_end + 40, prev_end + 40 + 64 * 1500, 16)]
    out = ["demoactions", "{"]
    for i, (tick, cmd) in enumerate(sorted(acts, key=lambda a: a[0]), 1):
        out += ['\t"%d"' % i, "\t{"]
        if isinstance(cmd, tuple): out += ['\t\tfactory "SkipAhead"', '\t\tname "skip%d"' % i, '\t\tstarttick "%d"' % tick, '\t\tskiptotick "%d"' % cmd[1]]
        else: out += ['\t\tfactory "PlayCommands"', '\t\tname "c%d"' % i, '\t\tstarttick "%d"' % tick, '\t\tcommands "%s"' % cmd]
        out += ["\t}"]
    open(os.path.join(G, DEMO + ".vdm"), "w").write("\n".join(out + ["}"]) + "\n")
def log(): return open(os.path.join(G, "console.log"), errors="replace").read()
BOOT = "--boot" in sys.argv   # game sits at the main menu (no poll loop running): restart it, its map-spawn hook starts the replay
HERE = os.path.dirname(os.path.abspath(__file__))
for p in [x for x in sys.argv[1:] if x != "--boot"]:
    for f in glob.glob(os.path.join(G, "cs2a_%s*" % p)): os.remove(f)
    vdm(p)
    if BOOT: subprocess.run([os.path.join(HERE, "launch_game.sh")], capture_output=True)
    else: subprocess.run([sys.executable, os.path.join(HERE, "g.py"), "-w", "0.2", "playdemo " + DEMO], capture_output=True)
    t0 = time.time(); mark = "CS2A_PASS_DONE_%s" % p; base = 0 if BOOT else log().count(mark)
    while log().count(mark) == base:
        if time.time() - t0 > 1200: print("TIMEOUT pass", p); sys.exit(1)
        time.sleep(2)
    for f in glob.glob(os.path.join(G, "cs2a_%s*" % p)): shutil.move(f, os.path.join(OUT, os.path.basename(f)))
    for c in PASS[p][2]: print(p, c, len(glob.glob(os.path.join(OUT, "cs2a_%s%s_*.jpg" % (p, c)))), "frames, want", (CLIPS[c][1] + PRE + 16) // 2)
    import wave, array
    for f in sorted(glob.glob(os.path.join(OUT, "cs2a_%s*.[Ww][Aa][Vv]" % p))):
        w = wave.open(f); pk = max(map(abs, array.array("h", w.readframes(w.getnframes()))), default=0)
        print("wav", os.path.basename(f), "peak", pk, "" if pk > 100 else "SILENT")
        if pk <= 100: sys.exit("SILENT recording in pass %s: the game recorded no sound (check sound_device_list and snd_mute_losefocus in its console)" % p)
