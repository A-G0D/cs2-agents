#!/usr/bin/env python3
"""Cut the filmed clips into the demo video: wire standoff -> wire fades to colour -> fights and quiet moments (hiding, planting, running) -> repo card.
Usage: edit2.py [out.mp4] [--sheet sheet.jpg]   (numpy + PIL frames piped to ffmpeg; game sound from the filmed passes, music under it)"""
import os, sys, glob, json, subprocess, wave
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from card import card
from PIL import Image, ImageDraw, ImageFont, ImageFilter
F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "film"); W, H, FPS, PRE = 1280, 720, 32, 8
RADAR = (6, 43, 193, 230)  # radar box in the HUD pass (x0, y0, x1, y1)
ev = [e for e in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "gotv_ev.json")))["events"] if e["event"] == "player_death"]
P = {u: "P%d" % i for i, u in enumerate(sorted({e[k] for e in ev for k in ("userid", "attacker") if e.get(k)}))}
font = lambda s: ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", s, index=1)
def frame(p, clip, j):
    fs = sorted(glob.glob("%s/cs2a_%s%s_*.jpg" % (F, p, clip))); return np.asarray(Image.open(fs[min(j + PRE, len(fs) - 1)]).convert("RGB")).astype(np.float32)
def edges(x):
    g = np.asarray(Image.fromarray(x.astype(np.uint8)).convert("L").filter(ImageFilter.GaussianBlur(1))).astype(np.float32)
    gx = np.zeros_like(g); gy = np.zeros_like(g); gx[:, 1:-1] = g[:, 2:] - g[:, :-2]; gy[1:-1] = g[2:] - g[:-2]
    return np.clip((np.hypot(gx, gy) - 9) / 36, 0, 1)
def glow(m, r): return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r))).astype(np.float32) / 255
def wire(b, e, hud):
    """b = colour frame, e = same tick with players drawn as wire through walls + HUD. Returns the wireframe look."""
    m = edges(b); o = np.zeros((H, W, 3), np.float32)
    o[..., 1] = 255 * np.clip(m + 0.5 * glow(m, 6), 0, 1); o[..., 2] = 105 * m; o[..., 0] = 20 * m
    r, g, bl = e[..., 0], e[..., 1], e[..., 2]
    k = np.clip((np.minimum(g, bl) - r - 70) / 60, 0, 1) * (g > 170)
    kg = np.clip(k + 0.9 * glow(k, 5) + 0.6 * glow(k, 14), 0, 1)[..., None]
    o = o * (1 - 0.85 * kg) + kg * np.array([255, 120, 30], np.float32) + (k[..., None] ** 2) * 90
    rad = Image.fromarray(hud[RADAR[1]:RADAR[3], RADAR[0]:RADAR[2]].astype(np.uint8)).resize((264, 264), Image.LANCZOS)
    ra = np.asarray(rad).astype(np.float32); lum = ra.mean(-1, keepdims=True); sat = ra.max(-1, keepdims=True) - ra.min(-1, keepdims=True)
    ra = np.where(sat > 70, ra, lum * np.array([0.15, 0.75, 0.35]))   # map goes green, player dots keep their colour
    o[H - 264 - 28:H - 28, 28:292] = ra
    return np.clip(o, 0, 255)
def punch(x, z):
    if z <= 1.001: return x
    cw, ch = int(W / z), int(H / z); im = Image.fromarray(x.astype(np.uint8)).crop(((W - cw) // 2, (H - ch) // 2, (W + cw) // 2, (H + ch) // 2))
    return np.asarray(im.resize((W, H), Image.BILINEAR)).astype(np.float32)
def tag(x, text, a):
    im = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im, "RGBA"); f = font(30)
    w = d.textlength(text, font=f); x0 = (W - w) / 2
    d.rectangle((x0 - 18, 596, x0 + w + 18, 646), fill=(0, 0, 0, int(170 * a))); d.text((x0, 603), text, font=f, fill=(255, 255, 255, int(255 * a)))
    d.rectangle((x0 - 18, 596, x0 - 12, 646), fill=(255, 120, 30, int(255 * a)))
    return np.asarray(im).astype(np.float32)
def shoot(p, clip, start, j):
    """Colour frame j of a clip from film pass p: zoom punch + flash + tag on each kill (start = tick of frame 0)."""
    x = frame(p, clip, j); z = 1.0; fl = 0.0; t = None
    for e in ev:
        kj = (e["tick"] - start) // 2
        if 0 <= j - kj < 26 and e.get("attacker") and e["attacker"] != e["userid"]:
            d = j - kj; z = max(z, 1 + 0.10 * np.exp(-d / 5.0)); fl = max(fl, 0.35 * np.exp(-d / 1.5))
            t = ("%s  >  %s%s" % (P[e["attacker"]], P[e["userid"]], "   HEADSHOT" if e.get("headshot") else ""), min(1.0, (26 - d) / 6))
    x = punch(x, z); x = x + (255 - x) * fl
    return tag(x, *t) if t else x
def smooth(v): v = min(1.0, max(0.0, v)); return v * v * (3 - 2 * v)
def w2(j):
    b = frame("b", "w2s1", j); a = smooth((j - 48) / 36.0); wf = wire(b, frame("e", "w2s1", j), frame("r", "w2s1", j))
    q = int(1 + 14 * (1 - a) ** 2); px = b if q == 1 else np.asarray(Image.fromarray(b.astype(np.uint8)).resize((W // q, H // q), Image.BILINEAR).resize((W, H), Image.NEAREST)).astype(np.float32)
    grey = px.mean(-1, keepdims=True); px = grey + (px - grey) * a   # colour returns with the detail
    return np.clip(px * a + wf * (1 - a) ** 0.6, 0, 255)
K = [3418, 15597, 24808, 37559, 48500, 52153, 53379, 64471, 84163, 96428, 103096, 106982]   # kill ticks of film.py clips k1..k12 (each clip starts 72 ticks earlier, so the kill is clip frame 36)
MUSIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets/music/determined_pursuit_cut.flac"); MUSIC_AT = 0.0   # CC0, see assets/music/CREDITS.txt. The file starts at the loop's loud section; one beat is 12 frames, so every segment is a multiple of 12
def fight(p, clip, start, j0, n): return (n, j0, lambda j: shoot(p, clip, start, j), p, clip)
def k(i, j0, n): return fight("d", "k%d" % i, K[i - 1] - 72, j0, n)
def scene(clip, j0, n): return (n, j0, lambda j: frame("m", clip, j), "n", clip)   # seen from behind the player (film pass m); sound from the same ticks in pass n
# (frames, first clip frame, fn(clip frame), film pass of the sound, clip). Fights run about 1.1 to 1.5 s; between them, moments with no kill.
SEG = [(24, 24, lambda j: wire(frame("b", "w1", j), frame("e", "w1", j), frame("r", "w1", j)), "b", "w1"), (48, 40, w2, "b", "w2s1"),
       fight("b", "w2s1", 21562, 88, 36), scene("j1", 24, 48), k(5, 16, 36), k(8, 4, 48), scene("h5", 30, 48), fight("b", "s4", 34340, 2, 36), scene("p2", 30, 48),
       k(9, 16, 36), scene("h3", 28, 48), k(12, 6, 48), scene("n2", 14, 48), k(4, 14, 36), scene("h4", 56, 48), fight("b", "s2", 75800, 24, 36),
       (108, 0, lambda j: card(frame("b", "s2", 60 + j), smooth(j / 10)), None, None)]
GAIN = {"d": 10, "n": 10}   # passes d and n were filmed at game volume 0.1 (it plays in the room while filming); pass b at 1.0
def wav(p, c): return [f for f in glob.glob("%s/cs2a_%s%s_*" % (F, p, c)) if f.lower().endswith(".wav")][0]
def seg_db(p, c, j0, fr):
    """Loudness (dB RMS) of the part of a clip's recording that a segment uses."""
    w = wave.open(wav(p, c)); sr = w.getframerate(); w.setpos(min(w.getnframes(), int((j0 + PRE) / FPS * sr)))
    x = np.frombuffer(w.readframes(int(fr / FPS * sr)), dtype=np.int16).astype(np.float32)
    return 20 * np.log10(GAIN.get(p, 1) * np.sqrt((x ** 2).mean()) / 32768 + 1e-9) if len(x) else -180.0
def music_gain(t0, t1, T, loud=0.9, bed=0.22):
    """ffmpeg volume expression: fade in, full through the opener (ends t0), a low bed under the game sound, silent by the card (t1)."""
    return "%g*(%g+%g*(1-clip((t-%.3f)/0.75,0,1)))*clip(t/0.4,0,1)*clip((%.3f-t)/0.4,0,1)" % (loud, bed, 1 - bed, t0 - 0.25, t1)
def times(): n = sum(x[0] for x in SEG); return sum(x[0] for x in SEG[:2]) / FPS, (n - SEG[-1][0]) / FPS, n / FPS   # opener end, card start, total (s)
def main():
    out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "demo.mp4")
    sheet = sys.argv[sys.argv.index("--sheet") + 1] if "--sheet" in sys.argv else None
    os.makedirs(os.path.dirname(out), exist_ok=True); tiles = []; n = 0
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-"]
    filt = []; k = 0; t0, t1, T = times()
    for fr, j0, fn, p, c in SEG:                      # a silent recording once reached a finished cut: stop before rendering
        if c:
            db = seg_db(p, c, j0, fr); print("sound %s%s %.1f dB" % (p, c, db))
            if db < -50: sys.exit("silent segment %s%s" % (p, c))
    for fr, j0, fn, p, c in SEG:
        if c: cmd += ["-ss", "%.3f" % ((j0 + PRE) / FPS), "-t", "%.3f" % (fr / FPS), "-i", wav(p, c)]; k += 1; filt.append("[%d:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=%d,afade=t=in:d=0.02,afade=t=out:st=%.3f:d=0.03[a%d]" % (k, GAIN.get(p, 1), fr / FPS - 0.03, k))
    filt.append("".join("[a%d]" % i for i in range(1, k + 1)) + "concat=n=%d:v=0:a=1,apad=pad_dur=%.3f,loudnorm=I=-16:TP=-1.5,aresample=44100[g]" % (k, SEG[-1][0] / FPS))
    cmd += ["-ss", "%.3f" % MUSIC_AT, "-t", "%.3f" % T, "-i", MUSIC]
    filt.append("[%d:a]aformat=sample_rates=44100:channel_layouts=stereo,volume='%s':eval=frame[m];[g][m]amix=inputs=2:normalize=0,volume=1.41,alimiter=limit=0.9[a]" % (k + 1, music_gain(t0, t1, T)))
    cmd += ["-filter_complex", ";".join(filt), "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "2", "-c:a", "aac", "-b:a", "192k", "-shortest", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr, j0, fn, pp, c in SEG:
        for j in range(fr):
            x = np.clip(fn(j0 + j), 0, 255).astype(np.uint8); p.stdin.write(x.tobytes())
            if sheet and n % 4 == 0: tiles.append(Image.fromarray(x).resize((320, 180)))   # 8 fps sheet
            n += 1
    p.stdin.close(); rc = p.wait(); print("frames", n, "ffmpeg rc", rc)
    if sheet:
        cols = 8; sh = Image.new("RGB", (cols * 320, -(-len(tiles) // cols) * 180))
        for i, t in enumerate(tiles): sh.paste(t, ((i % cols) * 320, (i // cols) * 180))
        sh.save(sheet, quality=85)
    sys.exit(rc)
if __name__ == "__main__": main()
