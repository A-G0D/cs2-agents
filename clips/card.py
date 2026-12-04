#!/usr/bin/env python3
"""GitHub-style repo card that ends the demo video. card(bg, a) -> float32 HxWx3; a = 0..1 entrance.
Preview: card.py <background image> <out.png>"""
import os, functools, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
D = os.path.dirname(os.path.abspath(__file__))
OWNER, NAME, URL = "A-G0D", "cs2-agents", "github.com/A-G0D/cs2-agents"
DESC = ["Team-strategy bots for Counter-Strike on Dust2: a Rust simulator",
        "fit to pro matches, Nash round plans, per-player intent models."]
LANGS = [("Rust", 0.70, (222, 165, 132)), ("Python", 0.29, (53, 114, 165)), ("C#", 0.01, (23, 134, 0))]   # measured byte share of the repo; GitHub's language colours
INK, MUTE, DIM, LINE, PANEL = (230, 237, 243), (139, 148, 158), (110, 118, 129), (48, 54, 61), (13, 17, 23)     # GitHub dark palette
def sf(size, wt):
    f = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", size); f.set_variation_by_axes([100, min(96, max(17, size)), 400, wt]); return f
@functools.lru_cache(None)
def layer(W, H):
    S = 2                                                                  # draw at 2x, downsample for clean edges
    cw, ch = 880 * S, 360 * S; im = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    x0, y0 = (W * S - cw) // 2, (H * S - ch) // 2 - 16 * S
    d.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], 12 * S, fill=PANEL + (255,), outline=LINE + (255,), width=S)
    px, py = x0 + 44 * S, y0 + 44 * S
    fo, fn = sf(46 * S, 400), sf(46 * S, 700)
    d.text((px, py), OWNER + "/", font=fo, fill=MUTE); d.text((px + d.textlength(OWNER + "/", font=fo), py), NAME, font=fn, fill=INK)
    fd = sf(21 * S, 400)
    for i, l in enumerate(DESC): d.text((px, py + 84 * S + i * 31 * S), l, font=fd, fill=MUTE)
    av = Image.open(D + "/assets/avatar.png").convert("RGB").resize((112 * S, 112 * S), Image.LANCZOS); m = Image.new("L", av.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, av.size[0] - 1, av.size[1] - 1], 14 * S, fill=255)
    ax, ay = x0 + cw - 44 * S - av.size[0], y0 + 40 * S; im.paste(av, (ax, ay), m)
    d.rounded_rectangle([ax, ay, ax + av.size[0], ay + av.size[1]], 14 * S, outline=LINE + (255,), width=S)
    fl = sf(18 * S, 500); lx, ly = px, y0 + ch - 92 * S
    for n, p, c in LANGS:
        pc = "%d%%" % round(p * 100); w = d.textlength(n + " ", font=fl)
        d.ellipse([lx, ly + 5 * S, lx + 14 * S, ly + 19 * S], fill=c); d.text((lx + 24 * S, ly), n, font=fl, fill=INK); d.text((lx + 24 * S + w, ly), pc, font=fl, fill=DIM)
        lx += int(24 * S + w + d.textlength(pc, font=fl) + 30 * S)
    bx, by, bw = px, y0 + ch - 44 * S, cw - 88 * S; x = bx                  # language bar
    bar = Image.new("L", im.size, 0); ImageDraw.Draw(bar).rounded_rectangle([bx, by, bx + bw, by + 10 * S], 5 * S, fill=255)
    seg = Image.new("RGBA", im.size, (0, 0, 0, 0)); ds = ImageDraw.Draw(seg)
    for i, (n, p, c) in enumerate(LANGS):
        last = i == len(LANGS) - 1; e = bx + bw if last else x + int(bw * p); ds.rectangle([x, by, e - (0 if last else 3 * S), by + 10 * S], fill=c + (255,)); x = e
    im.paste(seg, (0, 0), Image.composite(bar, Image.new("L", im.size, 0), seg.split()[3]))
    fu = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 22 * S, index=0); w = d.textlength(URL, font=fu)
    d.text(((W * S - w) / 2, y0 + ch + 34 * S), URL, font=fu, fill=INK)
    return np.asarray(im.resize((W, H), Image.LANCZOS)).astype(np.float32)
def card(bg, a):
    H, W = bg.shape[:2]
    back = np.asarray(Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(6 * a))).astype(np.float32) * (1 - 0.82 * a)
    dy = int(round((1 - a) * 28)); k = np.roll(layer(W, H), dy, axis=0); k[:dy] = 0
    al = k[..., 3:4] / 255 * a
    return back * (1 - al) + k[..., :3] * al
if __name__ == "__main__":
    import sys
    bg = np.asarray(Image.open(sys.argv[1]).convert("RGB").resize((1280, 720))).astype(np.float32)
    Image.fromarray(card(bg, 1.0).astype(np.uint8)).save(sys.argv[2])
