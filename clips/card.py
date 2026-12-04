#!/usr/bin/env python3
"""GitHub-style repo card (its top part, large) that ends the demo video. card(bg, a) -> float32 HxWx3; a = 0..1 entrance.
Preview: card.py <background image> <out.png>"""
import os, functools, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
D = os.path.dirname(os.path.abspath(__file__))
OWNER, NAME = "A-G0D", "cs2-agents"
DESC = "Team-strategy bots for Counter-Strike on Dust2: a Rust simulator fit to pro matches, Nash round plans, per-player intent models."
INK, MUTE, LINE, PANEL = (230, 237, 243), (139, 148, 158), (48, 54, 61), (13, 17, 23)     # GitHub dark palette
def sf(size, wt):
    f = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", size); f.set_variation_by_axes([100, min(96, max(17, size)), 400, wt]); return f
@functools.lru_cache(None)
def layer(W, H):
    """The top of the repo card, large: owner/name, description, avatar."""
    S = 2                                                                  # draw at 2x, downsample for clean edges
    cw, pad, avs = 1120 * S, 60 * S, 156 * S; fo, fn, fd = sf(66 * S, 400), sf(66 * S, 700), sf(29 * S, 400)
    d = ImageDraw.Draw(Image.new("RGBA", (8, 8))); lines = [""]
    for w in DESC.split():                                                 # wrap the description beside the avatar
        t = (lines[-1] + " " + w).strip()
        if d.textlength(t, font=fd) <= cw - 2 * pad - avs - 48 * S: lines[-1] = t
        else: lines.append(w)
    ch = pad + 96 * S + 30 * S + len(lines) * 42 * S + pad - 8 * S
    im = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im); x0, y0 = (W * S - cw) // 2, (H * S - ch) // 2
    d.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], 14 * S, fill=PANEL + (255,), outline=LINE + (255,), width=S)
    px, py = x0 + pad, y0 + pad - 10 * S
    d.text((px, py), OWNER + "/", font=fo, fill=MUTE); d.text((px + d.textlength(OWNER + "/", font=fo), py), NAME, font=fn, fill=INK)
    for i, l in enumerate(lines): d.text((px, py + 126 * S + i * 42 * S), l, font=fd, fill=MUTE)
    av = Image.open(D + "/assets/avatar.png").convert("RGB").resize((avs, avs), Image.LANCZOS); m = Image.new("L", av.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, avs - 1, avs - 1], 18 * S, fill=255)
    ax, ay = x0 + cw - pad - avs, y0 + pad; im.paste(av, (ax, ay), m)
    d.rounded_rectangle([ax, ay, ax + avs, ay + avs], 18 * S, outline=LINE + (255,), width=S)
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
