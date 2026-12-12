// Tactical board renderer: static terrain layer (cached) + live dynamic layer (canvas 2D, no deps).
const C = { T: '#e8a33d', CT: '#5aa9e6', danger: '#e5533c', paper: '#e9e6da', bg: '#12171a' };
const RGB = { T: '232,163,61', CT: '90,169,230' };
const TAU = Math.PI * 2;
const FONT = 'ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const lerp = (a, b, t) => a + (b - a) * t;
const easeOut = t => 1 - (1 - t) * (1 - t);
const arcDiff = (a, b) => { let d = (b - a) % TAU; if (d > Math.PI) d -= TAU; else if (d < -Math.PI) d += TAU; return d; };
const teamCol = i => (i < 5 ? C.T : C.CT);
const rgba = (i, al) => `rgba(${i < 5 ? RGB.T : RGB.CT},${al})`;
const prettyPlace = s => String(s).replace(/([a-z])([A-Z])/g, '$1 $2')
  .replace(/\b(Top|Back|Side|End|Bottom|Left|Right|Front|Out|Inside|Middle)of\b/g, '$1 of');

// Marching squares on a W*H lattice; emit(p,q) with p=[x,y,edgeKey].
const SEG = [null, [3, 0], [0, 1], [3, 1], [1, 2], [3, 0, 1, 2], [0, 2], [3, 2], [3, 2], [0, 2], [0, 1, 3, 2], [1, 2], [3, 1], [0, 1], [3, 0]];
function march(f, W, H, iso, emit) {
  for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) {
    const a = f[y * W + x], b = f[y * W + x + 1], c = f[(y + 1) * W + x + 1], d = f[(y + 1) * W + x];
    const idx = (a >= iso ? 1 : 0) | (b >= iso ? 2 : 0) | (c >= iso ? 4 : 0) | (d >= iso ? 8 : 0);
    const s = SEG[idx];
    if (!s) continue;
    const pt = e => {
      if (e === 0) return [x + (iso - a) / (b - a), y, 2 * (y * W + x)];
      if (e === 1) return [x + 1, y + (iso - b) / (c - b), 2 * (y * W + x + 1) + 1];
      if (e === 2) return [x + (iso - d) / (c - d), y + 1, 2 * ((y + 1) * W + x)];
      return [x, y + (iso - a) / (d - a), 2 * (y * W + x) + 1];
    };
    for (let k = 0; k < s.length; k += 2) emit(pt(s[k]), pt(s[k + 1]));
  }
}
// Chain marching-squares segments into closed loops (lattice coords).
function traceLoops(f, W, H, iso) {
  const pos = new Map(), adj = new Map();
  const add = (p, q) => { if (!adj.has(p[2])) adj.set(p[2], []); adj.get(p[2]).push(q[2]); };
  march(f, W, H, iso, (p, q) => { pos.set(p[2], p); pos.set(q[2], q); add(p, q); add(q, p); });
  const seen = new Set(), out = [];
  for (const k0 of adj.keys()) {
    if (seen.has(k0)) continue;
    const L = [];
    let k = k0;
    while (k !== undefined && !seen.has(k)) {
      seen.add(k); L.push(pos.get(k));
      k = adj.get(k).find(v => !seen.has(v));
    }
    if (L.length > 2) out.push(L);
  }
  return out;
}
function spacedW(c, t, sp) {
  const a = [...t];
  return a.reduce((s, ch) => s + c.measureText(ch).width, 0) + sp * (a.length - 1);
}
function spaced(c, t, x, y, sp, halo) {
  const a = [...t], tot = spacedW(c, t, sp);
  let px = x - tot / 2;
  c.textAlign = 'left';
  for (const ch of a) {
    if (halo) c.strokeText(ch, px, y);
    c.fillText(ch, px, y);
    px += c.measureText(ch).width + sp;
  }
}

export class TacMap {
  onSelect = null;

  constructor(canvas, map) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.map = map || {};
    this.view = { vision: 'all', trails: true, paths: true, labels: true };
    this.sel = null; this.hover = null;
    this.cur = null; this.pose = null; this.from = [];
    this.t0 = 0; this.tPush = 0; this.dur = 50;
    this.tr = []; this.fx = []; this.seen = new Set(); this.deaths = new Map(); this.smokeT = new Map();
    this.bp = 0; this.lastDraw = 0;
    this.cw = 0; this.ch = 0; this.dpr = 1; this.ok = false;
    this.smokeR = this.map.smoke_r || 144;
    this.flashR = this.map.flash_r || 600;
    this.fuseMax = this.map.fuse_s || 40;
    const mq = window.matchMedia?.('(prefers-reduced-motion: reduce)');
    this.reduced = !!mq?.matches;
    mq?.addEventListener?.('change', e => { this.reduced = e.matches; });
    this.buildGeometry();
    canvas.style.display = 'block';
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    canvas.addEventListener('click', e => {
      const p = this.pick(e);
      this.onSelect?.(p);
    });
    canvas.addEventListener('pointermove', e => {
      const p = this.pick(e);
      if (p !== this.hover) { this.hover = p; canvas.style.cursor = p != null ? 'pointer' : 'default'; }
    });
    canvas.addEventListener('pointerleave', () => { this.hover = null; canvas.style.cursor = 'default'; });
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(canvas.parentElement || canvas);
    this.resize();
  }

  // ---------- geometry (once) ----------
  buildGeometry() {
    const m = this.map, w = m.w | 0, h = m.h | 0, cell = m.cell || 32, ox = m.ox || 0, oy = m.oy || 0;
    const z = m.z || [];
    this.g = { w, h, cell, ox, oy };
    this.empty = !w || !h || z.length < w * h;
    this.bb = { x0: 0, y0: 0, x1: 1000, y1: 1000 };
    this.walkLoops = []; this.siteLoops = [null, null, null]; this.siteC = [null, null, null];
    this.contours = []; this.zimg = null;
    if (this.empty) return;
    const W = w + 2, H = h + 2, N = W * H;
    const wk = new Uint8Array(N), zv = new Float32Array(N), vals = [];
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const v = z[y * w + x];
      if (v == null) continue;
      const i = (y + 1) * W + x + 1;
      wk[i] = 1; zv[i] = v; vals.push(v);
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    if (!vals.length) { this.empty = true; return; }
    this.bb = { x0: ox + x0 * cell, y0: oy + y0 * cell, x1: ox + (x1 + 1) * cell, y1: oy + (y1 + 1) * cell };
    const sorted = vals.slice().sort((a, b) => a - b);
    const lo = sorted[Math.floor(sorted.length * 0.03)];
    let hi = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.97))];
    if (hi - lo < 1e-6) hi = lo + 1;

    const toWorld = L => L.map(p => [ox + (p[0] - 0.5) * cell, oy + (p[1] - 0.5) * cell]);
    const smooth = b => {
      const o = new Float32Array(N);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const g = (xx, yy) => (xx >= 0 && yy >= 0 && xx < W && yy < H ? b[yy * W + xx] : 0);
        o[y * W + x] = (4 * g(x, y) + g(x - 1, y) + g(x + 1, y) + g(x, y - 1) + g(x, y + 1)) / 8;
      }
      return o;
    };
    this.walkLoops = traceLoops(smooth(wk), W, H, 0.5).map(toWorld);

    // sites
    for (const k of [1, 2]) {
      const b = new Uint8Array(N);
      let n = 0, sx = 0, sy = 0;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        if ((m.site?.[y * w + x] | 0) === k) { b[(y + 1) * W + x + 1] = 1; n++; sx += x; sy += y; }
      }
      if (!n) continue;
      this.siteLoops[k] = traceLoops(smooth(b), W, H, 0.5).map(toWorld);
      this.siteC[k] = [ox + (sx / n + 0.5) * cell, oy + (sy / n + 0.5) * cell];
    }

    // smoothed + dilated elevation field
    const zsm = new Float32Array(N);
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
      const i = y * W + x;
      if (!wk[i]) continue;
      let sum = 0, ws = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const j = i + dy * W + dx;
        if (wk[j]) { const wt = dx || dy ? 1 : 2; sum += zv[j] * wt; ws += wt; }
      }
      zsm[i] = sum / ws;
    }
    const has = wk.slice();
    for (let p = 0; p < 4; p++) {
      const nh = has.slice(), nz = zsm.slice();
      for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        if (has[i]) continue;
        let sum = 0, n = 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const j = i + dy * W + dx;
          if (has[j]) { sum += zsm[j]; n++; }
        }
        if (n) { nz[i] = sum / n; nh[i] = 1; }
      }
      has.set(nh); zsm.set(nz);
    }
    for (let i = 0; i < N; i++) if (!has[i]) zsm[i] = (lo + hi) / 2;

    // tint image (row 0 = top = highest y)
    const img = document.createElement('canvas');
    img.width = w; img.height = h;
    const ictx = img.getContext('2d'), id = ictx.createImageData(w, h);
    const A = [0x27, 0x31, 0x2f], B = [0x46, 0x52, 0x4a];
    for (let j = 0; j < h; j++) for (let x = 0; x < w; x++) {
      const t = clamp((zsm[((h - 1 - j) + 1) * W + x + 1] - lo) / (hi - lo), 0, 1);
      const o = (j * w + x) * 4;
      id.data[o] = lerp(A[0], B[0], t); id.data[o + 1] = lerp(A[1], B[1], t); id.data[o + 2] = lerp(A[2], B[2], t); id.data[o + 3] = 255;
    }
    ictx.putImageData(id, 0, 0);
    this.zimg = img;

    // contour lines
    for (let li = 1; li <= 6; li++) {
      const segs = [];
      march(zsm, W, H, lo + ((hi - lo) * li) / 7, (p, q) => segs.push(
        ox + (p[0] - 0.5) * cell, oy + (p[1] - 0.5) * cell, ox + (q[0] - 0.5) * cell, oy + (q[1] - 0.5) * cell));
      this.contours.push({ major: li % 3 === 0, segs: Float32Array.from(segs) });
    }
  }

  // ---------- layout ----------
  resize() {
    const par = this.canvas.parentElement || this.canvas;
    const cw = Math.floor(par.clientWidth), ch = Math.floor(par.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    if (cw < 2 || ch < 2) { this.ok = false; return; }
    if (this.ok && cw === this.cw && ch === this.ch && dpr === this.dpr) return;
    this.cw = cw; this.ch = ch; this.dpr = dpr;
    this.canvas.width = Math.round(cw * dpr);
    this.canvas.height = Math.round(ch * dpr);
    const pad = 28, bb = this.bb;
    const bw = Math.max(1, bb.x1 - bb.x0), bh = Math.max(1, bb.y1 - bb.y0);
    this.s = Math.max(0.001, Math.min((cw - 2 * pad) / bw, (ch - 2 * pad) / bh));
    this.cx = (bb.x0 + bb.x1) / 2; this.cy = (bb.y0 + bb.y1) / 2;
    this.ok = true;
    this.buildStatic();
    this.buildLabels();
  }
  X(x) { return (x - this.cx) * this.s + this.cw / 2; }
  Y(y) { return this.ch / 2 - (y - this.cy) * this.s; }

  mkLayer(prev) {
    const cv = prev || document.createElement('canvas');
    cv.width = this.canvas.width; cv.height = this.canvas.height;
    const c = cv.getContext('2d');
    c.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    return [cv, c];
  }
  pathOf(loops) {
    const p = new Path2D();
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (const L of loops) {
      L.forEach((q, i) => {
        const x = this.X(q[0]), y = this.Y(q[1]);
        if (i) p.lineTo(x, y); else p.moveTo(x, y);
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      });
      p.closePath();
    }
    return { p, x0, y0, x1, y1 };
  }

  buildStatic() {
    const [cv, c] = this.mkLayer(this.stat);
    this.stat = cv;
    const { cw, ch, s, dpr } = this, { cell, ox, oy, w, h } = this.g;
    c.fillStyle = C.bg; c.fillRect(0, 0, cw, ch);
    // fine grid
    const gs = Math.max(cell * 4 * s, 12);
    c.strokeStyle = 'rgba(233,230,218,.04)'; c.lineWidth = 1; c.beginPath();
    for (let x = ((this.X(ox) % gs) + gs) % gs; x < cw; x += gs) { c.moveTo(Math.round(x) + 0.5, 0); c.lineTo(Math.round(x) + 0.5, ch); }
    for (let y = ((this.Y(oy) % gs) + gs) % gs; y < ch; y += gs) { c.moveTo(0, Math.round(y) + 0.5); c.lineTo(cw, Math.round(y) + 0.5); }
    c.stroke();
    if (this.empty) return;

    const floor = this.pathOf(this.walkLoops).p;
    // drop shadow
    c.save();
    c.shadowColor = 'rgba(0,0,0,.65)'; c.shadowBlur = 22 * dpr; c.shadowOffsetY = 5 * dpr;
    c.fillStyle = '#0b0f10'; c.fill(floor, 'evenodd');
    c.restore();

    c.save();
    c.clip(floor, 'evenodd');
    c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
    c.drawImage(this.zimg, this.X(ox), this.Y(oy + h * cell), w * cell * s, h * cell * s);

    // spawn zones
    for (const [pts, key] of [[this.map.spawn_t, 'T'], [this.map.spawn_ct, 'CT']]) {
      if (!pts?.length) continue;
      const mx = pts.reduce((a, p) => a + p[0], 0) / pts.length, my = pts.reduce((a, p) => a + p[1], 0) / pts.length;
      const r = Math.max(...pts.map(p => Math.hypot(p[0] - mx, p[1] - my))) * s + 34;
      const g = c.createRadialGradient(this.X(mx), this.Y(my), 0, this.X(mx), this.Y(my), r);
      g.addColorStop(0, `rgba(${RGB[key]},.16)`); g.addColorStop(1, `rgba(${RGB[key]},0)`);
      c.fillStyle = g; c.fillRect(this.X(mx) - r, this.Y(my) - r, r * 2, r * 2);
      c.fillStyle = `rgba(${RGB[key]},.45)`;
      for (const p of pts) { c.beginPath(); c.arc(this.X(p[0]), this.Y(p[1]), 1.6, 0, TAU); c.fill(); }
    }

    // bombsite hatching
    for (const k of [1, 2]) {
      if (!this.siteLoops[k]) continue;
      const sp = this.pathOf(this.siteLoops[k]);
      c.save();
      c.clip(sp.p, 'evenodd');
      c.fillStyle = 'rgba(229,83,60,.08)'; c.fillRect(sp.x0, sp.y0, sp.x1 - sp.x0, sp.y1 - sp.y0);
      c.strokeStyle = 'rgba(233,170,130,.17)'; c.lineWidth = 1; c.beginPath();
      const hh = sp.y1 - sp.y0;
      for (let d = sp.x0 - hh; d < sp.x1; d += 6) { c.moveTo(d, sp.y1); c.lineTo(d + hh, sp.y0); }
      c.stroke();
      c.restore();
      c.save(); c.setLineDash([4, 3]); c.strokeStyle = 'rgba(233,170,130,.38)'; c.lineWidth = 1; c.stroke(sp.p); c.restore();
    }

    // inner shadow
    c.lineJoin = 'round';
    c.strokeStyle = 'rgba(5,8,8,.30)'; c.lineWidth = 9; c.stroke(floor);
    c.strokeStyle = 'rgba(5,8,8,.35)'; c.lineWidth = 3.5; c.stroke(floor);

    // contours
    for (const k of this.contours) {
      c.strokeStyle = k.major ? 'rgba(233,230,218,.15)' : 'rgba(233,230,218,.07)';
      c.lineWidth = k.major ? 0.8 : 0.6;
      c.beginPath();
      for (let i = 0; i < k.segs.length; i += 4) {
        c.moveTo(this.X(k.segs[i]), this.Y(k.segs[i + 1]));
        c.lineTo(this.X(k.segs[i + 2]), this.Y(k.segs[i + 3]));
      }
      c.stroke();
    }
    c.restore();

    // site letters
    c.textAlign = 'center'; c.textBaseline = 'middle';
    c.font = `700 ${Math.max(28, 260 * s)}px Georgia, "Times New Roman", serif`;
    c.fillStyle = 'rgba(233,230,218,.09)';
    if (this.siteC[1]) c.fillText('A', this.X(this.siteC[1][0]), this.Y(this.siteC[1][1]));
    if (this.siteC[2]) c.fillText('B', this.X(this.siteC[2][0]), this.Y(this.siteC[2][1]));

    // crisp edge
    c.lineJoin = 'round';
    c.strokeStyle = 'rgba(139,154,140,.7)'; c.lineWidth = 1.3; c.stroke(floor);
  }

  buildLabels() {
    const [cv, c] = this.mkLayer(this.lab);
    this.lab = cv;
    if (this.empty) return;
    c.font = `600 8.5px ${FONT}`; c.textBaseline = 'middle';
    c.lineJoin = 'round'; c.lineWidth = 3; c.strokeStyle = 'rgba(10,14,15,.65)';
    const sp = 1.4, placed = [], OFFS = [0, -12, 12, -24, 24];
    const put = (txt, x, y, fill) => {
      const wd = spacedW(c, txt, sp) + 4;
      for (const dy of OFFS) {
        const rx = x - wd / 2, ry = y + dy - 6;
        if (placed.some(r => rx < r[0] + r[2] && rx + wd > r[0] && ry < r[1] + r[3] && ry + 12 > r[1])) continue;
        placed.push([rx, ry, wd, 12]);
        c.fillStyle = fill;
        spaced(c, txt, x, y + dy, sp, true);
        return;
      }
    };
    const m = this.map;
    for (const [pts, txt, key] of [[m.spawn_t, 'T SPAWN', 'T'], [m.spawn_ct, 'CT SPAWN', 'CT']]) {
      if (!pts?.length) continue;
      const mx = pts.reduce((a, p) => a + p[0], 0) / pts.length, my = pts.reduce((a, p) => a + p[1], 0) / pts.length;
      put(txt, this.X(mx), this.Y(my), `rgba(${RGB[key]},.6)`);
    }
    (m.places || []).forEach((name, i) => {
      const cen = m.cen?.[i];
      if (!cen || /^Bombsite[AB]$/i.test(name)) return;
      put(prettyPlace(name).toUpperCase(), this.X(cen[0]), this.Y(cen[1]), 'rgba(233,230,218,.4)');
    });
  }

  // ---------- public API ----------
  setView(v) {
    if (!v) return;
    for (const k of ['vision', 'trails', 'paths', 'labels']) if (v[k] !== undefined) this.view[k] = v[k];
  }
  select(i) { this.sel = i == null ? null : i; }

  push(f, now) {
    if (!f || !Array.isArray(f.p)) return;
    const c = this.cur, P = f.p;
    const reset = !c || f.g !== c.g || f.r !== c.r || f.tick < c.tick;
    if (reset) {
      this.tr = Array.from({ length: 10 }, () => []);
      this.fx = []; this.seen = new Set(); this.deaths = new Map(); this.smokeT = new Map();
      this.pose = null; this.dur = 50;
    } else {
      this.dur = clamp(now - this.tPush, 16, 420);
    }
    const pose = reset ? null : this.pose;
    this.from = P.map((q, i) => { const a = pose?.[i]; return a && Math.hypot(a.x - q.x, a.y - q.y) <= 200 ? a : q; });
    this.t0 = now; this.tPush = now; this.cur = f;

    // trails
    P.forEach((q, i) => {
      const t = this.tr[i];
      if (!t || !q.al) return;
      const l = t[t.length - 1];
      if (l && Math.hypot(l.x - q.x, l.y - q.y) > 200) t.length = 0;
      const l2 = t[t.length - 1];
      if (!l2 || f.tick > l2.t) t.push({ x: q.x, y: q.y, t: f.tick, w: !!q.walk });
      while (t.length && t[0].t < f.tick - 96) t.shift();
    });

    // smokes: remember first-seen wall time for grow-in
    const ns = new Map();
    for (const s of f.smokes || []) {
      const k = s[0] + ',' + s[1];
      ns.set(k, this.smokeT.get(k) ?? (reset ? now - 1e4 : now));
    }
    this.smokeT = ns;

    // events
    for (const e of f.ev || []) {
      const id = e.id ?? `${e.k}:${e.t}:${e.a}:${e.x}`;
      if (this.seen.has(id)) continue;
      this.seen.add(id);
      if (e.k === 'kill') this.deaths.set(e.b, { x: e.bx, y: e.by });
      if (e.t != null && e.t < f.tick - 24) continue;
      const dur = { kill: 900, flash: 500, plant: 1000, explode: 1300, contact: 1800 }[e.k];
      if (dur) this.fx.push({ k: e.k, t0: now, dur, e });
    }
  }

  vis(i) { const v = this.view.vision; return v === 'all' || (v === 't' ? i < 5 : i >= 5); }

  pick(ev) {
    const f = this.cur;
    if (!f || !this.pose) return null;
    const r = this.canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left, my = ev.clientY - r.top;
    let best = null, bd = 18 * 18;
    this.pose.forEach((q, i) => {
      if (!f.p[i]?.al || !this.vis(i)) return;
      const d = (this.X(q.x) - mx) ** 2 + (this.Y(q.y) - my) ** 2;
      if (d <= bd) { bd = d; best = i; }
    });
    return best;
  }

  // ---------- drawing ----------
  tag(t, x, y, size, wt, al) {
    const c = this.ctx;
    c.font = `${wt} ${size}px ${FONT}`; c.textAlign = 'center'; c.textBaseline = 'middle';
    c.lineWidth = 3; c.lineJoin = 'round';
    c.strokeStyle = `rgba(12,16,17,${0.8 * al})`; c.strokeText(t, x, y);
    c.fillStyle = `rgba(233,230,218,${al})`; c.fillText(t, x, y);
  }
  shape(i, x, y, R) {
    const c = this.ctx;
    c.beginPath();
    if (i < 5) { const r = R * 1.3; c.moveTo(x, y - r); c.lineTo(x + r, y); c.lineTo(x, y + r); c.lineTo(x - r, y); c.closePath(); }
    else c.arc(x, y, R, 0, TAU);
  }

  draw(now) {
    if (!this.ok) { this.resize(); if (!this.ok) return; }
    const c = this.ctx, { dpr, cw, ch } = this;
    const dt = this.lastDraw ? Math.min(100, now - this.lastDraw) : 16;
    this.lastDraw = now;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (this.stat) c.drawImage(this.stat, 0, 0);
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (this.view.labels && this.lab) c.drawImage(this.lab, 0, 0, cw, ch);
    const f = this.cur;
    if (!f || !Array.isArray(f.p)) return;
    const P = f.p, s = this.s, R = 10, v = this.view.vision, reduced = this.reduced;
    const X = x => this.X(x), Y = y => this.Y(y);

    // interpolated pose
    const k = f.paused ? 1 : clamp((now - this.t0) / this.dur, 0, 1);
    const pose = (this.pose = P.map((q, i) => {
      const a = this.from[i] || q;
      return { x: lerp(a.x, q.x, k), y: lerp(a.y, q.y, k), f: (a.f || 0) + arcDiff(a.f || 0, q.f || 0) * k };
    }));

    // paths
    if (this.view.paths) {
      c.lineCap = 'round';
      for (let i = 0; i < 10; i++) {
        const q = P[i];
        if (!q.al || !this.vis(i)) continue;
        const pts = [[pose[i].x, pose[i].y], ...(q.path || [])];
        const last = pts[pts.length - 1];
        if (q.goal && Math.hypot(q.goal[0] - last[0], q.goal[1] - last[1]) > 1) pts.push(q.goal);
        if (pts.length < 2) continue;
        const strong = i === this.sel;
        c.strokeStyle = rgba(i, strong ? 0.9 : 0.24); c.lineWidth = strong ? 1.8 : 1;
        c.setLineDash([1, 4.5]);
        c.beginPath();
        pts.forEach((p, j) => (j ? c.lineTo(X(p[0]), Y(p[1])) : c.moveTo(X(p[0]), Y(p[1]))));
        c.stroke();
        c.setLineDash([]);
        const g = pts[pts.length - 1], gx = X(g[0]), gy = Y(g[1]);
        c.strokeStyle = rgba(i, strong ? 0.95 : 0.35); c.lineWidth = strong ? 1.6 : 1;
        c.beginPath(); c.moveTo(gx - 3, gy - 3); c.lineTo(gx + 3, gy + 3); c.moveTo(gx + 3, gy - 3); c.lineTo(gx - 3, gy + 3); c.stroke();
      }
    }

    // trails
    if (this.view.trails) {
      c.lineWidth = 1.6; c.lineCap = 'round';
      for (let i = 0; i < 10; i++) {
        const t = this.tr[i];
        if (!t?.length || !this.vis(i)) continue;
        const sel = i === this.sel;
        let px = t[0].x, py = t[0].y, dash = null;
        for (let j = 1; j <= t.length; j++) {
          const p = j < t.length ? t[j] : P[i].al ? { x: pose[i].x, y: pose[i].y, t: f.tick, w: t[t.length - 1].w } : null;
          if (!p) break;
          const al = (1 - (f.tick - p.t) / 96) * (sel ? 0.85 : 0.5);
          if (al > 0.02 && Math.hypot(p.x - px, p.y - py) <= 200) {
            if (p.w !== dash) { c.setLineDash(p.w ? [3, 3] : []); dash = p.w; }
            c.strokeStyle = rgba(i, al);
            c.beginPath(); c.moveTo(X(px), Y(py)); c.lineTo(X(p.x), Y(p.y)); c.stroke();
          }
          px = p.x; py = p.y;
        }
        c.setLineDash([]);
      }
    }

    // smokes
    for (const sm of f.smokes || []) {
      const t0 = this.smokeT.get(sm[0] + ',' + sm[1]) ?? now - 1e4;
      const grow = reduced ? 1 : easeOut(clamp((now - t0) / 350, 0, 1));
      const r = this.smokeR * s * grow, al = clamp(sm[2] / 1.5, 0, 1);
      if (r < 1 || al <= 0) continue;
      const x = X(sm[0]), y = Y(sm[1]);
      const g = c.createRadialGradient(x, y, 0, x, y, r);
      g.addColorStop(0, `rgba(176,184,178,${0.6 * al})`);
      g.addColorStop(0.75, `rgba(168,176,170,${0.5 * al})`);
      g.addColorStop(1, `rgba(160,168,162,${0.34 * al})`);
      c.fillStyle = g; c.beginPath(); c.arc(x, y, r, 0, TAU); c.fill();
      c.strokeStyle = `rgba(210,215,208,${0.3 * al})`; c.lineWidth = 1; c.stroke();
      c.strokeStyle = `rgba(233,230,218,${0.6 * al})`; c.lineWidth = 2;
      c.beginPath(); c.arc(x, y, Math.max(1, r - 4), -Math.PI / 2, -Math.PI / 2 + TAU * clamp(sm[2] / 18, 0, 1)); c.stroke();
    }

    // bomb (not carried)
    const b = f.bomb;
    if (b && (b.s === 'planted' || (b.s === 'dropped' && v !== 'ct'))) {
      const x = X(b.x), y = Y(b.y);
      if (b.s === 'planted') {
        const fuse = f.fuse != null ? Math.max(0, f.fuse - (f.paused ? 0 : Math.min(0.12, (now - this.tPush) / 1000))) : this.fuseMax;
        const urg = 1 - clamp(fuse / this.fuseMax, 0, 1);
        if (!reduced) this.bp += (dt / 1000) * (1 + 6 * urg * urg);
        const ph = reduced ? 0 : this.bp % 1;
        c.strokeStyle = 'rgba(229,83,60,.25)'; c.lineWidth = 2.5;
        c.beginPath(); c.arc(x, y, 15, 0, TAU); c.stroke();
        c.strokeStyle = C.danger;
        c.beginPath(); c.arc(x, y, 15, -Math.PI / 2, -Math.PI / 2 + TAU * clamp(fuse / this.fuseMax, 0, 1)); c.stroke();
        if (!reduced) {
          c.strokeStyle = `rgba(229,83,60,${0.7 * (1 - ph)})`; c.lineWidth = 1.5;
          c.beginPath(); c.arc(x, y, 6 + 16 * ph, 0, TAU); c.stroke();
        }
        c.fillStyle = C.danger; c.strokeStyle = C.bg; c.lineWidth = 1.5;
        c.fillRect(x - 4, y - 4, 8, 8); c.strokeRect(x - 4, y - 4, 8, 8);
        c.fillStyle = C.paper; c.fillRect(x - 1, y - 1, 2, 2);
      } else {
        c.setLineDash([2, 2]); c.strokeStyle = 'rgba(229,83,60,.6)'; c.lineWidth = 1;
        c.beginPath(); c.arc(x, y, 9, 0, TAU); c.stroke(); c.setLineDash([]);
        c.fillStyle = C.danger; c.strokeStyle = C.paper; c.lineWidth = 1;
        c.beginPath(); c.arc(x, y, 4, 0, TAU); c.fill(); c.stroke();
      }
    }

    // effects
    this.fx = this.fx.filter(e => now - e.t0 < e.dur);
    let tint = 0;
    for (const e of this.fx) {
      const t = (now - e.t0) / e.dur, al = 1 - t, ev = e.e;
      if (e.k === 'kill') {
        if (ev.a != null && ev.a >= 0 && ev.ax != null) {
          c.strokeStyle = rgba(ev.a, 0.9 * al); c.lineWidth = 0.8 + 1.4 * al; c.lineCap = 'round';
          c.beginPath(); c.moveTo(X(ev.ax), Y(ev.ay)); c.lineTo(X(ev.bx), Y(ev.by)); c.stroke();
        }
        c.strokeStyle = `rgba(229,83,60,${al})`; c.lineWidth = 1.6;
        c.beginPath(); c.arc(X(ev.bx), Y(ev.by), reduced ? 9 : 4 + 16 * easeOut(t), 0, TAU); c.stroke();
      } else if (e.k === 'flash') {
        const x = X(ev.x), y = Y(ev.y), RR = this.flashR * 0.6 * s;
        if (reduced) {
          c.strokeStyle = `rgba(255,255,255,${0.8 * al})`; c.lineWidth = 1.5;
          c.beginPath(); c.arc(x, y, RR * 0.5, 0, TAU); c.stroke();
        } else {
          const r = RR * (0.3 + 0.7 * easeOut(t));
          const g = c.createRadialGradient(x, y, 0, x, y, r);
          g.addColorStop(0, `rgba(255,255,255,${0.8 * al})`);
          g.addColorStop(0.5, `rgba(255,255,255,${0.35 * al})`);
          g.addColorStop(1, 'rgba(255,255,255,0)');
          c.fillStyle = g; c.beginPath(); c.arc(x, y, r, 0, TAU); c.fill();
        }
      } else if (e.k === 'plant') {
        c.strokeStyle = `rgba(232,163,61,${al})`; c.lineWidth = 2;
        c.beginPath(); c.arc(X(ev.x), Y(ev.y), reduced ? 20 : 8 + 30 * easeOut(t), 0, TAU); c.stroke();
      } else if (e.k === 'explode') {
        const x = X(ev.x), y = Y(ev.y), r = reduced ? 380 * s : 650 * s * easeOut(t);
        c.strokeStyle = `rgba(229,83,60,${al})`; c.lineWidth = 1 + 3 * al;
        c.beginPath(); c.arc(x, y, r, 0, TAU); c.stroke();
        c.strokeStyle = `rgba(233,230,218,${0.6 * al})`; c.lineWidth = 1;
        c.beginPath(); c.arc(x, y, r * 0.6, 0, TAU); c.stroke();
        if (!reduced && t < 0.35) tint = Math.max(tint, 0.16 * (1 - t / 0.35));
      } else if (e.k === 'contact') {
        const sd = ev.side === 0 || ev.side === 't' || ev.side === 'T' ? 0 : 1;
        if (v !== 'all' && (v === 't' ? 0 : 1) !== sd) continue;
        const x = X(ev.x), y = Y(ev.y);
        c.strokeStyle = `rgba(229,83,60,${0.8 * al})`; c.lineWidth = 1.2;
        c.beginPath(); c.arc(x, y, reduced ? 9 : 5 + 10 * easeOut(t), 0, TAU); c.stroke();
        this.tag('!', x, y - 14 - (reduced ? 0 : 6 * t), 14, 700, al);
      }
    }

    // grenades in flight
    for (const n of f.nades || []) {
      const fr = clamp(n[4], 0, 1), gx = lerp(n[0], n[2], fr), gy = lerp(n[1], n[3], fr);
      const lift = Math.sin(Math.PI * fr) * 18;
      c.setLineDash([2, 3]); c.strokeStyle = 'rgba(233,230,218,.25)'; c.lineWidth = 1;
      c.beginPath(); c.arc(X(n[2]), Y(n[3]), 4, 0, TAU); c.stroke(); c.setLineDash([]);
      c.fillStyle = 'rgba(0,0,0,.4)'; c.beginPath(); c.arc(X(gx), Y(gy), 2.5, 0, TAU); c.fill();
      c.fillStyle = n[5] === 'flash' ? '#ffffff' : '#b8c0b9'; c.strokeStyle = C.bg; c.lineWidth = 1;
      c.beginPath(); c.arc(X(gx), Y(gy) - lift, 3.3, 0, TAU); c.fill(); c.stroke();
    }

    // death marks
    for (let i = 0; i < 10; i++) {
      if (P[i].al) continue;
      const d = this.deaths.get(i) || { x: pose[i].x, y: pose[i].y };
      const x = X(d.x), y = Y(d.y), r = 4.5;
      c.lineCap = 'round';
      c.strokeStyle = 'rgba(12,16,17,.8)'; c.lineWidth = 4.2;
      c.beginPath(); c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x + r, y - r); c.lineTo(x - r, y + r); c.stroke();
      c.strokeStyle = rgba(i, 0.95); c.lineWidth = 2;
      c.stroke();
    }

    // ghosts (last-known enemies)
    if (v !== 'all') {
      const mem = f.mem?.[v === 't' ? 0 : 1] || [], base = v === 't' ? 5 : 0;
      for (let j = 0; j < 5; j++) {
        const m = mem[j], i = base + j;
        if (!m || !P[i]?.al) continue;
        const age = m[2] || 0, fresh = age < 0.4;
        const al = fresh ? 0.9 : Math.max(0.2, 0.8 * (1 - age / 12));
        const x = X(m[0]), y = Y(m[1]);
        this.shape(i, x, y, R);
        if (fresh) { c.fillStyle = rgba(i, 0.45); c.fill(); }
        c.setLineDash(fresh ? [] : [3, 2]);
        c.strokeStyle = rgba(i, al); c.lineWidth = 1.6; c.stroke(); c.setLineDash([]);
        c.font = `700 10px ${FONT}`; c.textAlign = 'center'; c.textBaseline = 'middle';
        c.fillStyle = rgba(i, al); c.fillText(String((i % 5) + 1), x, y + 0.5);
        if (!fresh) this.tag(`${Math.round(age)}s`, x, y + R + 10, 9, 500, al);
      }
    }

    // tokens (selected last)
    const order = [...Array(10).keys()].filter(i => i !== this.sel);
    if (this.sel != null && this.sel >= 0 && this.sel < 10) order.push(this.sel);
    for (const i of order) {
      const q = P[i];
      if (!q.al || !this.vis(i)) continue;
      const p = pose[i], x = X(p.x), y = Y(p.y), sel = i === this.sel, hov = i === this.hover;
      if (!(q.bl > 0.5)) {
        const L = 66, g = c.createRadialGradient(x, y, R * 0.6, x, y, L);
        g.addColorStop(0, rgba(i, sel ? 0.4 : 0.26)); g.addColorStop(1, rgba(i, 0));
        c.fillStyle = g; c.beginPath(); c.moveTo(x, y);
        c.arc(x, y, L, -p.f - Math.PI / 4, -p.f + Math.PI / 4); c.closePath(); c.fill();
      }
      if (q.act === 'plant' || q.act === 'defuse') {
        const pc = q.act === 'plant' ? '#f3c26b' : '#8cc7f0';
        c.lineWidth = 3; c.strokeStyle = 'rgba(233,230,218,.2)';
        c.beginPath(); c.arc(x, y, R + 8, 0, TAU); c.stroke();
        c.strokeStyle = pc; c.lineCap = 'round';
        c.beginPath(); c.arc(x, y, R + 8, -Math.PI / 2, -Math.PI / 2 + TAU * clamp(q.pr || 0, 0, 1)); c.stroke();
      }
      this.shape(i, x, y, R);
      c.fillStyle = teamCol(i); c.fill();
      c.lineWidth = 1.8; c.strokeStyle = hov ? C.paper : C.bg; c.stroke();
      c.font = `700 11px ${FONT}`; c.textAlign = 'center'; c.textBaseline = 'middle';
      c.fillStyle = C.bg; c.fillText(String((i % 5) + 1), x, y + 0.5);
      if (q.bl > 0) {
        c.strokeStyle = 'rgba(255,255,255,.95)'; c.lineWidth = 2.5; c.lineCap = 'butt';
        c.beginPath(); c.arc(x, y, R + 4, -Math.PI / 2, -Math.PI / 2 + TAU * clamp(q.bl / 4, 0.08, 1)); c.stroke();
      }
      if (sel) {
        c.strokeStyle = C.paper; c.lineWidth = 1.5;
        c.beginPath(); c.arc(x, y, R + 6, 0, TAU); c.stroke();
      }
      if (b?.s === 'carried' && b.by === i) {
        c.fillStyle = C.danger; c.strokeStyle = C.paper; c.lineWidth = 1.2;
        c.beginPath(); c.arc(x + R, y - R, 4.2, 0, TAU); c.fill(); c.stroke();
      }
    }

    // names / intent
    for (const i of order) {
      const q = P[i];
      if (!q.al || !this.vis(i)) continue;
      const full = i === this.sel || i === this.hover;
      if (!full && !this.view.labels) continue;
      const x = X(pose[i].x), y = Y(pose[i].y);
      this.tag(q.n || `P${i + 1}`, x, y + R + 12, 10.5, 600, full ? 1 : 0.75);
      if (full && (q.lab || q.to)) this.tag(q.lab || q.to, x, y + R + 24, 9.5, 500, 0.8);
    }

    if (tint > 0) { c.fillStyle = `rgba(229,83,60,${tint})`; c.fillRect(0, 0, cw, ch); }
  }
}
