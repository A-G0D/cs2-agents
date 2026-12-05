'use strict';
(function () {
  const QS = new URLSearchParams(location.search), DT = 1 / 64, WW = 2400, WH = 1350, TOP = 60, BOT = 64, CELL = 2, FZ = parseFloat(QS.get('freeze')) || 0;
  const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = (id) => document.getElementById(id);
  const cv = $('view'), ctx = cv.getContext('2d');
  const C = { you: '#e4d9bd', youHd: '#f6eed8', bot: '#a8705e', botHd: '#c9937c', botTx: '#d8a08a', youTr: '252,243,222', botTr: '238,186,152', wall: '#4d473f', wallLit: '#72695a', dark: [9, 8, 7] };
  let sim = null, walls = [], segs = [], dpr = 1, W = 0, H = 0, S = 1, OX = 0, OY = 0;
  let prev = null, cur = null, acc = 0, last = 0, mode = 'idle';
  const mouse = { x: 0, y: 0, in: false }, keys = new Set(), seen = new Set();
  let maxDm = 0, rounds = 0, lastPh = -1, fire = false, dn = [null, null], maxAmmo = 1, fx = [], flashHit = [-999, -999], burst = 0, gap = 5;

  // Stable blue-ish threshold matrix: high-pass of white noise, rank-normalised. Only the unseen-area shade uses it.
  const NS = 64, noise = new Uint8Array(NS * NS);
  (function () {
    let s = 12345; const r = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
    let a = Float32Array.from({ length: NS * NS }, r);
    for (let p = 0; p < 3; p++) {
      const b = new Float32Array(NS * NS);
      for (let y = 0; y < NS; y++) for (let x = 0; x < NS; x++) {
        let m = 0; for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) m += a[((y + j) & 63) * NS + ((x + i) & 63)];
        b[y * NS + x] = a[y * NS + x] - m / 25;
      }
      a = b;
    }
    const idx = Array.from(a.keys()).sort((i, j) => a[i] - a[j]);
    idx.forEach((k, rank) => { noise[k] = (rank * 256 / idx.length) | 0; });
  })();

  let floor = null, mk = null, mkc = null, oc = null, octx = null, mw = 0, mh = 0, oimg = null;
  function layout() {
    dpr = Math.min(devicePixelRatio || 1, 3); W = innerWidth; H = innerHeight;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    S = Math.min(W / WW, (H - TOP - BOT) / WH); OX = (W - WW * S) / 2; OY = TOP + (H - TOP - BOT - WH * S) / 2;
    mw = Math.ceil(W / CELL); mh = Math.ceil(H / CELL);
    mkc = document.createElement('canvas'); mkc.width = mw; mkc.height = mh; mk = mkc.getContext('2d', { willReadFrequently: true });
    oc = document.createElement('canvas'); oc.width = mw; oc.height = mh; octx = oc.getContext('2d'); oimg = octx.createImageData(mw, mh);
    buildFloor();
  }
  // Floor: smooth low-frequency tone field, no dither (dither is reserved for what you cannot see).
  function buildFloor() {
    floor = document.createElement('canvas'); floor.width = mw; floor.height = mh;
    const fc = floor.getContext('2d'), img = fc.createImageData(mw, mh), u = new Uint32Array(img.data.buffer), k = S / CELL;
    u.fill((255 << 24) | (10 << 16) | (11 << 8) | 12);
    for (let y = 0; y < mh; y++) for (let x = 0; x < mw; x++) {
      const wx = (x - OX / CELL) / k, wy = (y - OY / CELL) / k;
      if (wx < 0 || wx > WW || wy < 0 || wy > WH) continue;
      const v = 0.5 + 0.3 * Math.sin(wx * 0.0042 + 1.3) * Math.cos(wy * 0.0057) + 0.2 * Math.sin((wx + wy) * 0.0021 + 0.4);
      const r = 25 + v * 6, g = 23 + v * 5, b = 20 + v * 4;
      u[y * mw + x] = (255 << 24) | (b << 16) | (g << 8) | r;
    }
    fc.putImageData(img, 0, 0);
  }

  function visPoly(px, py) {
    const done = new Set(), ang = [];
    for (const s of segs) for (const [x, y] of [[s[0], s[1]], [s[2], s[3]]]) {
      const key = x + ',' + y; if (done.has(key)) continue; done.add(key);
      const a = Math.atan2(y - py, x - px); ang.push(a - 1e-4, a, a + 1e-4);
    }
    ang.sort((a, b) => a - b); const out = [];
    for (const a of ang) {
      const dx = Math.cos(a), dy = Math.sin(a); let best = 1e9;
      for (const s of segs) {
        const sx = s[2] - s[0], sy = s[3] - s[1], den = dx * sy - dy * sx; if (Math.abs(den) < 1e-9) continue;
        const t = ((s[0] - px) * sy - (s[1] - py) * sx) / den, u = ((s[0] - px) * dy - (s[1] - py) * dx) / den;
        if (t > 0 && u >= 0 && u <= 1 && t < best) best = t;
      }
      out.push(px + dx * best, py + dy * best);
    }
    return out;
  }
  const gray = (v) => { v = Math.round(v * 255); return `rgb(${v},${v},${v})`; };
  const polyPath = (p) => { ctx.moveTo(p[0], p[1]); for (let i = 2; i < p.length; i += 2) ctx.lineTo(p[i], p[i + 1]); ctx.closePath(); };
  // Warm pool of light inside the sight polygon: smooth, no dither.
  function lit(p, o) {
    ctx.save(); ctx.beginPath(); polyPath(p); ctx.clip(); const g = ctx.createRadialGradient(o.x, o.y, 30, o.x, o.y, 1700);
    g.addColorStop(0, 'rgba(196,164,114,.30)'); g.addColorStop(0.5, 'rgba(196,164,114,.15)'); g.addColorStop(1, 'rgba(196,164,114,.03)');
    ctx.fillStyle = g; ctx.fillRect(0, 0, WW, WH); ctx.restore();
  }
  // Dither only outside the sight polygon; density ramps up with distance from the boundary (blurred mask).
  function shade(p, veil) {
    const k = S / CELL; mk.setTransform(1, 0, 0, 1, 0, 0); mk.filter = 'none'; mk.fillStyle = gray(1); mk.fillRect(0, 0, mw, mh);
    mk.setTransform(k, 0, 0, k, OX / CELL, OY / CELL); mk.fillStyle = gray(0.95); mk.fillRect(0, 0, WW, WH);
    mk.save(); mk.beginPath(); mk.rect(0, 0, WW, WH); mk.clip(); mk.filter = 'blur(16px)'; mk.fillStyle = gray(0); mk.beginPath(); mk.moveTo(p[0], p[1]);
    for (let i = 2; i < p.length; i += 2) mk.lineTo(p[i], p[i + 1]); mk.closePath(); mk.fill(); mk.restore(); mk.filter = 'none';
    const d = mk.getImageData(0, 0, mw, mh).data, o = new Uint32Array(oimg.data.buffer);
    const col = (205 << 24) | (C.dark[2] << 16) | (C.dark[1] << 8) | C.dark[0];
    for (let y = 0, i = 0; y < mh; y++) { const row = (y & 63) << 6; for (let x = 0; x < mw; x++, i++) { let v = Math.max(0, (d[i * 4] - 102) * 1.67); if (veil) v += (238 - v) * veil; o[i] = v > noise[row | (x & 63)] ? col : 0; } }
    octx.putImageData(oimg, 0, 0);
    ctx.save(); ctx.beginPath(); ctx.rect(-1e5, -1e5, 2e5, 2e5); polyPath(p); ctx.clip('evenodd'); ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.imageSmoothingEnabled = false; ctx.drawImage(oc, 0, 0, mw * CELL * dpr, mh * CELL * dpr); ctx.restore();
  }

  function useSim(s) {
    sim = s; const f = s.view(), m = s.mapPtr() >> 2, n = f[m + 2]; walls = [];
    for (let i = 0; i < n; i++) walls.push([f[m + 3 + i * 4], f[m + 4 + i * 4], f[m + 5 + i * 4], f[m + 6 + i * 4]]);
    segs = [[0, 0, WW, 0], [WW, 0, WW, WH], [WW, WH, 0, WH], [0, WH, 0, 0]];
    for (const w of walls) segs.push([w[0], w[1], w[2], w[1]], [w[2], w[1], w[2], w[3]], [w[2], w[3], w[0], w[3]], [w[0], w[3], w[0], w[1]]);
    sim.tick(0, 0, 0, 0); snap(); prev = cur; maxAmmo = Math.max(1, cur[15]);
  }
  // Prefers policy.bin.gz (inflated natively); falls back to plain policy.bin.
  async function policy() {
    if (window.DecompressionStream) {
      try { const r = await fetch('policy.bin.gz'); if (!r.ok) throw 0; return new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()); } catch (e) { /* fall through */ }
    }
    const r = await fetch('policy.bin'); if (!r.ok) throw new Error('no policy'); return new Uint8Array(await r.arrayBuffer());
  }
  async function wasmSim() {
    const r = await fetch('core.wasm'); if (!r.ok) throw new Error('no wasm');
    const { instance } = await WebAssembly.instantiate(await r.arrayBuffer(), { env: {} }); const x = instance.exports, buf = await policy();
    const pp = x.cs_alloc(buf.length); new Uint8Array(x.memory.buffer, pp, buf.length).set(buf);
    const rc = x.cs_init((Math.random() * 2 ** 31) | 0, pp, buf.length); if (rc !== 0) throw new Error('cs_init returned ' + rc);
    let fv = null; const view = () => (fv && fv.buffer === x.memory.buffer ? fv : (fv = new Float32Array(x.memory.buffer)));
    return { view, mapPtr: x.cs_map, statePtr: x.cs_state, tick: x.cs_tick, rc };
  }
  async function boot() {
    layout(); let s = null; const fine = matchMedia('(pointer: fine)').matches;
    if (!QS.has('stub')) { try { s = await wasmSim(); } catch (e) { console.error('core failed: ' + e.message); document.querySelector('.keys').textContent = 'The game could not load. Reload to try again.'; $('note').textContent = ''; $('go').textContent = 'Start'; return; } }
    console.log(s ? 'core: wasm' : 'core: stub'); if (s) console.log('cs_init: ' + s.rc);
    useSim(s || window.makeStub());
    $('note').textContent = s ? 'The game pauses when you leave the tab.' : 'Offline stand-in (?stub).';
    $('go').textContent = 'Start';
    if (fine) { $('go').disabled = false; $('go').focus({ preventScroll: true }); } else { document.querySelector('.keys').textContent = 'Needs a keyboard and mouse.'; $('note').textContent = ''; }
    if (QS.has('fast')) window.__cs = hook();
    if (QS.has('autostart')) start(); else document.body.classList.add('menu');
    requestAnimationFrame(frame);
  }
  // Test hook (?fast=1): steps the 64 Hz sim without rendering; fn(cur) returns [mx, my, aim, buttons].
  function hook() {
    const st = { marks: [], cues: 0, ev: [], nan: 0, oob: 0, dist: [0, 0], ticks: 0, rounds: 0 };
    return { st, get marks() { return marks; }, get maxDm() { return maxDm; }, hold: true, get cur() { return cur; }, set mode(m) { mode = m; },
      step(n, fn) {
        for (let i = 0; i < n; i++) {
          const [mx, my, aim, b] = fn(cur), ph0 = cur[1]; sim.tick(mx, my, aim, b); prev = cur; snap(); st.ticks++;
          if (cur[1] === 2 && ph0 !== 2) st.rounds++;
          for (const o of [8, 24]) { const j = o === 8 ? 0 : 1; if (Math.hypot(cur[o] - prev[o], cur[o + 1] - prev[o + 1]) < 120) st.dist[j] += Math.hypot(cur[o] - prev[o], cur[o + 1] - prev[o + 1]); if (!(cur[o] >= 0 && cur[o] <= WW && cur[o + 1] >= 0 && cur[o + 1] <= WH)) st.oob++; }
          for (let k = 0; k < cur.length; k++) if (Number.isNaN(cur[k])) { st.nan++; break; }
        }
        acc = DT;
      } };
  }

  function snap() {
    const f = sim.view(), p = sim.statePtr() >> 2; cur = f.slice(p, p + 41 + 32 * 8);
    if (lastPh === 2 && cur[1] < 2) rounds++; lastPh = cur[1];
    { // heard marks: bot heard but unseen leaves a ring where it was; own noise pulses the player's ring. At most one each per 0.3 s.
      const t0 = cur[0], ok = (l) => t0 < l || (t0 - l) * DT >= 0.3;
      marks = marks.filter((m) => t0 >= m.t && (t0 - m.t) * DT < 0.6);
      if (cur[37] === 1 && !(cur[18] > 0.5) && ok(lastMark)) { lastMark = t0; const m = { x: cur[24], y: cur[25], t: t0 }; marks.push(m); if (window.__cs) window.__cs.st.marks.push({ ...m }); }
      if (cur[21] === 1 && ok(lastCue)) { lastCue = t0; cue = t0; if (window.__cs) window.__cs.st.cues++; }
    }
    const n = Math.min(32, cur[40] | 0), tk = cur[0];
    const dd = [0, 0];
    for (let i = 0; i < n; i++) {
      const o = 41 + i * 8, key = cur[o + 1] + '|' + cur[o + 2] + '|' + cur[o];
      if (seen.has(key)) continue; seen.add(key);
      const e = Array.from(cur.subarray(o, o + 8)), v = e[2] ? 8 : 24; fx.push(e); if (window.__cs) window.__cs.st.ev.push(e);
      const vi = e[2] ? 0 : 1, dm = e[0] === 2 && prev && !dd[vi] ? prev[v + 5] - cur[v + 5] : 0, q = dn[vi]; if (dm > 0) dd[vi] = 1; // type 2 only, once per victim per snapshot // one running number per target
      if (dm > 0) { if (q && tk - q.t < 38) { q.d += dm; maxDm = Math.max(maxDm, q.d); q.t = tk; q.x = e[5]; q.y = e[6]; } else maxDm = Math.max(maxDm, dm), dn[vi] = { d: dm, t: tk, x: e[5], y: e[6], sh: e[2] }; }
      if (e[0] === 1 && !e[2]) burst = Math.min(6, burst + 1);
      if (e[0] > 1) flashHit[e[2] ? 0 : 1] = e[1];
    }
    if (seen.size > 200) for (const k of seen) if (+k.split('|')[0] < tk - 70) seen.delete(k);
    fx = fx.filter((e) => tk - e[1] < 64);
  }
  function inputs() {
    if (QS.has('script')) return script();
    const k = (c) => keys.has(c); let mx = (k('KeyD') ? 1 : 0) - (k('KeyA') ? 1 : 0), my = (k('KeyS') ? 1 : 0) - (k('KeyW') ? 1 : 0);
    const b = (fire ? 1 : 0) | (k('ControlLeft') || k('ControlRight') || k('KeyC') ? 2 : 0) | (k('ShiftLeft') || k('ShiftRight') ? 4 : 0) | (k('KeyR') ? 8 : 0);
    const n = Math.hypot(mx, my); if (n > 0) { mx /= n; my /= n; }
    return [mx, my, Math.atan2((mouse.y - OY) / S - cur[9], (mouse.x - OX) / S - cur[8]), b];
  }
  // ?script=1 fight, 2 round won, 3 crouched miss into a wall. Driven by sim ticks, so ?freeze= is exact.
  function script() {
    const m = +QS.get('script') || 1, ts = cur[0] * DT, px = cur[8], py = cur[9];
    const tx = m === 3 ? 1060 : cur[24], ty = m === 3 ? 675 : cur[25], a = Math.atan2(ty - py, tx - px);
    const fz = m === 1 ? ts >= 2.7 && ts < 3.18 : m === 2 ? ts >= 1.2 && ts < 2.4 : ts >= 1.2 && ts < 2.2;
    mouse.x = OX + (tx + (m === 3 ? 0 : Math.cos(a) * 110)) * S; mouse.y = OY + (ty + (m === 3 ? 0 : Math.sin(a) * 110)) * S; mouse.in = true;
    return [0, m === 3 && ts > 1 ? 1 : 0, a, (fz ? 1 : 0) | (m === 3 ? 2 : 0)];
  }
  function start() {
    mode = 'play'; last = 0; $('intro').hidden = true; $('hud').hidden = false; document.body.classList.remove('menu');
  }
  function pause() {
    if (mode !== 'play') return; mode = 'pause'; keys.clear(); fire = false; $('intro').hidden = false; document.body.classList.add('menu');
    $('go').textContent = 'Resume'; $('note').textContent = 'Paused while the tab is out of focus.'; $('go').focus({ preventScroll: true });
  }
  $('go').addEventListener('click', start);
  addEventListener('keydown', (e) => { if (mode === 'play') { if (!['F5', 'F11', 'F12'].includes(e.code)) e.preventDefault(); keys.add(e.code); } });
  addEventListener('keyup', (e) => keys.delete(e.code));
  addEventListener('mousemove', (e) => { mouse.x = e.clientX; mouse.y = e.clientY; mouse.in = true; });
  addEventListener('mousedown', (e) => { if (mode === 'play' && e.button === 0) fire = true; });
  addEventListener('mouseup', (e) => { if (e.button === 0) fire = false; });
  addEventListener('contextmenu', (e) => { if (mode === 'play') e.preventDefault(); });
  addEventListener('blur', pause); document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
  addEventListener('resize', layout);

  let marks = [], lastMark = -1e9, lastCue = -1e9, cue = -1e9;
  const ce = [0, 0]; let ceT = 0; // crouch amount eased over ~120 ms
  const lerp = (a, b, t) => a + (b - a) * t;
  const lerpAng = (a, b, t) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * t;
  function ent(o, al) {
    const a = prev, b = cur, t = Math.hypot(b[o] - a[o], b[o + 1] - a[o + 1]) > 120 ? 1 : al;
    return { x: lerp(a[o], b[o], t), y: lerp(a[o + 1], b[o + 1], t), yaw: lerpAng(a[o + 2], b[o + 2], t), hp: b[o + 5], crouch: ce[o === 8 ? 0 : 1], ammo: b[o + 7], rel: b[o + 8], alive: b[o + 9] };
  }
  // Range aid: faint grid every 300 units plus rings every 300 units from the person. Alpha stays under 0.06.
  function rangeAid(p) {
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, WW, WH); ctx.clip(); ctx.lineWidth = 1 / S;
    ctx.strokeStyle = 'rgba(236,230,216,.03)'; ctx.beginPath();
    for (let x = 300; x < WW; x += 300) { ctx.moveTo(x, 0); ctx.lineTo(x, WH); }
    for (let y = 300; y < WH; y += 300) { ctx.moveTo(0, y); ctx.lineTo(WW, y); }
    ctx.stroke(); ctx.strokeStyle = 'rgba(236,230,216,.055)'; ctx.beginPath();
    for (let r = 300; r < 2700; r += 300) { ctx.moveTo(p.x + r, p.y); ctx.arc(p.x, p.y, r, 0, 6.2832); }
    ctx.stroke(); ctx.restore();
  }
  function drawWalls(p) {
    const rr = 2 / S, e = 7;
    for (const [x0, y0, x1, y1] of walls) {
      const cx = (x0 + x1) / 2 - p.x, cy = (y0 + y1) / 2 - p.y, n = Math.hypot(cx, cy) || 1;
      ctx.save(); ctx.shadowColor = 'rgba(0,0,0,.55)'; ctx.shadowBlur = 10 * dpr; ctx.shadowOffsetX = cx / n * 6 * dpr; ctx.shadowOffsetY = cy / n * 6 * dpr;
      ctx.fillStyle = C.wall; ctx.beginPath(); ctx.roundRect(x0, y0, x1 - x0, y1 - y0, rr); ctx.fill(); ctx.restore();
      ctx.save(); ctx.beginPath(); ctx.roundRect(x0, y0, x1 - x0, y1 - y0, rr); ctx.clip(); ctx.fillStyle = C.wallLit;
      if (p.x < x0) ctx.fillRect(x0, y0, e, y1 - y0); else if (p.x > x1) ctx.fillRect(x1 - e, y0, e, y1 - y0);
      if (p.y < y0) ctx.fillRect(x0, y0, x1 - x0, e); else if (p.y > y1) ctx.fillRect(x0, y1 - e, x1 - x0, e);
      ctx.restore();
    }
  }
  function fighter(e, col, head, hit, now, isYou) {
    const c = e.crouch, r = 22 * (1 - 0.32 * c);
    if (!e.alive) {
      ctx.globalAlpha = 0.45; ctx.fillStyle = col; ctx.beginPath(); ctx.arc(e.x, e.y, r, 0, 7); ctx.fill();
      ctx.strokeStyle = '#0b0d0c'; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(e.x - 10, e.y - 10); ctx.lineTo(e.x + 10, e.y + 10); ctx.moveTo(e.x + 10, e.y - 10); ctx.lineTo(e.x - 10, e.y + 10); ctx.stroke(); ctx.globalAlpha = 1; return;
    }
    ctx.fillStyle = 'rgba(0,0,0,.4)'; ctx.beginPath(); ctx.ellipse(e.x + 4 - 2 * c, e.y + 7 - 4 * c, r, r, 0, 0, 7); ctx.fill();
    ctx.save(); ctx.translate(e.x, e.y); ctx.rotate(e.yaw);
    const bl = r + 34 * (1 - 0.3 * c);
    ctx.fillStyle = '#121513'; ctx.beginPath(); ctx.roundRect(r * 0.3, -3.5, bl - r * 0.3, 7, 2.5); ctx.fill();
    ctx.fillStyle = 'rgba(255,255,255,.3)'; ctx.fillRect(r * 0.3 + 3, -3.5, bl - r * 0.3 - 6, 1.4);
    ctx.fillStyle = col; ctx.strokeStyle = 'rgba(0,0,0,.6)'; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.ellipse(0, 0, r * 0.78, r, 0, 0, 7); ctx.fill(); ctx.stroke();
    ctx.fillStyle = head; ctx.beginPath(); ctx.arc(r * 0.06, 0, r * 0.5, 0, 7); ctx.fill(); ctx.lineWidth = 1.8; ctx.stroke();
    ctx.restore();
    const f = Math.max(0, 1 - (now - hit) * DT / 0.2);
    if (f > 0 && !REDUCED) { ctx.fillStyle = `rgba(255,255,255,${f * 0.6})`; ctx.beginPath(); ctx.arc(e.x, e.y, r, 0, 7); ctx.fill(); }
    if (isYou && c < 1) { ctx.strokeStyle = `rgba(236,230,216,${0.4 * (1 - c)})`; ctx.lineWidth = 1.2 / S; ctx.beginPath(); ctx.arc(e.x, e.y, r + 6, 0, 7); ctx.stroke(); }
  }
  const rng = (a, i) => { const x = Math.sin(a * 12.9898 + i * 78.233) * 43758.5453; return x - Math.floor(x); };
  function effects(now, youSee) {
    const px = 1 / S; ctx.lineCap = 'round';
    for (const e of fx) {
      const age = (now - e[1]) * DT, ty = e[0], sh = e[2], x0 = e[3], y0 = e[4], x1 = e[5], y1 = e[6], fl = e[7], rgb = sh ? C.botTr : C.youTr, dim = sh && !youSee ? 0.3 : 1;
      if (ty === 1) {
        if (fl === 2 && age > 0.03 && age < 0.9) { // wall impact: spark lines and a small scorch
          const k = (age - 0.03) / 0.87, ease = Math.min(1, age * 9), al = (1 - k) * dim;
          ctx.fillStyle = `rgba(0,0,0,${al * 0.5})`; ctx.beginPath(); ctx.arc(x1, y1, 3.5, 0, 7); ctx.fill();
          ctx.strokeStyle = `rgba(255,236,196,${al})`; ctx.lineWidth = px * 1.3; ctx.beginPath();
          for (let i = 0; i < 6; i++) { const a = rng(e[1], i) * 6.283, r0 = 3 + ease * 9, r1 = r0 + 6 * (1 - k); ctx.moveTo(x1 + Math.cos(a) * r0, y1 + Math.sin(a) * r0); ctx.lineTo(x1 + Math.cos(a) * r1, y1 + Math.sin(a) * r1); }
          ctx.stroke();
        }
        const miss = fl === 2, life = miss ? 0.2 : 0.12; if (age < 0 || age > life) continue; // a miss keeps full brightness to the impact point
        const al = (miss ? 1 - age / life * 0.5 : 1 - age / life) * dim, hd = Math.min(1, age / 0.04), tl = Math.max(0, (age - 0.04) / (life - 0.04)), N = 8, fo = miss ? 0.2 : 0.85;
        ctx.lineWidth = px * 1.6;
        for (let j = 0; j < N; j++) {
          const a = lerp(tl, hd, j / N), b = lerp(tl, hd, (j + 1) / N); if (b <= a) continue;
          ctx.strokeStyle = `rgba(${rgb},${al * (1 - a * fo)})`; ctx.beginPath(); ctx.moveTo(lerp(x0, x1, a), lerp(y0, y1, a)); ctx.lineTo(lerp(x0, x1, b), lerp(y0, y1, b)); ctx.stroke();
        }
        if (age < 0.05) {
          const a = Math.atan2(y1 - y0, x1 - x0), c = Math.cos(a), s = Math.sin(a); ctx.fillStyle = `rgba(255,244,214,${0.9 * dim})`; ctx.beginPath();
          ctx.moveTo(x0 + c * 46, y0 + s * 46); ctx.lineTo(x0 + c * 30 - s * 7, y0 + s * 30 + c * 7); ctx.lineTo(x0 + c * 30 + s * 7, y0 + s * 30 - c * 7); ctx.fill();
        }
      } else {
        const life = ty === 3 ? 0.7 : 0.4;
        if (age >= 0.02 && age < life) { // body hit: brief ring
          const k = (age - 0.02) / life, al = (1 - k) * dim, big = ty === 3 ? 50 : 26, ease = REDUCED ? 1 : 1 - (1 - k) ** 3;
          ctx.strokeStyle = `rgba(${rgb},${al})`; ctx.lineWidth = px * 1.8; ctx.beginPath(); ctx.arc(x1, y1, 8 + ease * big, 0, 7); ctx.stroke();
          if (fl === 1) { ctx.beginPath(); ctx.arc(x1, y1, 4 + ease * big * 0.55, 0, 7); ctx.stroke(); }
        }
      }
    }
    for (const q of dn) {
      if (!q) continue; const age = (now - q.t) * DT; if (age < 0 || age >= 0.9) continue;
      const al = Math.min(1, (0.9 - age) / 0.4), t = '-' + Math.round(q.d), ty = q.y - 34 - 14 / S * Math.min(1, age / 0.9);
      ctx.font = `600 ${15 / S}px ui-sans-serif,system-ui,sans-serif`; ctx.textAlign = 'center'; ctx.lineJoin = 'round';
      ctx.strokeStyle = `rgba(0,0,0,${al * 0.7})`; ctx.lineWidth = px * 3.5; ctx.strokeText(t, q.x + 6, ty);
      ctx.fillStyle = q.sh ? `rgba(240,184,152,${al})` : `rgba(250,242,220,${al})`; ctx.fillText(t, q.x + 6, ty);
    }
  }
  // Gap cross: gap = max(minGap, spread * pixel distance to the cursor) when the core reports spread (slot 12), else the speed/burst gap. Eased over ~80 ms.
  let chT = 0;
  function crosshair() {
    if (!mouse.in || mode !== 'play') return; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const now = performance.now(), k = 1 - Math.exp(-Math.min(100, now - (chT || now)) / 80); chT = now;
    const sp = Math.hypot(cur[11], cur[12]), spr = cur[20], d = Math.hypot(mouse.x - (OX + cur[8] * S), mouse.y - (OY + cur[9] * S));
    const want = spr > 0 ? Math.max(5, spr * d) : 5 + Math.min(1, sp / 250) * 9 + burst * 1.8; gap += (want - gap) * k;
    const x = mouse.x, y = mouse.y, l = 8; ctx.lineCap = 'butt';
    for (const [w, col] of [[3.6, 'rgba(0,0,0,.55)'], [1.5, '#ece6d8']]) {
      ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.moveTo(x + dx * gap, y + dy * gap); ctx.lineTo(x + dx * (gap + l), y + dy * (gap + l)); }
      ctx.stroke();
    }
  }
  function hud(p) {
    $('rnd').textContent = 'Round ' + (rounds + 1); $('sp').textContent = cur[3]; $('sb').textContent = cur[4]; const ph = cur[1], t = ph === 1 ? Math.floor(cur[2]) : Math.ceil(cur[2]), w = cur[5], el = $('phase');
    el.textContent = ph === 0 ? 'Round starts in ' + t : ph === 1 ? 'Live ' + Math.floor(t / 60) + ':' + String(t % 60).padStart(2, '0')
      : (w === 0 ? 'Round to you' : w === 1 ? 'Round to bot' : 'Round drawn') + ' · next round in ' + t;
    el.style.color = ph === 2 ? (w === 1 ? C.botTx : C.you) : ''; el.style.fontSize = ph === 2 ? '14px' : '';
    $('hp').textContent = Math.round(p.hp); $('hpbar').style.transform = `scaleX(${Math.max(0, p.hp) / 100})`; $('hpbar').style.background = p.hp < 30 ? C.botTx : '';
    const rl = ph === 1 && p.rel > 0; maxAmmo = Math.max(maxAmmo, p.ammo); $('ammo').textContent = Math.round(p.ammo); $('rl').textContent = rl ? 'Reloading' : p.ammo < 1 ? 'Empty' : 'Ready';
    $('ambar').style.transform = `scaleX(${rl ? Math.max(0, 1 - p.rel / 2) : p.ammo / maxAmmo})`;
  }
  function render(al) {
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = '#0c0b0a'; ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.imageSmoothingEnabled = false; ctx.drawImage(floor, 0, 0, mw * CELL * dpr, mh * CELL * dpr);
    const nw = performance.now(), kc = REDUCED ? 1 : 1 - Math.exp(-Math.min(100, nw - (ceT || nw)) / 40); ceT = nw;
    ce[0] += (cur[14] - ce[0]) * kc; ce[1] += (cur[30] - ce[1]) * kc;
    const p = ent(8, al), b = ent(24, al), now = cur[0] + al, sees = cur[18] > 0.5, T = [dpr * S, 0, 0, dpr * S, dpr * OX, dpr * OY];
    const poly = visPoly(p.x, p.y); ctx.setTransform(...T); lit(poly, p); rangeAid(p);
    shade(poly, mode === 'play' ? 0 : 0.5);
    ctx.setTransform(...T); drawWalls(p);
    if (sees || !b.alive) fighter(b, C.bot, C.botHd, flashHit[1], now, false);
    fighter(p, C.you, C.youHd, flashHit[0], now, true); effects(now, sees);
    for (const m of marks) { // above the fog; stays where it was made
      const k = (now - m.t) * DT / 0.5; if (k < 0 || k >= 1) continue;
      ctx.strokeStyle = `rgba(${C.botTr},${0.4 * (1 - k)})`; ctx.lineWidth = 1.8 / S; ctx.beginPath(); ctx.arc(m.x, m.y, 8 + (REDUCED ? 0.6 : 1 - (1 - k) ** 3) * 26, 0, 7); ctx.stroke();
    }
    const kc2 = (now - cue) * DT / 0.3;
    if (p.alive && kc2 >= 0 && kc2 < 1) { ctx.strokeStyle = `rgba(${C.youTr},${0.35 * (1 - kc2)})`; ctx.lineWidth = 1.2 / S; ctx.beginPath(); ctx.arc(p.x, p.y, 28 + (REDUCED ? 0 : kc2 * 14), 0, 7); ctx.stroke(); }
    crosshair(); hud(p);
  }
  function frame(ts) {
    requestAnimationFrame(frame);
    if (!last) last = ts; const dt = Math.min(0.25, (ts - last) / 1000); last = ts;
    if (mode === 'play') {
      acc += dt; let n = 0;
      while (acc >= DT && n++ < 8 && !(window.__cs && window.__cs.hold) && !(FZ && cur[0] * DT >= FZ)) { const [mx, my, aim, b] = inputs(); sim.tick(mx, my, aim, b); prev = cur; snap(); burst = Math.max(0, burst - DT * 5); acc -= DT; }
    } else acc = 0;
    render(mode === 'play' ? Math.min(1, acc / DT) : 1);
  }
  boot();
})();
