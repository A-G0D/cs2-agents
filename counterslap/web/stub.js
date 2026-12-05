// Stand-in for core.wasm: same memory layout through a Float32Array. Used when core.wasm is missing or ?stub=1.
(function () {
  const R = [[1060,560,1340,790],[400,380,460,640],[400,820,460,1100],[1940,380,2000,640],[1940,820,2000,1100],[700,120,1000,180],[1400,1170,1700,1230],[700,1170,1000,1230],[1400,120,1700,180],[620,640,740,710],[1660,640,1780,710],[1120,60,1280,240],[1120,1110,1280,1290]];
  const WP = [[2240,300],[1800,300],[1600,500],[1500,950],[1800,1100],[2200,900],[2240,600],[1650,300]];
  window.makeStub = function () {
    const SC = /[?&]script=\d/.test(location.search), M = new Float32Array(2048), S = 512, P = S + 8, B = S + 24, D = 1 / 64;
    M.set([2400, 1350, R.length]); R.forEach((r, i) => M.set(r, 3 + i * 4));
    let spray = 0, seed = 7, wp = 0, cool = [0, 0], ev = [], t = 0, ph = 0, left = 1, sc = [0, 0], win = -1;
    const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
    const ray = (x, y, dx, dy, max) => { let m = max; for (const r of R) { let a = 0, b = m; for (let k = 0; k < 2; k++) { const o = k ? y : x, v = k ? dy : dx; if (Math.abs(v) < 1e-9) { if (o < r[k] || o > r[k + 2]) b = -1; } else { let u = (r[k] - o) / v, w = (r[k + 2] - o) / v; if (u > w) [u, w] = [w, u]; a = Math.max(a, u); b = Math.min(b, w); } } if (a <= b && a < m) m = a; } return Math.min(m, dx > 0 ? (2400 - x) / dx : dx < 0 ? -x / dx : 1e9, dy > 0 ? (1350 - y) / dy : dy < 0 ? -y / dy : 1e9); };
    const move = (o, vx, vy) => { for (const [ax, ay] of [[vx * D, 0], [0, vy * D]]) { const nx = Math.min(2384, Math.max(16, M[o] + ax)), ny = Math.min(1334, Math.max(16, M[o + 1] + ay)); if (!R.some(r => Math.hypot(nx - Math.max(r[0], Math.min(nx, r[2])), ny - Math.max(r[1], Math.min(ny, r[3]))) < 16)) { M[o] = nx; M[o + 1] = ny; } } };
    const los = () => { const dx = M[B] - M[P], dy = M[B + 1] - M[P + 1], d = Math.hypot(dx, dy); return ray(M[P], M[P + 1], dx / d, dy / d, d) >= d - 1; };
    const reset = () => { M.set([...(SC ? [500, 350] : [160, 300]), 0, 0, 0, 100, 0, 30, 0, 1, 0, 0], P); M.set([...(SC ? [1200, 350] : [2240, 300]), Math.PI, 0, 0, 100, 0, 30, 0, 1, 0, 0], B); ph = 0; left = 1; };
    const shoot = (s, o, v, yaw, spread, dmg) => {
      if (cool[s] > 0 || M[o + 7] <= 0 || M[o + 8] > 0) return; cool[s] = s ? 0.22 : 0.1; if (!s) spray = Math.min(1, spray + 0.35); M[o + 7]--;
      const a = yaw + (rnd() - 0.5) * spread, dx = Math.cos(a), dy = Math.sin(a), x = M[o], y = M[o + 1], m = ray(x, y, dx, dy, 2200);
      const px = M[v] - x, py = M[v + 1] - y, u = px * dx + py * dy, per = Math.abs(px * dy - py * dx); let f = 0, len = m, type = 1;
      if (M[v + 9] && u > 0 && u < m && per < 22) { len = u; type = 2; f = !SC && per < 5 && rnd() < 0.2 ? 1 : 0; M[v + 5] -= f ? 100 : dmg; if (M[v + 5] <= 0) { M[v + 5] = 0; M[v + 9] = 0; type = 3; ph = 2; left = 3; sc[s]++; win = s; } } else f = 2;
      ev.push([1, t, s, x, y, x + dx * m, y + dy * m, f === 2 ? 2 : 0]); if (type > 1) ev.push([type, t, s, x, y, x + dx * len, y + dy * len, f]);
    };
    reset();
    return { stub: true, view: () => M, mapPtr: () => 0, statePtr: () => S * 4,
      tick(mx, my, aim, bt) {
        t++; left -= D; cool[0] -= D; cool[1] -= D; ev = ev.filter(e => t - e[1] < 16);
        if (ph === 0 && left <= 0) { ph = 1; left = 60; } else if (ph === 2 && left <= 0) reset(); else if (ph === 1 && left <= 0) { ph = 2; left = 3; win = -1; }
        if (ph === 1) {
          const n = Math.hypot(mx, my) || 1, sp = bt & 4 ? 130 : bt & 2 ? 100 : 250; M[P + 6] = bt >> 1 & 1; M[P + 2] = aim;
          M[P + 3] = mx / n * sp * (mx || my ? 1 : 0); M[P + 4] = my / n * sp * (mx || my ? 1 : 0); move(P, M[P + 3], M[P + 4]);
          const w = WP[wp], dx = w[0] - M[B], dy = w[1] - M[B + 1], d = Math.hypot(dx, dy); if (d < 30) wp = (wp + 1) % WP.length;
          M[B + 3] = dx / d * (SC ? 0 : 140); M[B + 4] = dy / d * (SC ? 0 : 140); move(B, M[B + 3], M[B + 4]);
          const see = los() ? 1 : 0; M[P + 10] = M[B + 10] = see; if (see) M[B + 2] = Math.atan2(M[P + 1] - M[B + 1], M[P] - M[B]);
          if (bt & 1) shoot(0, P, B, aim, SC ? 0 : 0.03, 18); if (see && (!SC || t * D > 2.85)) shoot(1, B, P, M[B + 2], SC ? 0.06 : 0.12, 7);
          for (const o of [P, B]) { if (M[o + 8] > 0) { M[o + 8] -= D; if (M[o + 8] <= 0) M[o + 7] = 30; } else if ((o === P && bt & 8 || M[o + 7] <= 0) && M[o + 7] < 30) M[o + 8] = 1.8; }
        }
        spray = Math.max(0, spray - D * 1.5); for (const o of [P, B]) M[o + 12] = 0.004 + 0.046 * Math.max(Math.min(1, Math.hypot(M[o + 3], M[o + 4]) / 250), o === P ? spray : 0);
        M.set([t, ph, ph === 1 ? 60 - left : Math.max(0, left), sc[0], sc[1], win], S); M[S + 40] = ev.length; ev.slice(-16).forEach((e, i) => M.set(e, S + 41 + i * 8));
      } };
  };
})();
