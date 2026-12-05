import assert from 'node:assert/strict';
import { parseSplats, encodeSplats, sortByDepth, projectCov, basis, viewMatrix } from './splat.js';

let fails = 0;
const t = (name, fn) => { try { fn(); console.log('PASS ' + name); } catch (e) { fails++; console.log('FAIL ' + name + ': ' + e.message); } };

t('a parser round-trip', () => {
  const list = [];
  for (let i = 0; i < 5; i++) list.push({ pos: [i, -i * 2, i + 0.5], scale: [0.1 * i, 0.2, 0.3], rgba: [i * 50, 255 - i, 7, 100 + i], rot: [0.5, -0.5, 0.25, 0] });
  const buf = encodeSplats(list);
  assert.equal(buf.length, 160);
  // independent check of the layout: splat 1, bytes by hand
  const dv = new DataView(buf.buffer);
  assert.equal(dv.getFloat32(32, true), 1); assert.equal(dv.getFloat32(36, true), -2);
  assert.equal(buf[32 + 24], 50); assert.equal(buf[32 + 28], 192); // w=0.5 -> 192
  const p = parseSplats(buf);
  assert.equal(p.n, 5);
  list.forEach((s, i) => {
    for (let k = 0; k < 3; k++) { assert.ok(Math.abs(p.pos[i * 3 + k] - s.pos[k]) < 1e-6); assert.ok(Math.abs(p.scale[i * 3 + k] - s.scale[k]) < 1e-6); }
    for (let k = 0; k < 4; k++) { assert.equal(p.rgba[i * 4 + k], s.rgba[k]); assert.ok(Math.abs(p.rot[i * 4 + k] - s.rot[k]) < 1 / 128); }
  });
  // misaligned view (as from a stream chunk) still parses
  const shifted = new Uint8Array(165); shifted.set(buf, 5);
  assert.deepEqual(parseSplats(shifted.subarray(5)).pos, p.pos);
});

t('b depth sort far to near, stable ties, culls behind', () => {
  const depths = [5, 1, 3, 3, -2, 9, 0.01];
  const fwd = [0.6, 0, 0.8], cam = [1, 2, 3];
  const pos = new Float32Array(depths.length * 3);
  depths.forEach((d, i) => { // point at depth d along fwd plus an offset perpendicular to fwd
    pos[i * 3] = cam[0] + fwd[0] * d + 0.8 * (i % 2); pos[i * 3 + 1] = cam[1] + 10 * (i % 3); pos[i * 3 + 2] = cam[2] + fwd[2] * d - 0.6 * (i % 2);
  });
  const out = Array.from(sortByDepth(pos, depths.length, cam, fwd, 0.05, 500));
  assert.deepEqual(out, [5, 0, 2, 3, 1]);
});

t('c isotropic projection radius within 2% of f*s/d', () => {
  const f = 540 / Math.tan(Math.PI / 6);
  for (const [s, d, q] of [[0.5, 10, [1, 0, 0, 0]], [0.2, 3, [0.5, 0.5, 0.5, 0.5]], [1, 40, [0.9, 0.1, -0.3, 0.2]]]) {
    const b = basis('-y', 0.7, 0.2), pos = [3, 1, -2];
    const V = viewMatrix(pos, b);
    const W = [V[0], V[4], V[8], V[1], V[5], V[9], V[2], V[6], V[10]]; // row-major rotation
    const world = pos.map((p, i) => p + b.fwd[i] * d);
    const tv = [0, 1, 2].map((r) => V[r] * world[0] + V[4 + r] * world[1] + V[8 + r] * world[2] + V[12 + r]);
    assert.ok(Math.abs(tv[2] + d) < 1e-4 && Math.abs(tv[0]) < 1e-4, 'ahead in view space ' + tv);
    const [a, bb, c] = projectCov([s, s, s], q, W, tv, f, 0);
    const r = Math.sqrt((a + c) / 2);
    assert.ok(Math.abs(bb) < 1e-6 * a && Math.abs(a - c) < 1e-6 * a, 'round');
    const want = f * s / d;
    assert.ok(Math.abs(r / want - 1) < 0.02, `r=${r} want=${want}`);
  }
});

console.log(fails ? `${fails} FAILED` : 'ALL PASS');
process.exit(fails ? 1 : 0);
