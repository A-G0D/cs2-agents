// Sort worker: holds all positions, answers {sort} requests with back-to-front indices.
import { sortByDepth } from './splat.js';
let pos = new Float32Array(3 << 16), n = 0;
onmessage = (e) => {
  const m = e.data;
  if (m.add) {
    const need = (n + m.add.length / 3) * 3;
    if (need > pos.length) { const p = new Float32Array(Math.max(need, pos.length * 2)); p.set(pos.subarray(0, n * 3)); pos = p; }
    pos.set(m.add, n * 3); n += m.add.length / 3;
  } else if (m.sort) {
    const idx = sortByDepth(pos, n, m.cam, m.fwd, m.near, m.far);
    postMessage({ idx, seq: m.seq, count: n }, [idx.buffer]);
  }
};
