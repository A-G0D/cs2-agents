// Writes fixtures/basic.splat and fixtures/random.splat (y-down, right-handed: x right, y down, z forward).
import fs from 'node:fs';
import { encodeSplats } from './splat.js';
const I = [1, 0, 0, 0];
const mk = (pos, s, rgb) => ({ pos, scale: [s, s, s], rgba: [...rgb, 255], rot: I });
const a30 = Math.PI / 6;
export const basic = [
  mk([0, 0, 2], 0.5, [255, 0, 0]), // red, 2 ahead
  mk([0, 0, 4], 0.5, [0, 0, 255]), // blue, 4 ahead, same ray
  mk([-10 * Math.sin(a30), 0, 10 * Math.cos(a30)], 0.4, [0, 255, 0]), // green, 30 deg to the left, range 10
];
let seed = 12345; const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
const random = Array.from({ length: 200000 }, () => ({
  pos: [(rnd() - 0.5) * 40, (rnd() - 0.5) * 10, (rnd() - 0.5) * 40],
  scale: [0.03 + rnd() * 0.15, 0.03 + rnd() * 0.15, 0.03 + rnd() * 0.15],
  rgba: [rnd() * 256, rnd() * 256, rnd() * 256, 100 + rnd() * 155],
  rot: [rnd() + 0.1, rnd() - 0.5, rnd() - 0.5, rnd() - 0.5],
}));
fs.mkdirSync(new URL('./fixtures', import.meta.url), { recursive: true });
fs.writeFileSync(new URL('./fixtures/basic.splat', import.meta.url), encodeSplats(basic));
fs.writeFileSync(new URL('./fixtures/random.splat', import.meta.url), encodeSplats(random));
console.log('fixtures written');
