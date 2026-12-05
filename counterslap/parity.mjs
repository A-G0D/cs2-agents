// usage: node parity.mjs <core.wasm> <policy.bin> <seed> <ticks> [--dump i]; prints "tick hash" per tick (FNV-1a over the raw state bytes).
import { readFileSync } from 'node:fs';
const [wasm, pol, seed, ticks, flag, di] = process.argv.slice(2);
const { instance } = await WebAssembly.instantiate(readFileSync(wasm), { env: {} }); const x = instance.exports, buf = readFileSync(pol);
const pp = x.cs_alloc(buf.length); new Uint8Array(x.memory.buffer, pp, buf.length).set(buf);
const rc = x.cs_init(Number(seed), pp, buf.length); if (rc !== 0) { console.error('cs_init returned ' + rc); process.exit(1); }
const N = 8 + 32 + 1 + 256; // STATE_LEN in core/src/game.rs
for (let i = 0; i < Number(ticks); i++) {
  x.cs_tick((Math.floor(i / 40) % 3) - 1, (Math.floor(i / 70) % 3) - 1, (i % 400) / 64, i % 9 === 0 ? 1 : 0);
  const b = new Uint8Array(x.memory.buffer, x.cs_state(), N * 4); let h = 0x811c9dc5;
  for (const c of b) h = Math.imul(h ^ c, 0x01000193) >>> 0;
  if (flag === '--dump') { if (i === Number(di)) { console.log('dump ' + Buffer.from(b).toString('hex')); break; } } else console.log(i + ' ' + h.toString(16).padStart(8, '0'));
}
