// Pure functions shared by the page, the sort worker and test.mjs.
export const BYTES = 32;

// .splat: pos f32x3, scale f32x3, rgba u8x4, quat u8x4 (w,x,y,z; (b-128)/128). Little endian.
export function parseSplats(bytes) {
  const n = Math.floor(bytes.byteLength / BYTES);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, n * BYTES);
  const pos = new Float32Array(n * 3), scale = new Float32Array(n * 3);
  const rgba = new Uint8Array(n * 4), rot = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    const o = i * BYTES;
    for (let k = 0; k < 3; k++) {
      pos[i * 3 + k] = dv.getFloat32(o + 4 * k, true);
      scale[i * 3 + k] = dv.getFloat32(o + 12 + 4 * k, true);
    }
    for (let k = 0; k < 4; k++) {
      rgba[i * 4 + k] = dv.getUint8(o + 24 + k);
      rot[i * 4 + k] = (dv.getUint8(o + 28 + k) - 128) / 128;
    }
  }
  return { n, pos, scale, rgba, rot };
}

export function encodeSplats(list) { // list of {pos,scale,rgba,rot:[w,x,y,z] floats}
  const u = new Uint8Array(list.length * BYTES), dv = new DataView(u.buffer);
  list.forEach((s, i) => {
    const o = i * BYTES;
    for (let k = 0; k < 3; k++) { dv.setFloat32(o + 4 * k, s.pos[k], true); dv.setFloat32(o + 12 + 4 * k, s.scale[k], true); }
    for (let k = 0; k < 4; k++) {
      dv.setUint8(o + 24 + k, s.rgba[k]);
      dv.setUint8(o + 28 + k, Math.max(0, Math.min(255, Math.round(s.rot[k] * 128 + 128))));
    }
  });
  return u;
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(...a); return a.map((x) => x / l); };

// Back-to-front order of splats in front of the camera. 16-bit counting sort over
// [min,max] of visible depth; stable, so equal keys keep index order.
// shortcut: depths closer than (max-min)/65535 share a bucket and keep index order, fine for rendering.
export function sortByDepth(pos, n, cam, fwd, near = 0.05, far = 500) {
  const depth = new Float32Array(n);
  let mn = Infinity, mx = -Infinity, vis = 0;
  for (let i = 0; i < n; i++) {
    const d = fwd[0] * (pos[i * 3] - cam[0]) + fwd[1] * (pos[i * 3 + 1] - cam[1]) + fwd[2] * (pos[i * 3 + 2] - cam[2]);
    depth[i] = d;
    if (d >= near && d <= far) { vis++; if (d < mn) mn = d; if (d > mx) mx = d; }
  }
  if (!vis) return new Uint32Array(0);
  const k = 65535 / Math.max(mx - mn, 1e-9);
  const keys = new Uint16Array(n), cnt = new Uint32Array(65537);
  for (let i = 0; i < n; i++) {
    const d = depth[i];
    if (d < near || d > far) continue;
    const key = 65535 - Math.min(65535, ((d - mn) * k) | 0); // far = small key
    keys[i] = key; cnt[key + 1]++;
  }
  for (let i = 0; i < 65536; i++) cnt[i + 1] += cnt[i];
  const out = new Uint32Array(vis);
  for (let i = 0; i < n; i++) {
    const d = depth[i];
    if (d < near || d > far) continue;
    out[cnt[keys[i]]++] = i;
  }
  return out;
}

const UPS = { 'y': [0, 1, 0], '-y': [0, -1, 0], 'z': [0, 0, 1], '-z': [0, 0, -1] };
const FWD0 = { 'y': [0, 0, -1], '-y': [0, 0, 1], 'z': [0, 1, 0], '-z': [0, 1, 0] };
export function basis(up, yaw, pitch) { // angles in radians; yaw>0 turns right, pitch>0 looks up
  const U = UPS[up], f0 = FWD0[up], r0 = norm(cross(f0, U));
  const g = f0.map((x, i) => Math.cos(yaw) * x + Math.sin(yaw) * r0[i]); // ground-plane forward
  const gr = norm(cross(g, U));
  const fwd = g.map((x, i) => Math.cos(pitch) * x + Math.sin(pitch) * U[i]);
  const right = norm(cross(fwd, U));
  return { fwd, right, camUp: cross(right, fwd), ground: g, groundRight: gr, U };
}

// Column-major view matrix, OpenGL convention (camera looks down -z).
export function viewMatrix(pos, b) {
  const r = b.right, u = b.camUp, f = b.fwd;
  return new Float32Array([r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0,
    -dot(r, pos), -dot(u, pos), dot(f, pos), 1]);
}
export function projMatrix(fovY, aspect, near, far) {
  const t = 1 / Math.tan(fovY / 2);
  return new Float32Array([t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0]);
}

// 2D screen covariance [a,b,c] (pixels^2, y up) of a splat: J W Sigma W^T J^T + lowpass on the diagonal.
// W = row-major 3x3 world->view rotation, t = splat centre in view space (z<0 in front).
export function projectCov(scale, q, W, t, focal, lowpass = 0.3) {
  const [w, x, y, z] = norm(q);
  const R = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
  const M = R.map((v, i) => v * scale[i % 3]); // R * diag(s)
  const d = -t[2];
  const J = [[focal / d, 0, focal * t[0] / (d * d)], [0, focal / d, focal * t[1] / (d * d)]];
  const T = J.map((j) => [0, 1, 2].map((c) => j[0] * W[c] + j[1] * W[3 + c] + j[2] * W[6 + c])); // J*W
  const TM = T.map((r) => [0, 1, 2].map((c) => r[0] * M[c] + r[1] * M[3 + c] + r[2] * M[6 + c])); // T*M
  return [dot(TM[0], TM[0]) + lowpass, dot(TM[0], TM[1]), dot(TM[1], TM[1]) + lowpass];
}
