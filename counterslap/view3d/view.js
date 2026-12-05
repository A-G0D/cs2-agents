import { BYTES, parseSplats, basis, viewMatrix, projMatrix } from './splat.js';

const q = new URLSearchParams(location.search);
const up = ['y', '-y', 'z', '-z'].includes(q.get('up')) ? q.get('up') : '-y';
const unit = parseFloat(q.get('scale')) || 1; // scale = scene units per metre
const FOV = (parseFloat(q.get('fov')) || 60) * Math.PI / 180, NEAR = 0.05 * unit, FAR = 500 * unit; // near/far in metres, scaled
const pose = { pos: (q.get('pos') || '0,0,0').split(',').map(Number), yaw: (parseFloat(q.get('yaw')) || 0) * Math.PI / 180, pitch: (parseFloat(q.get('pitch')) || 0) * Math.PI / 180 };
if (pose.pos.length !== 3 || pose.pos.some(isNaN)) pose.pos = [0, 0, 0];

const canvas = document.getElementById('c');
const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, powerPreference: 'high-performance' });
const v = window.__v = { ready: false, count: 0, frames: 0, lastFrameMs: 0, gl, pose: () => ({ pos: pose.pos.slice(), yaw: pose.yaw * 180 / Math.PI, pitch: pose.pitch * 180 / Math.PI, up }),
  setPose(p, yaw, pitch) { pose.pos = p.slice(); pose.yaw = yaw * Math.PI / 180; pose.pitch = pitch * Math.PI / 180; },
  get sorted() { return sortedOnce && !busy && !needSort(); } };
let sortedOnce = false, busy = false;

const VS = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
uniform usampler2D u_data; uniform mat4 u_view, u_proj; uniform vec2 u_vp; uniform float u_f, u_near;
in vec2 a_corner; in uint a_index;
out vec4 v_col; out vec2 v_pos;
void main() {
  int i = int(a_index);
  ivec2 tc = ivec2((i & 1023) * 2, i >> 10);
  uvec4 t0 = texelFetch(u_data, tc, 0), t1 = texelFetch(u_data, tc + ivec2(1, 0), 0);
  vec3 p = uintBitsToFloat(t0.xyz), s = vec3(uintBitsToFloat(t0.w), uintBitsToFloat(t1.x), uintBitsToFloat(t1.y));
  v_col = vec4(t1.z & 255u, (t1.z >> 8) & 255u, (t1.z >> 16) & 255u, t1.z >> 24) / 255.0;
  vec4 q = normalize(vec4(t1.w & 255u, (t1.w >> 8) & 255u, (t1.w >> 16) & 255u, t1.w >> 24) - 128.0); // w,x,y,z
  vec4 cam = u_view * vec4(p, 1.0);
  float d = -cam.z;
  vec4 clip = u_proj * cam;
  if (d < u_near || abs(clip.x) > 1.3 * clip.w || abs(clip.y) > 1.3 * clip.w) { gl_Position = vec4(0., 0., 2., 1.); return; }
  float w = q.x, x = q.y, y = q.z, z = q.w;
  mat3 R = mat3(1. - 2. * (y*y + z*z), 2. * (x*y + w*z), 2. * (x*z - w*y),
                2. * (x*y - w*z), 1. - 2. * (x*x + z*z), 2. * (y*z + w*x),
                2. * (x*z + w*y), 2. * (y*z - w*x), 1. - 2. * (x*x + y*y)); // columns
  mat3 M = mat3(R[0] * s.x, R[1] * s.y, R[2] * s.z);
  mat3 Sig = M * transpose(M);
  mat3 Wm = mat3(u_view);
  vec3 t0r = transpose(Wm) * vec3(u_f / d, 0., u_f * cam.x / (d * d));
  vec3 t1r = transpose(Wm) * vec3(0., u_f / d, u_f * cam.y / (d * d));
  float a = dot(t0r, Sig * t0r) + 0.3, b = dot(t0r, Sig * t1r), c = dot(t1r, Sig * t1r) + 0.3;
  float mid = 0.5 * (a + c), rad = sqrt(max(mid * mid - (a * c - b * b), 0.0));
  float l1 = mid + rad, l2 = max(mid - rad, 0.1);
  vec2 v1 = abs(b) < 1e-7 ? (a >= c ? vec2(1., 0.) : vec2(0., 1.)) : normalize(vec2(b, l1 - a));
  vec2 v2 = vec2(v1.y, -v1.x);
  vec2 off = a_corner.x * 3. * sqrt(l1) * v1 + a_corner.y * 3. * sqrt(l2) * v2; // 3 sigma, pixels
  gl_Position = vec4(clip.xy + off * 2. / u_vp * clip.w, clip.zw);
  v_pos = a_corner * 3.; // sigma units
}`;
const FS = `#version 300 es
precision highp float;
in vec4 v_col; in vec2 v_pos; out vec4 o;
void main() {
  float al = v_col.a * exp(-0.5 * dot(v_pos, v_pos));
  if (al < 1. / 255.) discard;
  o = vec4(v_col.rgb * al, al);
}`;
function prog() {
  const mk = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o)); return o; };
  const p = gl.createProgram(); gl.attachShader(p, mk(gl.VERTEX_SHADER, VS)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); return p;
}
const P = prog(); gl.useProgram(P);
const U = (n) => gl.getUniformLocation(P, n);
const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
const cb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cb);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
const ac = gl.getAttribLocation(P, 'a_corner'); gl.enableVertexAttribArray(ac); gl.vertexAttribPointer(ac, 2, gl.FLOAT, false, 0, 0);
const ib = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, ib);
const ai = gl.getAttribLocation(P, 'a_index'); gl.enableVertexAttribArray(ai); gl.vertexAttribIPointer(ai, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(ai, 1);
gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.disable(gl.DEPTH_TEST);
gl.clearColor(0, 0, 0, 1);

// Data texture: the raw 32-byte records, 2 RGBA32UI texels per splat, 1024 splats per row.
let cap = 0, cpu = null, tex = null, loaded = 0, uploaded = 0, sent = 0, visible = 0, done = false;
function alloc(maxSplats) {
  cap = Math.ceil(maxSplats / 1024) * 1024; cpu = new Uint8Array(cap * BYTES);
  tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32UI, 2048, Math.ceil(cap / 1024));
  for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
  gl.uniform1i(U('u_data'), 0);
}

const worker = new Worker('sort.js', { type: 'module' });
let req = null, seq = 0; // last requested {pos, fwd, count}
worker.onmessage = (e) => {
  busy = false;
  gl.bindBuffer(gl.ARRAY_BUFFER, ib); gl.bufferData(gl.ARRAY_BUFFER, e.data.idx, gl.DYNAMIC_DRAW);
  visible = e.data.idx.length; sortedOnce = true;
};
function needSort() {
  if (!req || req.count !== loaded) return loaded > 0;
  const b = basis(up, pose.yaw, pose.pitch).fwd;
  const dd = pose.pos.reduce((s, x, i) => s + (x - req.pos[i]) ** 2, 0);
  return dd > 1e-8 || b[0] * req.fwd[0] + b[1] * req.fwd[1] + b[2] * req.fwd[2] < 0.999999;
}
function flush() { // upload newly streamed splats and hand their positions to the worker
  if (loaded === sent) return;
  const r0 = Math.floor(uploaded / 1024), r1 = Math.ceil(loaded / 1024);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, r0, 2048, r1 - r0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, new Uint32Array(cpu.buffer, r0 * 1024 * BYTES, (r1 - r0) * 2048 * 4));
  const add = parseSplats(cpu.subarray(sent * BYTES, loaded * BYTES)).pos;
  worker.postMessage({ add }, [add.buffer]);
  uploaded = sent = loaded; v.count = loaded;
}

async function load(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error('scene fetch ' + res.status);
  // shortcut: without Content-Length the texture is sized for 4M splats (128 MB); raise if a bigger scene shows up.
  alloc(Math.max(1, Math.ceil((+res.headers.get('content-length') || 4194304 * BYTES) / BYTES)));
  const rd = res.body.getReader(); let fill = 0; // fill = bytes in cpu
  for (;;) {
    const { value, done: d } = await rd.read();
    if (d) break;
    const take = Math.min(value.length, cpu.length - fill);
    cpu.set(value.subarray(0, take), fill); fill += take;
    loaded = Math.floor(fill / BYTES);
  }
  done = true;
}

const keys = new Set(); let drag = false;
addEventListener('keydown', (e) => keys.add(e.code)); addEventListener('keyup', (e) => keys.delete(e.code));
canvas.addEventListener('click', () => canvas.requestPointerLock && canvas.requestPointerLock());
addEventListener('mousemove', (e) => {
  if (document.pointerLockElement !== canvas) return;
  pose.yaw += e.movementX * 0.0025; pose.pitch = Math.max(-1.5, Math.min(1.5, pose.pitch - e.movementY * 0.0025));
});

let last = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  const b0 = basis(up, pose.yaw, pose.pitch);
  const sp = (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 1.2 : 4) * unit * dt; // metres/s
  const mv = (keys.has('KeyW') ? 1 : 0) - (keys.has('KeyS') ? 1 : 0), st = (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0);
  for (let i = 0; i < 3; i++) pose.pos[i] += sp * (mv * b0.ground[i] + st * b0.groundRight[i]);

  const dpr = Math.min(2, devicePixelRatio || 1);
  const W = Math.max(1, Math.round(innerWidth * dpr)), H = Math.max(1, Math.round(innerHeight * dpr));
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  gl.viewport(0, 0, W, H);
  if (tex) flush();
  const b = basis(up, pose.yaw, pose.pitch);
  if (!busy && needSort()) {
    req = { pos: pose.pos.slice(), fwd: b.fwd, count: loaded }; busy = true;
    worker.postMessage({ sort: 1, cam: req.pos, fwd: req.fwd, near: NEAR, far: FAR, seq: ++seq });
  }
  const t0 = performance.now();
  gl.clear(gl.COLOR_BUFFER_BIT);
  if (visible) {
    gl.uniformMatrix4fv(U('u_view'), false, viewMatrix(pose.pos, b));
    gl.uniformMatrix4fv(U('u_proj'), false, projMatrix(FOV, W / H, NEAR, FAR));
    gl.uniform2f(U('u_vp'), W, H); gl.uniform1f(U('u_near'), NEAR); gl.uniform1f(U('u_f'), (H / 2) / Math.tan(FOV / 2));
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, ib);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, visible);
    gl.finish(); // so lastFrameMs includes GPU time
  }
  v.lastFrameMs = performance.now() - t0; v.frames++;
  if (done && sortedOnce && !busy && !needSort() && !v.ready && v.frames > 1) v.ready = true;
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
const scene = q.get('scene');
if (scene) load(scene).catch((e) => console.error(e));
