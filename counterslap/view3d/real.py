# Real-scene shots. Serves this folder on 8831 and the asset folder (with CORS) on 8832. Run under the heavy lock.
import sys, os, glob, math, subprocess, time, json
sys.path.insert(0, os.path.expanduser('~/.local/lib/python3.12/site-packages'))
from playwright.sync_api import sync_playwright
HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.expanduser('~/cs2-agents/counterslap-assets'); D = os.path.join(A, 'street-intersection'); S = os.path.join(A, 'shots'); os.makedirs(S, exist_ok=True)
exe = sorted(glob.glob(os.path.expanduser('~/Library/Caches/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell')),
             key=lambda p: int(p.split('chromium_headless_shell-')[1].split('/')[0]))[-1]
# road_z: 10th percentile z of opaque splats within 0.02 of (0.186,-0.397)
import struct
raw = open(os.path.join(D, 'street.splat'), 'rb').read(); n = len(raw) // 32
zs = []; 
for i in range(n):
    x, y, z = struct.unpack_from('<3f', raw, i * 32)
    if raw[i * 32 + 27] >= 200 and (x - .186) ** 2 + (y + .397) ** 2 < .02 ** 2: zs.append(z)
zs.sort(); road = zs[int(len(zs) * .1)]; print('road_z', road, 'from', len(zs)); del raw
U = 0.02  # scene units per metre (1 unit ~ 50 m)
def look(p, t):
    d = [t[i] - p[i] for i in range(3)]; l = math.sqrt(sum(x * x for x in d))
    return math.degrees(math.atan2(d[0], d[1])), math.degrees(math.asin(d[2] / l))  # up=z: fwd0=+y, right=+x
h = road + 0.032
poses = [([0.186, -0.397, -0.004], [0.186, 0.033, -0.007], 42), ([0.186, -0.397, h], None, 60),
         ([0.085, 0.256, h], [-0.146, 0.618, h], 60), ([0.135, 0.211, h], [-0.010, 0.360, road + 0.02], 60)]
srv1 = subprocess.Popen([sys.executable, '-m', 'http.server', '8831', '--bind', '127.0.0.1'], cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
code = ("import http.server as h\nclass H(h.SimpleHTTPRequestHandler):\n def end_headers(s):\n  s.send_header('Access-Control-Allow-Origin','*');super().end_headers()\n"
        "h.test(H,port=8832,bind='127.0.0.1')")
srv2 = subprocess.Popen([sys.executable, '-c', code], cwd=D, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
lines = []; rc = 0
try:
    time.sleep(1)
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=exe, args=['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'])
        for k, (pos, tgt, fov) in enumerate(poses, 1):
            yaw, pitch = look(pos, tgt) if tgt else (0.0, 0.0)
            qs = f"?scene=http://127.0.0.1:8832/street.splat&up=z&scale={U}&fov={fov}&pos={pos[0]},{pos[1]},{pos[2]}&yaw={yaw:.3f}&pitch={pitch:.3f}"
            pg = br.new_page(viewport={'width': 1920, 'height': 1080}, device_scale_factor=1)
            errs = []; pg.on('console', lambda m: errs.append(m.text) if m.type == 'error' else None)
            pg.goto('http://127.0.0.1:8831/index.html' + qs)
            pg.wait_for_function('window.__v && __v.ready && __v.count == %d' % n, timeout=300000)
            pg.wait_for_function('__v.sorted', timeout=60000)
            pg.screenshot(path=os.path.join(S, f'pose{k}.png'))
            if k == 2:
                print('renderer', pg.evaluate("(()=>{const g=__v.gl,e=g.getExtension('WEBGL_debug_renderer_info');return e?g.getParameter(e.UNMASKED_RENDERER_WEBGL):g.getParameter(g.RENDERER)})()"))
                f0 = pg.evaluate('__v.frames'); acc = []
                while len(acc) < 120:
                    f1, ms = pg.evaluate('[__v.frames, __v.lastFrameMs]')
                    if f1 != f0: acc.append(ms); f0 = f1
                    else: pg.wait_for_timeout(5)
                print('mean lastFrameMs over 120 frames', sum(acc) / 120)
            print('pose', k, 'count', pg.evaluate('__v.count'), 'sorted', pg.evaluate('__v.sorted'), 'errors', errs)
            lines.append(f'pose{k}: {qs}')
            pg.close()
        br.close()
    open(os.path.join(S, 'poses.txt'), 'w').write('\n'.join(lines) + '\n')
except Exception as e:
    print('ERR', e); rc = 1
finally:
    srv1.kill(); srv2.kill(); srv1.wait(); srv2.wait()
sys.exit(rc)
