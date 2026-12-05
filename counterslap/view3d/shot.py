# Headless render check. Run under the heavy lock (see brief). Serves this folder on 127.0.0.1:8831.
import sys, os, glob, math, subprocess, time
sys.path.insert(0, os.path.expanduser('~/.local/lib/python3.12/site-packages'))
from playwright.sync_api import sync_playwright
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
exe = sorted(glob.glob(os.path.expanduser('~/Library/Caches/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell')),
             key=lambda p: int(p.split('chromium_headless_shell-')[1].split('/')[0]))[-1]
BASE = 'http://127.0.0.1:8831/index.html'
fails = []
def check(name, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + name + (' ' + str(info) if info != '' else '')); 
    if not ok: fails.append(name)

def centroid(img, pred):
    sx = sy = sw = 0
    for y in range(img.height):
        for x in range(img.width):
            r, g, b = img.getpixel((x, y))[:3]
            if pred(r, g, b): sx += x * g; sy += y * g; sw += g
    return (sx / sw, sy / sw) if sw else None

srv = subprocess.Popen([sys.executable, '-m', 'http.server', '8831', '--bind', '127.0.0.1'], cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    time.sleep(1)
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=exe, args=['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'])
        pg = br.new_page(viewport={'width': 1920, 'height': 1080}, device_scale_factor=1)
        errs = []
        pg.on('console', lambda m: errs.append(m.text) if m.type == 'error' else None)
        pg.on('pageerror', lambda e: errs.append(str(e)))
        pg.goto(BASE + '?scene=fixtures/basic.splat')
        pg.wait_for_function('window.__v && __v.ready', timeout=30000)
        print('renderer', pg.evaluate("(()=>{const g=__v.gl,e=g.getExtension('WEBGL_debug_renderer_info');return e?g.getParameter(e.UNMASKED_RENDERER_WEBGL):g.getParameter(g.RENDERER)})()"))
        pg.screenshot(path=os.path.join(OUT, 'front.png'))
        im = Image.open(os.path.join(OUT, 'front.png')).convert('RGB'); c = im.getpixel((960, 540))
        check('centre red front', c[0] > 200 and c[2] < 60, c)
        f = 540 / math.tan(math.pi / 6); want = (960 - f * math.tan(math.pi / 6) * 1.0, 540)  # x=-5,d=8.66 -> tan30
        gc = centroid(im, lambda r, g, b: g > 60 and r < 40 and b < 40)
        check('green centroid within 3px', gc is not None and abs(gc[0] - want[0]) <= 3 and abs(gc[1] - want[1]) <= 3, f'got {gc} want {want}')
        f0 = pg.evaluate('__v.frames')
        pg.evaluate('__v.setPose([0,0,6],180,0)')
        pg.wait_for_function(f'__v.sorted && __v.frames > {f0 + 2}', timeout=30000)
        pg.screenshot(path=os.path.join(OUT, 'back.png'))
        c = Image.open(os.path.join(OUT, 'back.png')).convert('RGB').getpixel((960, 540))
        check('centre blue after re-sort', c[2] > 200 and c[0] < 60, c)

        pg2 = br.new_page(viewport={'width': 1920, 'height': 1080}, device_scale_factor=1)
        pg2.on('console', lambda m: errs.append(m.text) if m.type == 'error' else None)
        pg2.on('pageerror', lambda e: errs.append(str(e)))
        pg2.goto(BASE + '?scene=fixtures/random.splat')
        pg2.wait_for_function('window.__v && __v.ready', timeout=60000)
        pg2.screenshot(path=os.path.join(OUT, 'random.png'))
        sorted_, cnt, gle = pg2.evaluate('[__v.sorted, __v.count, __v.gl.getError()]')
        nz = sum(1 for px in Image.open(os.path.join(OUT, 'random.png')).convert('RGB').resize((96, 54)).getdata() if max(px) > 20)
        check('random 200k sorted, no errors', sorted_ and cnt == 200000 and gle == 0 and not errs and nz > 500, f'sorted={sorted_} count={cnt} glError={gle} errors={errs} litcells={nz}')
        br.close()
finally:
    srv.kill(); srv.wait()
print('FAILED' if fails else 'ALL PASS'); sys.exit(1 if fails else 0)
