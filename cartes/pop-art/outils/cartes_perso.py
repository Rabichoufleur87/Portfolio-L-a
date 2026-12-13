import cv2, numpy as np, os, sys
from PIL import Image
name, img = sys.argv[1], sys.argv[2]
import wh_lib as W
im = cv2.cvtColor(cv2.imread(img), cv2.COLOR_BGR2RGB)
src = cv2.cvtColor(cv2.imread(f'../popfig/src-{name}.png'), cv2.COLOR_BGR2GRAY)
nonw = im.min(2) < 245; ys, xs = np.where(nonw); print('bbox', xs.min(), xs.max(), ys.min(), ys.max())
cells = [('hg', (684, 153, 954, 537)), ('hd', (954, 153, 1237, 537)), ('bg', (684, 537, 957, 930)), ('bd', (957, 537, 1237, 930))]
K = 3; od = f'out3/{name}'; os.makedirs(od, exist_ok=True)
canvas = np.full((1080 * K, 1920 * K, 3), 255, np.uint8)
spec = W.SPEC[name]
mf = {'grand-pere': W.masks.mask_gp, 'grand-mere': W.masks.mask_gm2}[name]
ratio = {'grand-pere': float(os.environ.get('R', 0.8)), 'grand-mere': float(os.environ.get('R', 0.82))}[name]
W.STRICT = (name == 'grand-mere')
W.LINE[:] = [float(os.environ.get('L0', 5)), float(os.environ.get('L1', 5))]
for i, (k, (x0, y0, x1, y1)) in enumerate(cells):
    c = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    best = None
    for s in np.arange(0.4, 1.6, 0.01):
        S = cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if S.shape[0] < c.shape[0] or S.shape[1] < c.shape[1]: continue
        r = cv2.matchTemplate(S, c, cv2.TM_CCOEFF_NORMED); _, mv, _, ml = cv2.minMaxLoc(r)
        if best is None or mv > best[0]: best = (mv, s, ml)
    mv, s, ml = best; print(k, round(mv, 3), round(s, 2), ml)
    box = (ml[0] / s, ml[1] / s, c.shape[1] / s, c.shape[0] / s)
    osz = ((x1 - x0) * K, (y1 - y0) * K)
    out = W.run(name, spec, mf, ratio, spec['seed'], box=box, osz=osz, pals=[W.PAL[i]])[0]
    Image.fromarray(out).save(f'{od}/{name}-carte-{k}.png')
    canvas[y0 * K:y0 * K + out.shape[0], x0 * K:x0 * K + out.shape[1]] = out
Image.fromarray(canvas).save(f'{od}/{name}-carte-1920x1080-x3.png')
Image.fromarray(canvas[153 * K:930 * K, 684 * K:1237 * K]).save(f'{od}/{name}-carte-grille.png')
