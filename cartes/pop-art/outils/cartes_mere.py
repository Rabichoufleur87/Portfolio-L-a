import cv2, numpy as np, os
from PIL import Image
import wh_lib as W
im = cv2.cvtColor(cv2.imread('/tmp/claude-0/-home-user-Portfolio-L-a/04820583-2ba6-58bc-a9f1-66c0a2eca17b/images/142.png'), cv2.COLOR_BGR2RGB)
src = cv2.cvtColor(cv2.imread('../popfig/src-mere.png'), cv2.COLOR_BGR2GRAY)
cells = [('hg', (684, 153, 954, 537)), ('hd', (954, 153, 1237, 537)), ('bg', (684, 537, 957, 930)), ('bd', (957, 537, 1237, 930))]
K = 3; os.makedirs('out2', exist_ok=True)
canvas = np.full((1080 * K, 1920 * K, 3), 255, np.uint8)
spec = W.SPEC['mere']
for i, (k, (x0, y0, x1, y1)) in enumerate(cells):
    c = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    best = None
    for s in np.arange(1.0, 1.4, 0.01):
        S = cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if S.shape[0] < c.shape[0] or S.shape[1] < c.shape[1]: continue
        r = cv2.matchTemplate(S, c, cv2.TM_CCOEFF_NORMED); _, mv, _, ml = cv2.minMaxLoc(r)
        if best is None or mv > best[0]: best = (mv, s, ml)
    mv, s, ml = best; print(k, round(mv, 3), round(s, 2), ml)
    box = (ml[0] / s, ml[1] / s, c.shape[1] / s, c.shape[0] / s)
    osz = ((x1 - x0) * K, (y1 - y0) * K)
    out = W.run('mere', spec, W.masks.mask_mere2, 0.66, spec['seed'], box=box, osz=osz, pals=[W.PAL[i]] * 1)[0]
    Image.fromarray(out).save(f'out2/mere-carte-{k}.png')
    canvas[y0 * K:y0 * K + out.shape[0], x0 * K:x0 * K + out.shape[1]] = out
Image.fromarray(canvas).save('out2/mere-carte-1920x1080-x3.png')
bx0, by0, bx1, by1 = 684 * K, 153 * K, 1237 * K, 930 * K
Image.fromarray(canvas[by0:by1, bx0:bx1]).save('out2/mere-carte-grille.png')
Image.fromarray(canvas[by0:by1, bx0:bx1]).resize(((bx1 - bx0) // 3, (by1 - by0) // 3)).save('out2/apercu.png')
