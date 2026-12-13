import sys, numpy as np, cv2, importlib.util
from PIL import Image
sys.path.insert(0, '../popfig'); import masks
sys.argv = ['x']
sp = importlib.util.spec_from_file_location("mp", "../pop/make_pop.py"); mp = importlib.util.module_from_spec(sp); sp.loader.exec_module(mp)
OUT = 'out/'; N = 1000
STRICT = False
CLOTH = {'mere': ('pct', 52), 'grand-pere': ('pct', 52), 'grand-mere': ('adapt', 0)}
LINE = [9, 8.0]
INK = np.array([20, 17, 26], np.float32)

# palettes inspired by the reference (4 panels, different hues/saturations)
PAL = [
 dict(bg=(214, 38, 96),  hair=(246, 196, 208), skin=(200, 36, 34),  cloth=(86, 70, 168), lips=(250, 214, 60),  shade=(120, 90, 200)),
 dict(bg=(150, 200, 236), hair=(250, 226, 36),  skin=(240, 184, 202), cloth=(24, 70, 160),  lips=(214, 24, 40),   shade=(70, 130, 215)),
 dict(bg=(240, 138, 36),  hair=(250, 222, 48),  skin=(236, 170, 188), cloth=(20, 150, 168), lips=(214, 24, 40),   shade=(70, 130, 215)),
 dict(bg=(40, 104, 132),  hair=(188, 214, 204), skin=(244, 40, 140),  cloth=(22, 40, 70),   lips=(30, 28, 40),    shade=(120, 120, 140)),
]

def ell(shape, c, r):
    m = np.zeros(shape[:2], np.uint8); cv2.ellipse(m, (int(c[0]), int(c[1])), (int(r[0]), int(r[1])), 0, 0, 360, 255, -1); return m > 0
def polym(shape, pts):
    m = np.zeros(shape[:2], np.uint8); cv2.fillPoly(m, [np.array(pts, np.int32)], 255); return m > 0

def regions(name, shape):
    h, w = shape[:2]; yy, xx = np.mgrid[0:h, 0:w]
    if name == 'grand-pere':
        face = polym(shape, [(262,150),(285,118),(330,102),(372,106),(395,125),(402,165),(412,205),(420,225),(412,250),(400,270),(385,295),(365,313),(335,322),(305,315),(285,295),(268,270),(256,245),(244,238),(238,220),(250,205),(256,175)]); neck = polym(shape, [(288, 290), (374, 290), (368, 322), (332, 350), (298, 322)])
        hair_lim = yy < 262; cloth_y = ~hair_lim
        lipbox = (xx > 296) & (xx < 366) & (yy > 246) & (yy < 270)
    elif name == 'grand-mere':
        face = polym(shape, [(112,140),(150,134),(200,132),(235,134),(258,142),(262,170),(262,210),(255,240),(240,265),(215,283),(180,282),(150,270),(125,245),(112,215),(108,175)]); neck = polym(shape, [(148,278),(232,272),(224,310),(205,350),(185,386),(165,350),(150,310)])
        hm, bm = masks.LAST; hair_lim = hm & ~bm; cloth_y = ~hair_lim
        lipbox = (xx > 150) & (xx < 225) & (yy > 218) & (yy < 244)
    else:
        face = polym(shape, [(198,92),(225,86),(262,88),(288,98),(290,125),(286,150),(284,180),(274,208),(258,230),(235,242),(210,236),(192,214),(181,190),(181,160),(184,135),(190,118),(196,104)]); neck = np.zeros((h, w), bool)
        hm, bm = masks.LAST; hair_lim = hm & ~bm; cloth_y = ~hair_lim
        lipbox = (xx > 205) & (xx < 256) & (yy > 186) & (yy < 214)
    return face, neck, hair_lim, cloth_y, lipbox

def run(name, spec, maskfn, ratio, seed, box=None, osz=None, pals=None):
    rs = np.random.RandomState(seed)
    rgb = mp.load(spec['f']); ih, iw = rgb.shape[:2]
    m = maskfn(rgb)
    face, neck, hair_lim, cloth_y, lipbox = regions(name, rgb.shape)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    med = np.median(g[face & (m > 0)]);
    # square crop around the face, top aligned
    if box is None:
        side = min(iw, ih); fx, fy, fw, fh = spec['face']; cx = fx + fw / 2
        x0 = int(np.clip(cx - side / 2, 0, iw - side)); box = (x0, 0, side, side); osz = (N, N)
    bx, by, bw, bh = box; OW, OH = osz; f = OW / bw
    M0 = np.float32([[f, 0, -bx * f], [0, f, -by * f]])
    def up(a, interp=cv2.INTER_CUBIC): return cv2.warpAffine(a, M0, (OW, OH), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    G = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(4, 4)).apply(up(g)).astype(np.float32)
    M = up(m, cv2.INTER_LINEAR).astype(np.float32) / 255; M = cv2.GaussianBlur(M, (0, 0), 1.2 * f / 2); M = (M > 0.5); M = cv2.erode(M.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    face_, neck_, hair_, cloth_, lip_ = [up(a.astype(np.uint8) * 255, cv2.INTER_LINEAR) > 127 for a in (face, neck, hair_lim, cloth_y, lipbox)]
    # ink = dark shadows + fine lines (black silkscreen layer)
    sig = max(1.5, 0.55 * f)
    Gs = cv2.GaussianBlur(G, (0, 0), sig); Gm = np.median(Gs[face_ & M]) if (face_ & M).any() else med
    dark = np.clip((Gm * ratio - Gs) / 14.0 + 0.5, 0, 1)
    dog = cv2.GaussianBlur(G, (0, 0), sig * 0.8) - cv2.GaussianBlur(G, (0, 0), sig * 2.4)
    line = np.clip((-dog - LINE[0]) / LINE[1], 0, 1)
    cl = M & ~((face_ | neck_) & M) & ~(M & ~(face_ | neck_) & hair_)
    mode, p = CLOTH.get(name, ('none', 0))
    if mode == 'pct' and cl.any():
        thr = np.percentile(Gs[cl], p); dark = np.where(cl, np.clip((thr - Gs) / 14.0 + 0.5, 0, 1), dark)
    elif mode == 'adapt' and cl.any():
        lm = cv2.GaussianBlur(Gs, (0, 0), 7 * f); dark = np.where(cl, np.clip((lm * 0.94 - Gs) / 6.0 + 0.5, 0, 1), dark)
    if mode != 'none': line = np.where(cl, np.clip((-dog - 5) / 6.0, 0, 1), line)
    ink = np.maximum(dark, line * 0.9)
    # silkscreen roughness
    n1 = cv2.GaussianBlur(rs.rand(OH, OW).astype(np.float32), (0, 0), 0.5 * f); n1 = (n1 - n1.mean()) / n1.std()
    n2 = cv2.GaussianBlur(rs.rand(OH, OW).astype(np.float32), (0, 0), 1.5 * f); n2 = (n2 - n2.mean()) / n2.std()
    inkb = (cv2.GaussianBlur(ink, (0, 0), 1.2) + 0.09 * n1 + 0.06 * n2 > 0.5).astype(np.float32)
    inkb[(rs.rand(OH, OW) < 0.0009 * 4 / f / f * 1.0)] = 0
    inkb = inkb * M
    # lips: mid-dark pixels inside the lip box
    lips = lip_ & face_ & M & (Gs < Gm * 0.93) & (inkb < 0.5) if name != 'mere' else lip_ & face_ & (Gs < Gm * 0.92)
    lips = cv2.morphologyEx(lips.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    nl, ll, sl, _ = cv2.connectedComponentsWithStats(lips)
    keep = [i for i in range(1, nl) if sl[i, cv2.CC_STAT_AREA] > 0.0012 * OW * OH]
    lips = np.isin(ll, keep)
    # region label map
    skin = (face_ | neck_) & M
    hair = M & ~skin & hair_
    cloth = M & ~skin & ~hair
    outs = []
    for k, P in enumerate(pals or PAL):
        dx, dy = (9, 6) if k % 2 == 0 else (-8, 7); dx, dy = 0, 0
        col = np.zeros((OH, OW, 3), np.float32); col[:] = P['bg']
        layer = np.zeros((OH, OW, 3), np.float32)
        layer[hair] = P['hair']; layer[cloth] = P['cloth']; layer[skin] = P['skin']; layer[lips & M] = P['lips']
        cov = (hair | cloth | skin).astype(np.float32)
        # misregistered colour plates + rough edges
        T = np.float32([[1, 0, dx], [0, 1, dy]])
        cov = cv2.warpAffine(cov, T, (OW, OH)); layer = cv2.warpAffine(layer, T, (OW, OH))
        cov = (cv2.GaussianBlur(cov, (0, 0), 1.0) + 0.08 * n2 > 0.5).astype(np.float32)[..., None]
        img = col * (1 - cov) + layer * cov
        # light paper grain
        img = img * (1 + 0.025 * n1[..., None])
        a = cv2.GaussianBlur(inkb, (0, 0), 0.7)[..., None]
        img = img * (1 - a) + INK * a
        outs.append(np.clip(img, 0, 255).astype(np.uint8))
    return outs

SPEC = mp.PEOPLE
if __name__ == '__main__':
    JOBS = [('grand-mere', lambda r: mp.person_mask(r, SPEC['grand-mere']['face'], dict(SPEC['grand-mere'])), 0.62),
            ('mere', masks.mask_mere2, 0.66), ('grand-pere', masks.mask_gp, 0.66)]
    import os; os.makedirs(OUT, exist_ok=True)
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    for name, fn, ratio in JOBS:
        o = run(name, SPEC[name], fn, ratio, SPEC[name]['seed'])
        g = 24; S = np.full((2 * N + 3 * g, 2 * N + 3 * g, 3), 255, np.uint8)
        for i, im in enumerate(o):
            Image.fromarray(im).save(f'{OUT}{name}-portrait-{i+1}.png')
            r, c = divmod(i, 2); S[g + r * (N + g):g + r * (N + g) + N, g + c * (N + g):g + c * (N + g) + N] = im
        Image.fromarray(S).save(f'{OUT}{name}-planche-4.png'); print('ok', name)
    