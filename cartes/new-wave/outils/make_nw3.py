import sys, os, math, random, importlib.util
import cv2
import numpy as np
from PIL import Image, ImageDraw

D = "/tmp/claude-0/s/317799179840/scratchpad/nw/"
OUT = sys.argv[1] if len(sys.argv) > 1 else D + "out3/"
DEBUG = os.environ.get("NW_DEBUG") == "1"
ONLY = [a for a in sys.argv[2:]]

_argv = sys.argv; sys.argv = ["x"]
_sp = importlib.util.spec_from_file_location("nw", D + "make_nw2.py")
nw = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(nw)
sys.argv = _argv

TW, TH, BL = nw.TW, nw.TH, nw.BL
CW, CH = TW + 2 * BL, TH + 2 * BL
PAL = nw.PAL["teal-orange"]

# landmarks placed by hand, in the card canvas (with bleed, 1380 x 1880):
# eyes (left, right), nose tip, mouth centre, chin bottom, face edges (left, right)
LM = {
    "grand-mere": dict(eyeL=(588, 566), eyeR=(862, 598), nose=(690, 735), mouth=(655, 860), chin=(700, 1068), edges=(465, 1035)),
    "mere":       dict(eyeL=(485, 788), eyeR=(852, 780), nose=(700, 1002), mouth=(700, 1155), chin=(705, 1390), edges=(285, 1125)),
    "pere":       dict(eyeL=(522, 612), eyeR=(845, 580), nose=(700, 868), mouth=(745, 992), chin=(740, 1160), edges=(340, 1070)),
}


def ell(m, c, rx, ry, val, ang=0):
    cv2.ellipse(m, (int(c[0]), int(c[1])), (max(1, int(rx)), max(1, int(ry))), ang, 0, 360, val, -1, cv2.LINE_AA)


def stain_mask(shape, lm, seed):
    h, w = shape
    rs = np.random.RandomState(seed)
    eL, eR = lm["eyeL"], lm["eyeR"]
    d = math.hypot(eR[0] - eL[0], eR[1] - eL[1])
    ey = (eL[1] + eR[1]) / 2
    left, right = lm["edges"]
    cx = (left + right) / 2
    top = ey - 0.88 * d
    bot = lm["chin"][1] + 0.06 * d
    cy = (top + bot) / 2
    m = np.zeros((h, w), np.uint8)
    W = right - left
    my = lm["mouth"][1]
    ell(m, (cx, (top + my) / 2 + 0.02 * d), W / 2 * 1.06, (my - top) / 2 + 0.10 * d, 255)    # forehead + cheeks
    ell(m, (cx + 0.02 * d, (my + bot) / 2 - 0.10 * d), W / 2 * 0.84, (bot - my) / 2 + 0.20 * d, 255)   # narrower jaw and chin
    ang = math.degrees(math.atan2(eR[1] - eL[1], eR[0] - eL[0]))
    for e in (eL, eR):                                                                       # small eye openings
        ell(m, e, 0.215 * d, 0.095 * d, 0, ang)
    nose = lm["nose"]
    ell(m, (nose[0], nose[1] - 0.05 * d), 0.10 * d, 0.14 * d, 0)                              # small nose opening
    mo = lm["mouth"]
    ell(m, mo, 0.23 * d, 0.095 * d, 0)                                                       # small mouth opening
    f = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), d * 0.05)

    def noise(sig):
        n = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), sig)
        return (n - n.mean()) / (n.std() + 1e-6)
    near = np.clip(cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), d * 0.30) * 3.2, 0, 1)
    f2 = f + near * (noise(d * 0.16) * 0.17 + noise(d * 0.05) * 0.15 + noise(d * 0.019) * 0.10)
    mk = (f2 > 0.5).astype(np.float32)
    mk = cv2.GaussianBlur(mk, (0, 0), max(1.0, d * 0.012)) > 0.5
    fine = noise(d * 0.016)
    mk &= ~((f > 0.85) & (fine > 2.5))
    mk |= (f > 0.20) & (f < 0.48) & (fine > 1.9) & (near > 0.6)
    return (mk * 255).astype(np.uint8)


def aged(rgb, seed):
    """old print look: soft, faded, warm, misregistered, grainy, with dust, scratches, folds and darker edges"""
    rs = np.random.RandomState(seed)
    rnd = random.Random(seed)
    h, w = rgb.shape[:2]
    img = rgb.astype(np.float32)
    # softness (a mix of sharp and blurred)
    img = img * 0.55 + cv2.GaussianBlur(img, (0, 0), 1.8) * 0.45
    # print misregistration: shift the red channel a few px
    sh = np.roll(img[..., 0], 3, axis=1); sh = np.roll(sh, 2, axis=0); img[..., 0] = sh
    # faded blacks + slight warm cast + reduced contrast
    img = 26 + img * 0.86
    img += np.array([7, 3, -9], np.float32)
    # grain + blotchy paper tone
    img += rs.normal(0, 9.0, (h, w, 1)).astype(np.float32)
    low = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 40)
    img += ((low - low.mean()) / (low.std() + 1e-6) * 5.0)[..., None]
    # vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    img *= (1 - 0.30 * np.clip(r - 0.55, 0, 1) ** 1.6)[..., None]
    img = np.clip(img, 0, 255)
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0)); dr = ImageDraw.Draw(lay)
    # dust: light and dark specks
    for _ in range(260):
        x, y = rnd.uniform(0, w), rnd.uniform(0, h); r_ = abs(rnd.gauss(0, 2.4)) + 0.8
        col = (250, 250, 240, rnd.randint(110, 220)) if rnd.random() < 0.65 else (20, 25, 25, rnd.randint(90, 190))
        dr.ellipse([x - r_, y - r_, x + r_, y + r_], fill=col)
    # a few hairs
    for _ in range(9):
        x, y = rnd.uniform(0, w), rnd.uniform(0, h); pts = [(x, y)]; a = rnd.uniform(0, 6.28)
        for _ in range(8):
            a += rnd.uniform(-0.7, 0.7); x += 14 * math.cos(a); y += 14 * math.sin(a); pts.append((x, y))
        dr.line(pts, fill=(20, 22, 22, 150) if rnd.random() < 0.6 else (245, 245, 235, 150), width=2)
    # vertical scratches
    for _ in range(5):
        x = rnd.uniform(0, w); y0 = rnd.uniform(-100, h * 0.6); L = rnd.uniform(h * 0.2, h * 0.7)
        dr.line([(x, y0), (x + rnd.uniform(-8, 8), y0 + L)], fill=(250, 248, 236, rnd.randint(60, 120)), width=rnd.choice([1, 2]))
    # fold creases (light line with a darker shadow beside it)
    for (x0, y0, x1, y1) in [(w * 0.50, 0, w * 0.505, h), (0, h * 0.52, w, h * 0.515)]:
        dr.line([(x0 + 3, y0 + 3), (x1 + 3, y1 + 3)], fill=(10, 20, 20, 60), width=4)
        dr.line([(x0, y0), (x1, y1)], fill=(250, 248, 236, 85), width=3)
    base = Image.fromarray(img.astype(np.uint8)).convert("RGBA")
    base.alpha_composite(lay.filter(__import__("PIL.ImageFilter", fromlist=["x"]).GaussianBlur(0.8)))
    return base.convert("RGB")


def build(name, spec, seed):
    face = spec["face"]
    im = nw.load(spec["f"])
    if spec["sr"]:
        im = nw.upscale_sr(im); face = tuple(v * 4 for v in face)
    crop, _ = nw.crop_around_face(im, face, CW, CH)
    rgb, g = nw.duotone(crop, PAL["dark"], PAL["light"])
    m = stain_mask(g.shape, LM[name], seed)
    if DEBUG:
        for k, v in LM[name].items():
            pts = [v] if k not in ("edges",) else [(v[0], LM[name]["nose"][1]), (v[1], LM[name]["nose"][1])]
            for p in pts: cv2.circle(rgb, (int(p[0]), int(p[1])), 12, (255, 0, 255), -1)
    sm = cv2.GaussianBlur((m.astype(np.float32) / 255.0), (0, 0), 1.2)[..., None]
    rs = np.random.RandomState(seed + 5)
    mott = cv2.GaussianBlur(rs.rand(*g.shape).astype(np.float32), (0, 0), 14); mott = (mott - mott.mean()) / (mott.std() + 1e-6)
    stain = np.array(PAL["stain"], np.float32)[None, None, :] * (0.84 + 0.13 * g[..., None] + 0.02 * mott[..., None])
    out = rgb * (1 - sm) + stain * sm
    return aged(np.clip(out, 0, 255).astype(np.uint8), seed + 1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for i, (name, spec) in enumerate(nw.PEOPLE.items()):
        if ONLY and name not in ONLY:
            continue
        c = build(name, spec, 11 + i)
        c.save(OUT + f"{name}-newwave-vintage-fond-perdu.png")
        c.crop((BL, BL, BL + TW, BL + TH)).save(OUT + f"{name}-newwave-vintage.png")
        print("ok", name)
