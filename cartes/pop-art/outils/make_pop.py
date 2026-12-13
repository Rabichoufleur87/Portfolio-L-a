import sys, os, math, random
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFilter

IMG = "/tmp/claude-0/-home-user-Portfolio-L-a/04820583-2ba6-58bc-a9f1-66c0a2eca17b/images/"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-0/s/317799179840/scratchpad/pop/out/"
FLAGS = dict(a.split("=") for a in sys.argv[2:] if "=" in a)       # e.g. grand-pere=us mere=fr
ONLY = [a for a in sys.argv[2:] if "=" not in a]

TW, TH, BL = 1260, 1760, 60
W, H = TW + 2 * BL, TH + 2 * BL
EXT = 2 * W                                                         # extended canvas for the side copies

PEOPLE = {
    "grand-mere": dict(f="130.jpg", face=(77, 74, 208, 208), fw=0.30, fcy=0.32, seed=3,
                       bg=(30, 170, 190), left=((60, 18, 70), (238, 92, 40)), right=((50, 20, 90), (214, 60, 150)),
                       stars=[(255, 214, 30), (226, 58, 58), (122, 70, 170), (255, 255, 255), (240, 90, 150), (255, 138, 30)]),
    "mere":       dict(f="131.jpg", face=(163, 87, 140, 140), fw=0.28, fcy=0.32, seed=5,
                       bg=(255, 208, 40), left=((70, 16, 60), (226, 58, 58)), right=((20, 40, 90), (40, 170, 200)),
                       stars=[(226, 58, 58), (122, 70, 170), (40, 170, 200), (255, 255, 255), (240, 90, 150), (255, 138, 30)]),
    "grand-pere": dict(f="129.webp", face=(237, 111, 184, 184), fw=0.27, fcy=0.32, seed=7,
                       bg=(228, 62, 52), left=((24, 40, 90), (40, 180, 190)), right=((70, 20, 90), (150, 90, 200)),
                       stars=[(255, 214, 30), (40, 170, 200), (255, 255, 255), (240, 90, 150), (122, 70, 170), (255, 138, 30)]),
}


DEF = {"grand-mere": "en", "mere": "us", "grand-pere": "us"}


def load(f):
    return np.array(Image.open(IMG + f).convert("RGB"))


def person_mask(rgb, face, spec=None):
    m = _person_mask(rgb, face, spec)
    spec = spec or {}
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   # fill every hole
    f = np.zeros_like(m); cv2.drawContours(f, cs, -1, 255, -1); m = f
    if spec.get('clipw'):
        x, y, fw, fh = face; cx = x + fw / 2
        yy = np.arange(m.shape[0])[:, None]; xx = np.arange(m.shape[1])[None, :]
        keep = (((xx - cx) / (spec["clipw"] * fw)) ** 2 + ((yy - (y + fh * 0.1)) / (fh * 1.12)) ** 2 < 1) | (yy > y + fh * spec.get('clipy', 1.1))
        # rounded head: also limit above by ellipse-ish taper
        m = np.where(keep, m, 0).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:
            k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); m = np.where(lab == k, 255, 0).astype(np.uint8)
    return m


def _person_mask(rgb, face, spec=None):
    spec = spec or {}
    if spec.get('bgcolor') is not None:
        c = np.array(spec['bgcolor'], np.float32)
        bg = rgb.astype(np.float32)
        d = np.linalg.norm(bg - c[None, None, :], axis=2)
        m = (d > spec.get('bgthr', 60)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:
            k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); m = np.where(lab == k, 255, 0).astype(np.uint8)
        return m

    h, w = rgb.shape[:2]
    x, y, fw, fh = face
    gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    gc[: int(h * 0.02), :] = cv2.GC_BGD; gc[:, : int(w * 0.02)] = cv2.GC_BGD; gc[:, int(w * 0.98):] = cv2.GC_BGD
    gc[int(y - fh * 0.35):, int(max(0, x - fw * 0.9)):int(min(w, x + fw * 1.9))] = cv2.GC_PR_FGD
    cv2.ellipse(gc, (int(x + fw / 2), int(y + fh / 2)), (int(fw * 0.42), int(fh * 0.55)), 0, 0, 360, cv2.GC_FGD, -1)
    if spec.get('hair'):
        cv2.ellipse(gc, (int(x + fw / 2), int(y + fh * 0.15)), (int(fw * spec['hair'][0]), int(fh * spec['hair'][1])), 0, 0, 360, cv2.GC_FGD, -1)
    gc[int(h * 0.94):, int(w * 0.3):int(w * 0.7)] = cv2.GC_FGD
    bgd = np.zeros((1, 65)); fgd = np.zeros((1, 65))
    cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gc, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
    m = np.where((gc == 1) | (gc == 3), 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); m = np.where(lab == k, 255, 0).astype(np.uint8)
    return m


def ink_and_alpha(spec):
    """returns ink (0..1) and alpha (0..1) on the extended canvas EXT x H, person centred"""
    rgb = load(spec["f"]); ih, iw = rgb.shape[:2]
    mask = person_mask(rgb, spec["face"], spec)
    fx, fy, fw, fh = spec["face"]
    fcx, fcy = fx + fw / 2, fy + fh / 2
    s = spec["fw"] * W / fw
    ty = spec["fcy"] * H
    tx = EXT / 2
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(4, 4)).apply(g)
    M = np.float32([[s, 0, tx - fcx * s], [0, s, ty - fcy * s]])
    G = cv2.warpAffine(g, M, (EXT, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    A = cv2.warpAffine(mask, M, (EXT, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255.0
    xa, xb = tx - fcx * s, tx + (iw - fcx) * s
    A[:, : max(0, int(xa))] = 0; A[:, min(EXT, int(xb)):] = 0; A[: max(0, int(ty - fcy * s)), :] = 0
    A = cv2.GaussianBlur(A, (0, 0), 0.9 * s); A = np.clip((A - 0.5) * 8 + 0.5, 0, 1)
    sig = max(1.5, 0.55 * s)
    Gs = cv2.GaussianBlur(G, (0, 0), sig)
    inside = A > 0.5
    if spec.get('thr_ratio'):
        fm = np.zeros(Gs.shape, bool); cx_, cy_ = int(tx), int(ty); r_ = int(fw * s * 0.3)
        fm[max(0, cy_ - r_):cy_ + r_, max(0, cx_ - r_):cx_ + r_] = True
        thr = np.median(Gs[fm & inside]) * spec['thr_ratio']              # relative to the skin tone
    else:
        thr = np.percentile(Gs[inside], 28)                              # darkest part of the figure becomes ink
    dark = np.clip((thr - Gs) / 14.0 + 0.5, 0, 1)
    dog = cv2.GaussianBlur(G, (0, 0), sig * 0.8) - cv2.GaussianBlur(G, (0, 0), sig * 2.4)
    lines = np.clip((-dog - 7.0) / 6.0, 0, 1)                            # thin dark lines: eyes, lips, nose, folds
    ink = np.maximum(dark, lines * 0.95)
    ink = cv2.GaussianBlur(ink, (0, 0), 1.2)
    ink = np.clip((ink - 0.5) * 6 + 0.5, 0, 1)
    ink = cv2.medianBlur((ink * 255).astype(np.uint8), 5).astype(np.float32) / 255.0
    # remove tiny specks
    b = (ink > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 90 * (s / 3) ** 2: ink[lab == k] = 0
    yb = int(ty + (ih - fcy) * s)                                          # below the photo: solid black clothes instead of stretched pixels
    if yb < H:
        cxm = tx
        half = 0.45 * (xb - xa) / 2
        xs_ = np.arange(EXT)[None, :]
        side = (np.abs(xs_ - cxm) > half).astype(np.float32)
        ink[yb:, :] = (A[yb:, :] * side)
    # black contour around the figure
    edge = cv2.dilate((A > 0.5).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32) - (A > 0.5).astype(np.float32)
    ink = np.maximum(ink * A, edge * 0.0)
    return ink, A, edge


# ---------------- flags ----------------
def star_pts(cx, cy, r, rot=-90):
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.382
        a = math.radians(rot + 36 * i); pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def flag(code, w, h):
    im = Image.new("RGB", (w, h), (255, 255, 255)); d = ImageDraw.Draw(im)
    R, Bl, Wh = (200, 30, 45), (35, 55, 150), (255, 255, 255)
    tri_h = {"ru": [(255, 255, 255), (0, 57, 166), (213, 43, 30)], "de": [(20, 20, 20), (221, 0, 0), (255, 206, 0)], "nl": [(174, 28, 40), (255, 255, 255), (33, 70, 139)],
             "pl": [(255, 255, 255), (220, 20, 60)], "es": [(170, 21, 27), (241, 191, 0), (170, 21, 27)]}
    tri_v = {"fr": [(0, 38, 150), (255, 255, 255), (237, 41, 57)], "it": [(0, 146, 70), (255, 255, 255), (206, 43, 55)], "ie": [(22, 155, 98), (255, 255, 255), (255, 136, 62)],
             "be": [(20, 20, 20), (253, 218, 36), (239, 51, 64)]}
    if code in tri_h:
        cols = tri_h[code]; n = len(cols)
        for i, c in enumerate(cols): d.rectangle([0, i * h / n, w, (i + 1) * h / n], fill=c)
    elif code in tri_v:
        cols = tri_v[code]; n = len(cols)
        for i, c in enumerate(cols): d.rectangle([i * w / n, 0, (i + 1) * w / n, h], fill=c)
    elif code == "uk":
        d.rectangle([0, 0, w, h], fill=(1, 33, 105))
        t = h * 0.2
        d.polygon([(0, 0), (t, 0), (w, h - t), (w, h), (w - t, h), (0, t)], fill=Wh); d.polygon([(w, 0), (w - t, 0), (0, h - t), (0, h), (t, h), (w, t)], fill=Wh)
        t2 = h * 0.07
        d.polygon([(0, 0), (t2, 0), (w, h - t2), (w, h), (w - t2, h), (0, t2)], fill=(200, 16, 46)); d.polygon([(w, 0), (w - t2, 0), (0, h - t2), (0, h), (t2, h), (w, t2)], fill=(200, 16, 46))
        d.rectangle([w * 0.42, 0, w * 0.58, h], fill=Wh); d.rectangle([0, h * 0.36, w, h * 0.64], fill=Wh)
        d.rectangle([w * 0.45, 0, w * 0.55, h], fill=(200, 16, 46)); d.rectangle([0, h * 0.42, w, h * 0.58], fill=(200, 16, 46))
    else:                                                                # us (default)
        n = 13
        for i in range(n): d.rectangle([0, i * h / n, w, (i + 1) * h / n], fill=R if i % 2 == 0 else Wh)
        d.rectangle([0, 0, w * 0.42, h * 7 / 13], fill=Bl)
        for r in range(9):
            cols = 6 if r % 2 == 0 else 5
            for c in range(cols):
                cx = w * 0.42 * ((c + (0.5 if r % 2 == 0 else 1.0)) / 6.0); cy = h * 7 / 13 * ((r + 0.7) / 9.4)
                d.polygon(star_pts(cx, cy, h * 0.026), fill=Wh)
    return np.asarray(im)


def flag_layer(code, x0, x1, y0, y1, fy_top, SH):
    """flag painted over the whole canvas, stripes SH px high (reference proportions)"""
    layer = np.zeros((H, W, 3), np.float32)
    bw = x1 - x0
    if code == "en":
        layer[:] = (255, 255, 255)
        b = int(0.14 * bw); cx = int((x0 + x1) / 2)
        layer[:, cx - b // 2: cx + b // 2] = (206, 17, 38)
        cy = int(fy_top + 0.62 * (y1 - fy_top) * 0.55)
        layer[cy - b // 2: cy + b // 2, :] = (206, 17, 38)
        return layer
    if code == "us":
        idx = np.floor((np.arange(H)[:, None] - fy_top) / SH).astype(int)
        red = (idx % 2 == 0)
        layer[:] = np.where(red[..., None], np.array([200, 30, 45], np.float32), np.array([255, 255, 255], np.float32))
        Hc, Wc = 7 * SH, int(0.76 * 13 * SH)
        cx0 = int(x0 - Wc + 0.14 * bw); cy0 = int(fy_top)
        im = Image.fromarray(layer.astype(np.uint8)); d = ImageDraw.Draw(im)
        d.rectangle([cx0, cy0, cx0 + Wc, cy0 + Hc], fill=(35, 55, 150))
        for r in range(9):
            cols = 6 if r % 2 == 0 else 5
            for c in range(cols):
                sx = cx0 + Wc * ((c + (0.5 if r % 2 == 0 else 1.0)) / 6.0); sy = cy0 + Hc * ((r + 0.7) / 9.4)
                d.polygon(star_pts(sx, sy, SH * 0.30), fill=(255, 255, 255))
        return np.asarray(im).astype(np.float32)
    fl = flag(code, int(x1 - x0), int(y1 - y0)).astype(np.float32)
    layer[y0:y1, x0:x1] = fl
    return layer


# ---------------- stars and background ----------------
def stars_layer(rs, palette, n=34, sizes=(90, 130, 190, 260, 340, 430, 520)):
    ss = 2
    im = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    rr = random.Random(int(rs.randint(0, 10 ** 6)))
    for i in range(n):
        size = rr.choice(list(sizes))
        cx, cy = rr.uniform(-0.05, 1.05) * W, rr.uniform(0.0, 1.0) * H
        col = rr.choice(palette)
        pts = star_pts(cx * ss, cy * ss, size * ss / 2, rr.uniform(-110, -70))
        d.polygon(pts, fill=col + (255,))
        if rr.random() < 0.35:
            d.polygon(star_pts(cx * ss, cy * ss, size * ss / 5, rr.uniform(-110, -70)), fill=rr.choice(palette) + (255,))
        if rr.random() < 0.25:
            d.line(pts + [pts[0]], fill=(25, 20, 30, 255), width=ss * 5, joint="curve")
    return np.asarray(im.resize((W, H), Image.LANCZOS)).astype(np.float32) / 255.0


def comp(base, rgb, a):
    return base * (1 - a[..., None]) + rgb * a[..., None]


def duplicate(ink, A, tx, scale, flip, colors, dy=0):
    """ink/A on the extended canvas -> placed copy on the card, coloured as a two-tone print"""
    cx = EXT / 2
    Mm = np.float32([[scale * (-1 if flip else 1), 0, W / 2 + tx - (cx * scale * (-1 if flip else 1))], [0, scale, dy + H / 2 * (1 - scale)]])
    i2 = cv2.warpAffine(ink, Mm, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    a2 = cv2.warpAffine(A, Mm, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    dark, light = [np.array(c, np.float32) for c in colors]
    rgb = light[None, None, :] * (1 - i2[..., None]) + dark[None, None, :] * i2[..., None]
    return rgb, a2


def paper_finish(f, rs):
    h, w = f.shape[:2]
    g = cv2.GaussianBlur(rs.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.8) * 5.0
    low = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 60); low = (low - low.mean()) / (low.std() + 1e-6) * 3.0
    f = f * 0.97 + 6 + g[..., None] + low[..., None]
    sp = (rs.rand(h, w) < 0.0006); sp = cv2.dilate(sp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    f[sp] = f[sp] * 0.35 + 18
    return np.clip(f, 0, 255).astype(np.uint8)


def build(name, spec, flag_code):
    rs = np.random.RandomState(spec["seed"])
    ink, A, _ = ink_and_alpha(spec)
    base = np.empty((H, W, 3), np.float32); base[:] = spec["bg"]
    st = stars_layer(rs, spec["stars"])
    base = comp(base, st[..., :3] * 255, st[..., 3])
    st2 = stars_layer(np.random.RandomState(spec['seed'] + 50), spec['stars'], 16, (80, 120, 180, 240, 320))
    # two saturated copies, left and right
    rgbL, aL = duplicate(ink, A, -0.36 * W, 0.95, False, spec["left"], dy=40)
    rgbR, aR = duplicate(ink, A, 0.36 * W, 0.95, True, spec["right"], dy=-30)
    base = comp(base, rgbL, aL * 0.94)
    base = comp(base, rgbR, aR * 0.94)
    base = comp(base, st2[..., :3] * 255, st2[..., 3] * 0.92)
    # main figure: black ink + flag instead of the skin
    M = np.float32([[1, 0, -W / 2], [0, 1, 0]])
    inkm = cv2.warpAffine(ink, M, (W, H)); Am = cv2.warpAffine(A, M, (W, H))
    ys, xs = np.where(Am > 0.5)
    x0, x1, y0, y1 = max(0, xs.min()), min(W, xs.max() + 1), max(0, ys.min()), min(H, ys.max() + 1)
    layer = flag_layer(flag_code, int(x0), int(x1), int(y0), int(y1), int(y0 - 0.3 * 0.043 * H), int(0.043 * H))
    layer = cv2.GaussianBlur(layer, (0, 0), 0.8)
    black = np.array([22, 18, 26], np.float32)[None, None, :]
    fig = layer * (1 - inkm[..., None]) + black * inkm[..., None]
    base = comp(base, fig, Am)
    # thin dark contour
    edge = cv2.GaussianBlur(np.clip(cv2.dilate((Am > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32) - (Am > 0.5).astype(np.float32), 0, 1), (0, 0), 0.8)
    base = comp(base, np.broadcast_to(black, base.shape), edge * 0.95)
    return Image.fromarray(paper_finish(base, rs))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, spec in PEOPLE.items():
        if ONLY and name not in ONLY: continue
        im = build(name, spec, FLAGS.get(name, DEF[name]))
        im.save(OUT + f"{name}-popart-fond-perdu.png")
        im.crop((BL, BL, BL + TW, BL + TH)).save(OUT + f"{name}-popart.png")
        print("ok", name, FLAGS.get(name, DEF[name]))
