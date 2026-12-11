import cv2, math, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

D = "/tmp/claude-0/s/317799179840/scratchpad/punk/"
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else D + "out/"
ONLY = sys.argv[2:] if len(sys.argv) > 2 else None

# ---------- canvas (2x of 63 x 88 mm card, + 3 mm bleed each side) ----------
TW, TH = 1260, 1760
BLEED = 60
BW, BH = TW + 2 * BLEED, TH + 2 * BLEED

PINK = (238, 92, 181)
INK = (18, 16, 15)
PAPER_GREY = 214
FD = D + "fonts/"
FONTS = [FD + "RubikDirt-Regular.ttf", FD + "RubikDistressed-Regular.ttf", FD + "RubikDirt-Regular.ttf",
         FD + "RubikDistressed-Regular.ttf", FD + "BlackOpsOne-Regular.ttf", FD + "PermanentMarker-Regular.ttf"]

CARDS = {
    "grand-mere": dict(img="grandma", title=["GRAND", "MÈRE"], boxes=[(221, 50, 130), (192, 197, 207), (201, 160, 66), (17, 17, 17), (255, 255, 255)],
                       box=(100, 0, 500, 559), eyes=(300, 207), star_rot=14, seed=7, clean_cig=True, cell=11, edgec=15, edgeb=105, lum=True),
    "fils":       dict(img="boy", title=["LE", "FILS"], boxes=[(200, 60, 160), (112, 66, 168), (46, 150, 200), (232, 222, 70), (17, 17, 17), (255, 255, 255)],
                       box=(55, -66, 615, 715), eyes=(372, 186), star_rot=-12, seed=21, clean_cig=False, cell=6, edgec=11, edgeb=125, star_r=170,
                       gam=0.40, dthr=24, clip=1.2, keep_arm=True, lum=True),
    "fille-v2":   dict(img="girl2", title=["LA", "FILLE"], boxes=[(30, 100, 200), (250, 80, 150), (255, 150, 30), (255, 224, 60), (17, 17, 17), (255, 255, 255)],
                       box=(80, -20, 490, 888), eyes=(268, 252), star_rot=10, seed=33, clean_cig=False, cell=7, edgec=9, edgeb=135, lum=True, pw=1060, head_top=470),
    "fille":      dict(img="girl", title=["LA", "FILLE"], boxes=[(30, 100, 200), (250, 80, 150), (255, 150, 30), (255, 224, 60), (17, 17, 17), (255, 255, 255)],
                       box=(130, 110, 480, 611), eyes=(255, 293), star_rot=10, seed=33, clean_cig=False, cell=7, edgec=9, edgeb=135, lum=True),
}


def load_person(key, clean_cig, box, keep_arm=False):
    crop = cv2.imread(D + (f"{key}_crop_clean.png" if clean_cig else f"{key}_crop.png"))
    mask = cv2.imread(D + f"{key}_mask.png", 0)
    if key == "boy" and not keep_arm:
        # drop the raised arm so the head and shoulders are not cut by the card edge
        cv2.fillPoly(mask, [np.array([[40, 20], [300, 20], [322, 150], [304, 222], [240, 248], [130, 248], [40, 248]])], 0)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n > 1:
            k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]); mask = np.where(lab == k, 255, 0).astype(np.uint8)
    x0, y0, x1, y1 = box
    if y0 < 0:   # extra empty space above the head
        crop = np.vstack([np.full((-y0, crop.shape[1], 3), 214, np.uint8), crop])
        mask = np.vstack([np.zeros((-y0, mask.shape[1]), np.uint8), mask])
        y1 -= y0; y0 = 0
    return crop[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def halftone(gray, cell=10, gamma=0.85):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s2 = math.sqrt(2)
    u = (xx + yy) / s2; v = (xx - yy) / s2
    iu = np.floor(u / cell); iv = np.floor(v / cell)
    uc = (iu + 0.5) * cell; vc = (iv + 0.5) * cell
    xc = np.clip(((uc + vc) / s2).astype(np.int32), 0, w - 1)
    yc = np.clip(((uc - vc) / s2).astype(np.int32), 0, h - 1)
    g = (gray[yc, xc] / 255.0) ** gamma
    r = cell * 0.74 * np.sqrt(1 - g)
    d = np.hypot(u - uc, v - vc)
    return (d < r)


def stylize(crop, mask, size, cell=11, edgec=15, edgeb=105, gam=0.52, dthr=38, clip=1.8):
    pw, ph = size
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=clip, tileGridSize=(4, 4)).apply(g)
    g = cv2.resize(g, (pw, ph), interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(mask, (pw, ph), interpolation=cv2.INTER_LINEAR)
    m = (cv2.GaussianBlur(m, (0, 0), 1.6) > 127).astype(np.uint8) * 255
    gb = cv2.GaussianBlur(g, (0, 0), 1.6).astype(np.float32)
    gl = 255.0 * (gb / 255.0) ** gam
    dots = halftone(gl, cell=cell, gamma=1.0)
    dark = gb < dthr
    edge = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31 if cell < 10 else 41, edgec) == 0
    edge &= gb < edgeb
    edge = cv2.morphologyEx(edge.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    ink = dark | dots | edge
    img = np.where(ink, 18, 246).astype(np.uint8)
    return img, m


def catmull(pts, n=14):
    out = []
    P = [pts[0]] + pts + [pts[-1]]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n; t2 = t * t; t3 = t2 * t
            out.append(tuple(0.5 * ((2 * p1[j]) + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    out.append(pts[-1])
    return out


def scribbles(rng, size, colour, n_walk=11, n_big=5):
    w, h = size
    lay = Image.new("RGBA", size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)
    def brush(pts, wmax):
        path = catmull(pts)
        N = len(path)
        for i, (x, y) in enumerate(path):
            t = i / max(N - 1, 1)
            r = max(3, wmax * (0.35 + 0.65 * math.sin(math.pi * t) ** 0.6) / 2)
            dr.ellipse([x - r, y - r, x + r, y + r], fill=colour + (255,))
    for _ in range(n_walk):   # zigzag scribbles
        x, y = rng.uniform(0, w), rng.uniform(0, h); ang = rng.uniform(0, 6.28)
        pts = [(x, y)]
        for k in range(rng.randint(5, 9)):
            ang += (math.pi - rng.uniform(0.5, 1.1)) * (1 if k % 2 == 0 else -1)
            L = rng.uniform(90, 200); x += L * math.cos(ang); y += L * math.sin(ang); pts.append((x, y))
        brush(pts, rng.randint(22, 40))
    for _ in range(n_big):    # big sweeping strokes
        x, y = rng.uniform(-100, w), rng.uniform(-100, h); ang = rng.uniform(0, 6.28)
        pts = [(x, y)]
        for k in range(4):
            ang += rng.uniform(-0.8, 0.8); L = rng.uniform(220, 380); x += L * math.cos(ang); y += L * math.sin(ang); pts.append((x, y))
        brush(pts, rng.randint(70, 120))
    for _ in range(8):        # drips
        x = rng.uniform(0, w); y = rng.uniform(0, h * 0.7); L = rng.uniform(80, 240)
        dr.rounded_rectangle([x, y, x + rng.randint(10, 20), y + L], radius=8, fill=colour + (255,))
    return lay


def star_poly(cx, cy, ro, ri, rot):
    pts = []
    for i in range(10):
        r = ro if i % 2 == 0 else ri
        a = math.radians(rot - 90) + math.pi * i / 5
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def erode_glyph(mask, seed, strength):
    """rough, eroded edges and bitten holes on a glyph mask (uint8 0/255)"""
    rs = np.random.RandomState(seed)
    h, w = mask.shape
    m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 2.0)
    n1 = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 1.5)
    n2 = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 5.0)
    noise = (n1 - n1.mean()) / (n1.std() + 1e-6) * 0.12 + (n2 - n2.mean()) / (n2.std() + 1e-6) * 0.16
    out = (m + noise * strength * 1.4) > 0.5
    sp = rs.rand(h, w) < 0.004 * (0.4 + strength)
    sp = cv2.dilate(sp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out &= ~sp
    return (out * 255).astype(np.uint8)


STRENGTH = {"RubikDirt-Regular.ttf": 0.15, "RubikDistressed-Regular.ttf": 0.2, "BlackOpsOne-Regular.ttf": 0.9, "PermanentMarker-Regular.ttf": 0.7}


def ransom(lines, boxes, rng, size_px=205, lum=False):
    """cut-out letters, each in its own box, with its own eroded punk font and colour"""
    rows = []
    bag = []
    for li, text in enumerate(lines):
        x = 0; items = []
        for ch in text:
            fpath = rng.choice(FONTS)
            font = ImageFont.truetype(fpath, rng.randint(int(size_px * 0.82), size_px))
            l, t, r, b = font.getbbox(ch)
            w, h = r - l, b - t
            pad = rng.randint(18, 28)
            bw, bh = w + 2 * pad, int(size_px * 1.02) + rng.randint(-14, 14)
            if not bag:
                bag = list(boxes); rng.shuffle(bag)
            bg = bag.pop()
            fg = (17, 17, 17) if sum(bg) > 300 else (255, 255, 255)
            if lum: fg = (17, 17, 17) if (0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]) > 150 else (255, 255, 255)
            if bg == (17, 17, 17): fg = (255, 255, 255)
            tile = Image.new("RGBA", (bw + 30, bh + 30), (0, 0, 0, 0))
            td = ImageDraw.Draw(tile)
            td.rectangle([15 + 10, 15 + 10, 15 + bw + 10, 15 + bh + 10], fill=INK + (255,))          # hard shadow
            td.rectangle([15, 15, 15 + bw, 15 + bh], fill=bg + (255,), outline=INK + (255,), width=6)
            # eroded glyph
            gm = Image.new("L", (bw + 30, bh + 30), 0)
            ImageDraw.Draw(gm).text((15 + pad - l, 15 + (bh - h) // 2 - t), ch, font=font, fill=255)
            er = erode_glyph(np.asarray(gm), rng.randint(0, 10 ** 6), STRENGTH[fpath.split("/")[-1]])
            fgimg = Image.new("RGBA", gm.size, fg + (255,)); fgimg.putalpha(Image.fromarray(er))
            tile.alpha_composite(fgimg)
            tile = tile.rotate(rng.uniform(-7, 7), expand=True, resample=Image.BICUBIC)
            items.append((x, tile))
            x += tile.width - 16
        rows.append((x, items))
    return rows


def build(name, spec):
    rng = random.Random(spec["seed"])
    crop, mask = load_person(spec["img"], spec["clean_cig"], spec["box"], spec.get("keep_arm", False))
    PW = spec.get('pw', 1180); PH = int(PW * crop.shape[0] / crop.shape[1])
    ink, m = stylize(crop, mask, (PW, PH), spec['cell'], spec['edgec'], spec['edgeb'], spec.get('gam', 0.52), spec.get('dthr', 38), spec.get('clip', 1.8))

    # --- paper + grain
    base = np.full((BH, BW, 3), PAPER_GREY, np.float32)
    base += np.random.RandomState(spec["seed"]).normal(0, 3.0, base.shape)
    paper = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGBA")

    # --- pink scribbles, slightly misregistered
    sc = scribbles(rng, (BW, BH), PINK)
    sc = sc.filter(ImageFilter.GaussianBlur(0.6))
    paper.alpha_composite(sc, (7, 5))

    # --- person: shadow, white cut-out border, ink
    ox, oy = (BW - PW) // 2, BH - PH + 24
    if 'head_top' in spec:
        _rows = np.where(m.max(axis=1) > 127)[0]
        oy = spec['head_top'] - (int(_rows.min()) if len(_rows) else 0)
    mk = Image.fromarray(m)
    border = mk.filter(ImageFilter.MaxFilter(25))
    shadow = Image.new("RGBA", (PW, PH), INK + (255,)); shadow.putalpha(border)
    paper.alpha_composite(shadow, (ox + 14, oy + 16))
    white = Image.new("RGBA", (PW, PH), (247, 247, 244, 255)); white.putalpha(border)
    paper.alpha_composite(white, (ox, oy))
    ink_rgb = np.dstack([ink, ink, ink]).astype(np.uint8)
    pers = Image.fromarray(ink_rgb).convert("RGBA"); pers.putalpha(mk)
    paper.alpha_composite(pers, (ox, oy))

    # --- pink star over the face (multiply)
    ex, ey = spec["eyes"]; bx0, by0, bx1, by1 = spec["box"]
    sx = ox + int((ex - bx0) * PW / (bx1 - bx0)); sy = oy + int((ey - by0) * PH / (by1 - by0))
    star = Image.new("L", (BW, BH), 0)
    ImageDraw.Draw(star).polygon(star_poly(sx, sy, spec.get('star_r', 300), spec.get('star_r', 300) * 0.4, spec['star_rot']), fill=255)
    star = star.filter(ImageFilter.GaussianBlur(1.2))
    arr = np.asarray(paper.convert("RGB")).astype(np.float32)
    a = (np.asarray(star).astype(np.float32) / 255.0 * 0.36)[..., None]
    col = np.array(PINK, np.float32)[None, None, :] / 255.0
    arr = arr * (1 - a + a * col)
    paper = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    ImageDraw.Draw(paper).line(star_poly(sx, sy, spec.get('star_r', 300), spec.get('star_r', 300) * 0.4, spec['star_rot']) + [star_poly(sx, sy, spec.get('star_r', 300), spec.get('star_r', 300) * 0.4, spec['star_rot'])[0]], fill=INK + (190,), width=4)

    d = ImageDraw.Draw(paper)

    # --- ransom title
    rows = ransom(spec["title"], spec["boxes"], rng, 205, spec.get("lum", False))
    y = BLEED + 70
    for ri, (rw, items) in enumerate(rows):
        x0 = (BW - rw) / 2 + rng.randint(-30, 30)
        for (dx, tile) in items:
            paper.alpha_composite(tile, (int(x0 + dx), int(y + rng.randint(-10, 10))))
        y += 200

    # --- doodle stars bottom-left
    for i, (cx, cy, r) in enumerate([(BLEED + 120, BH - BLEED - 130, 62), (BLEED + 235, BH - BLEED - 80, 40), (BLEED + 100, BH - BLEED - 255, 38)]):
        pts = star_poly(cx, cy, r, r * 0.42, rng.randint(-15, 15))
        d.polygon(pts, fill=(247, 247, 244, 255), outline=INK + (255,))
        d.line(pts + [pts[0]], fill=INK + (255,), width=7, joint="curve")
        for k in range(5):
            d.line([(cx - r * 0.5 + k * r * 0.25, cy - r * 0.3), (cx - r * 0.2 + k * r * 0.25, cy + r * 0.45)], fill=INK + (255,), width=3)

    # --- splatter and photocopy dirt on top
    spl = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
    sd = ImageDraw.Draw(spl)
    for _ in range(230):
        x = rng.gauss(BW * rng.choice([0.2, 0.8, 0.5]), 260); y = rng.gauss(BH * rng.choice([0.25, 0.75]), 330)
        r = abs(rng.gauss(0, 4)) + 1.2
        sd.ellipse([x - r, y - r, x + r, y + r], fill=INK + (rng.randint(140, 235),))
    for _ in range(14):
        x = rng.uniform(0, BW); y = rng.uniform(0, BH); r = rng.uniform(8, 16)
        sd.ellipse([x - r, y - r, x + r, y + r], fill=INK + (225,))
        sd.line([(x, y), (x + rng.uniform(-60, 60), y + rng.uniform(-60, 60))], fill=INK + (225,), width=3)
    paper.alpha_composite(spl)

    # light vignette-like toner noise
    arr = np.asarray(paper.convert("RGB")).astype(np.float32)
    arr += np.random.RandomState(spec["seed"] + 3).normal(0, 4.5, arr.shape)
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return out


if __name__ == "__main__":
    import os
    os.makedirs(OUTDIR, exist_ok=True)
    for name, spec in CARDS.items():
        if ONLY and name not in ONLY:
            continue
        im = build(name, spec)
        im.save(OUTDIR + f"{name}-punk-fond-perdu.png")
        im.crop((BLEED, BLEED, BLEED + TW, BLEED + TH)).save(OUTDIR + f"{name}-punk.png")
        print("ok", name)
