import sys, math, random, importlib.util
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops

D = "/tmp/claude-0/s/317799179840/scratchpad/punk/"
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else D + "out2/"
ONLY = sys.argv[2:] if len(sys.argv) > 2 else None

_argv = sys.argv; sys.argv = ["x"]
_sp = importlib.util.spec_from_file_location("mc", D + "make_cards.py")
mc = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(mc)
sys.argv = _argv

FD = D + "fonts/"
TW, TH, BLEED = 1260, 1760, 60
BW, BH = TW + 2 * BLEED, TH + 2 * BLEED
INK = mc.INK; PINK = mc.PINK
PINK_D = (214, 52, 130)

CARDS = {
    "grand-mere": dict(img="grandma", clean=True, keep_arm=False, box=(100, 0, 500, 559), pw=1180, head_top=700,
                       eyes=(300, 207), star_rot=14, star_r=300, seed=7, cell=11, edgec=15, edgeb=105,
                       title=["GRAND", "MÈRE"], tcol=[(221, 50, 130), (214, 170, 70)], blob=(60, 1500)),
    "fils":       dict(img="boy", clean=False, keep_arm=True, box=(50, 20, 545, 879), pw=1230, head_top=830,
                       eyes=(372, 186), star_rot=-12, star_r=190, seed=21, cell=6, edgec=11, edgeb=125,
                       gam=0.40, dthr=24, clip=1.2,
                       title=["LE", "FILS"], tcol=[(125, 70, 190), (214, 60, 168)], blob=(1100, 1480)),
    "fille":      dict(img="girl2", clean=False, keep_arm=False, box=(80, -20, 490, 888), pw=1060, head_top=790,
                       eyes=(268, 252), star_rot=10, star_r=270, seed=33, cell=7, edgec=9, edgeb=135,
                       title=["LA", "FILLE"], tcol=[(40, 110, 215), (245, 80, 150)], blob=(80, 1560)),
}


# ---------- helpers ----------
def jagged_blob(cx, cy, rx, ry, rng, n=46, jit=22):
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        k = 1 + rng.uniform(-0.12, 0.12)
        pts.append((cx + rx * k * math.cos(a) + rng.uniform(-jit, jit), cy + ry * k * math.sin(a) + rng.uniform(-jit, jit)))
    return pts


def big_strokes(rng, size, colour):
    w, h = size
    lay = Image.new("RGBA", size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)

    def brush(pts, wmax):
        path = mc.catmull(pts)
        N = len(path)
        for i, (x, y) in enumerate(path):
            t = i / max(N - 1, 1)
            r = max(4, wmax * (0.30 + 0.70 * math.sin(math.pi * t) ** 0.55) / 2)
            dr.ellipse([x - r, y - r, x + r, y + r], fill=colour + (255,))
    for _ in range(7):    # huge sweeping strokes
        x, y = rng.uniform(-150, w), rng.uniform(-100, h); ang = rng.uniform(0, 6.28)
        pts = [(x, y)]
        for k in range(4):
            ang += rng.uniform(-0.9, 0.9); L = rng.uniform(300, 520); x += L * math.cos(ang); y += L * math.sin(ang); pts.append((x, y))
        brush(pts, rng.randint(120, 210))
    for _ in range(9):    # zigzag scribbles
        x, y = rng.uniform(0, w), rng.uniform(0, h); ang = rng.uniform(0, 6.28)
        pts = [(x, y)]
        for k in range(rng.randint(6, 10)):
            ang += (math.pi - rng.uniform(0.5, 1.1)) * (1 if k % 2 == 0 else -1)
            L = rng.uniform(120, 260); x += L * math.cos(ang); y += L * math.sin(ang); pts.append((x, y))
        brush(pts, rng.randint(34, 56))
    for _ in range(10):   # drips
        x = rng.uniform(0, w); y = rng.uniform(0, h * 0.75); L = rng.uniform(100, 320)
        dr.rounded_rectangle([x, y, x + rng.randint(12, 26), y + L], radius=10, fill=colour + (255,))
    return lay


def halftone_patch(size, corner, radius, cell=15):
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = corner
    dist = np.hypot(xx - cx, yy - cy)
    g = np.clip(dist / radius, 0, 1) * 255.0
    dots = mc.halftone(g, cell=cell, gamma=1.0) & (dist < radius)
    lay = np.zeros((h, w, 4), np.uint8)
    lay[dots] = (*INK, 140)
    return Image.fromarray(lay, "RGBA")


def title_layer(lines, colors, rng, top):
    layer = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
    y = top
    font_path = FD + "RubikDirt-Regular.ttf"
    for text, col in zip(lines, colors):
        f1k = ImageFont.truetype(font_path, 1000)
        l, t, r, b = f1k.getbbox(text)
        size = min(int(1000 * 1180 / (r - l)), 560)
        font = ImageFont.truetype(font_path, size)
        l, t, r, b = font.getbbox(text)
        tw, th = r - l, b - t
        pad = 90
        m = Image.new("L", (tw + 2 * pad, th + 2 * pad), 0)
        ImageDraw.Draw(m).text((pad - l, pad - t), text, font=font, fill=255)
        m = m.rotate(rng.uniform(-3.5, 3.5), expand=True, resample=Image.BICUBIC)
        outline = m.filter(ImageFilter.MaxFilter(35))
        ext = Image.new("L", outline.size, 0)
        for k in range(0, 30, 2):
            ext = ImageChops.lighter(ext, ImageChops.offset(outline, k, k))
        er = Image.fromarray(mc.erode_glyph(np.asarray(m), rng.randint(0, 10 ** 6), 0.35))
        tile = Image.new("RGBA", m.size, (0, 0, 0, 0))
        blk = Image.new("RGBA", m.size, INK + (255,))
        a = Image.new("RGBA", m.size, INK + (255,)); a.putalpha(ext); tile.alpha_composite(a)
        a = Image.new("RGBA", m.size, INK + (255,)); a.putalpha(outline); tile.alpha_composite(a)
        f = Image.new("RGBA", m.size, col + (255,)); f.putalpha(er); tile.alpha_composite(f)
        # white cut highlight on the upper-left edge
        hi = ImageChops.subtract(er, ImageChops.offset(er, 7, 7))
        wh = Image.new("RGBA", m.size, (255, 255, 255, 255)); wh.putalpha(hi.point(lambda v: min(255, v * 2)))
        tile.alpha_composite(wh)
        x = (BW - tile.width) // 2 + rng.randint(-40, 40)
        layer.alpha_composite(tile, (x, int(y)))
        y += int(th * 0.82) + 40
    return layer


def deco_panels(paper, rng):
    d = ImageDraw.Draw(paper)
    mono = ImageFont.truetype("/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf", 24)
    # barcode
    bx, by, bw, bh = BLEED + 40, BH - BLEED - 300, 250, 150
    d.rectangle([bx, by, bx + bw, by + bh], fill=(246, 246, 243, 255), outline=INK + (255,), width=5)
    x = bx + 14
    while x < bx + bw - 14:
        w = rng.choice([3, 3, 5, 8, 4]); d.rectangle([x, by + 14, x + w, by + bh - 14], fill=INK + (255,)); x += w + rng.choice([4, 6, 9])
    # x boxes + text lines
    cx, cy = BLEED + 40, BH // 2 - 120
    d.rectangle([cx, cy, cx + 150, cy + 420], fill=(246, 246, 243, 255), outline=INK + (255,), width=5)
    for i in range(5):
        yy = cy + 18 + i * 78
        d.rectangle([cx + 14, yy, cx + 74, yy + 60], outline=INK + (255,), width=4)
        if i % 2 == 0:
            d.line([(cx + 14, yy), (cx + 74, yy + 60)], fill=INK + (255,), width=4); d.line([(cx + 74, yy), (cx + 14, yy + 60)], fill=INK + (255,), width=4)
        for k in range(3):
            d.rectangle([cx + 88, yy + 8 + k * 17, cx + 88 + rng.randint(26, 52), yy + 13 + k * 17], fill=INK + (255,))
    # crosshairs
    for i in range(4):
        px, py = BW - BLEED - 330 + i * 78, BH // 2 + 120
        d.ellipse([px - 26, py - 26, px + 26, py + 26], outline=INK + (255,), width=4)
        d.line([(px - 36, py), (px + 36, py)], fill=INK + (255,), width=3); d.line([(px, py - 36), (px, py + 36)], fill=INK + (255,), width=3)
    # small text block, top-right of the lower area
    for k in range(7):
        d.rectangle([BW - BLEED - 330, BH // 2 + 200 + k * 16, BW - BLEED - 330 + rng.randint(120, 300), BH // 2 + 205 + k * 16], fill=INK + (255,))


def build(name, spec):
    rng = random.Random(spec["seed"])
    crop, mask = mc.load_person(spec["img"], spec["clean"], spec["box"], spec["keep_arm"])
    PW = spec["pw"]; PH = int(PW * crop.shape[0] / crop.shape[1])
    ink, m = mc.stylize(crop, mask, (PW, PH), spec["cell"], spec["edgec"], spec["edgeb"], spec.get("gam", 0.52), spec.get("dthr", 38), spec.get("clip", 1.8))
    rows = np.where(m.max(axis=1) > 127)[0]
    top_row = int(rows.min()) if len(rows) else 0
    ox, oy = (BW - PW) // 2, spec["head_top"] - top_row

    base = np.full((BH, BW, 3), mc.PAPER_GREY, np.float32)
    base += np.random.RandomState(spec["seed"]).normal(0, 3.0, base.shape)
    paper = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGBA")

    # halftone corners + folded-paper creases
    paper.alpha_composite(halftone_patch((BW, BH), (BW, 0), 760))
    paper.alpha_composite(halftone_patch((BW, BH), (0, BH), 820))
    d = ImageDraw.Draw(paper)
    d.line([(BW * 0.5, 0), (BW * 0.5, BH)], fill=(150, 150, 150, 120), width=3)
    d.line([(0, BH * 0.52), (BW, BH * 0.52)], fill=(150, 150, 150, 110), width=3)

    # torn pink paper blob (white tear edge, pink body, dark halftone)
    bcx, bcy = spec["blob"]
    pts = jagged_blob(bcx + BLEED, bcy, 560, 330, rng)
    wpts = jagged_blob(bcx + BLEED, bcy - 30, 600, 350, random.Random(spec["seed"] + 1))
    d.polygon(wpts, fill=(247, 247, 244, 255))
    d.polygon(pts, fill=INK + (255,))
    pts2 = [(x - 8, y - 9) for x, y in pts]
    d.polygon(pts2, fill=PINK_D + (255,))

    # huge pink strokes, much bigger than before
    sc = big_strokes(rng, (BW, BH), PINK).filter(ImageFilter.GaussianBlur(0.7))
    paper.alpha_composite(sc, (6, 5))

    # black marker word, partly hidden
    mf = ImageFont.truetype(FD + "PermanentMarker-Regular.ttf", 400)
    word = Image.new("RGBA", (1500, 800), (0, 0, 0, 0))
    ImageDraw.Draw(word).text((40, 60), "punk", font=mf, fill=INK + (255,))
    word = word.rotate(-14, expand=True, resample=Image.BICUBIC)
    paper.alpha_composite(word, (BW - word.width + 120, BH - word.height - 40))

    # big title behind the person
    paper.alpha_composite(title_layer(spec["title"], spec["tcol"], rng, BLEED + 20))

    deco_panels(paper, rng)

    # person: pink shadow, black + white sticker outline, halftone ink
    mk = Image.fromarray(m)
    out_w = mk.filter(ImageFilter.MaxFilter(25))
    out_k = mk.filter(ImageFilter.MaxFilter(33))
    sh = Image.new("RGBA", (PW, PH), PINK_D + (255,)); sh.putalpha(out_k)
    paper.alpha_composite(sh, (ox + 22, oy + 24))
    kk = Image.new("RGBA", (PW, PH), INK + (255,)); kk.putalpha(out_k)
    paper.alpha_composite(kk, (ox, oy))
    ww = Image.new("RGBA", (PW, PH), (247, 247, 244, 255)); ww.putalpha(out_w)
    paper.alpha_composite(ww, (ox, oy))
    pers = Image.fromarray(np.dstack([ink, ink, ink]).astype(np.uint8)).convert("RGBA"); pers.putalpha(mk)
    paper.alpha_composite(pers, (ox, oy))

    # pink star over the face
    ex, ey = spec["eyes"]; bx0, by0, bx1, by1 = spec["box"]
    sx = ox + int((ex - bx0) * PW / (bx1 - bx0)); sy = oy + int((ey - by0) * PW / (bx1 - bx0))
    R = spec["star_r"]
    star = Image.new("L", (BW, BH), 0)
    ImageDraw.Draw(star).polygon(mc.star_poly(sx, sy, R, R * 0.4, spec["star_rot"]), fill=255)
    star = star.filter(ImageFilter.GaussianBlur(1.2))
    arr = np.asarray(paper.convert("RGB")).astype(np.float32)
    a = (np.asarray(star).astype(np.float32) / 255.0 * 0.36)[..., None]
    col = np.array(PINK, np.float32)[None, None, :] / 255.0
    arr = arr * (1 - a + a * col)
    paper = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    sp = mc.star_poly(sx, sy, R, R * 0.4, spec["star_rot"])
    ImageDraw.Draw(paper).line(sp + [sp[0]], fill=INK + (190,), width=4)

    d = ImageDraw.Draw(paper)
    for (cx, cy, r) in [(BW - BLEED - 110, BH - BLEED - 120, 56), (BW - BLEED - 215, BH - BLEED - 70, 36)]:
        pts = mc.star_poly(cx, cy, r, r * 0.42, rng.randint(-15, 15))
        d.polygon(pts, fill=(247, 247, 244, 255)); d.line(pts + [pts[0]], fill=INK + (255,), width=7, joint="curve")

    # splatter and toner dirt
    spl = Image.new("RGBA", (BW, BH), (0, 0, 0, 0)); sd = ImageDraw.Draw(spl)
    for _ in range(230):
        x = rng.gauss(BW * rng.choice([0.2, 0.8, 0.5]), 260); y = rng.gauss(BH * rng.choice([0.25, 0.75]), 330)
        r = abs(rng.gauss(0, 4)) + 1.2
        sd.ellipse([x - r, y - r, x + r, y + r], fill=INK + (rng.randint(140, 235),))
    for _ in range(14):
        x = rng.uniform(0, BW); y = rng.uniform(0, BH); r = rng.uniform(8, 16)
        sd.ellipse([x - r, y - r, x + r, y + r], fill=INK + (225,))
        sd.line([(x, y), (x + rng.uniform(-60, 60), y + rng.uniform(-60, 60))], fill=INK + (225,), width=3)
    paper.alpha_composite(spl)
    arr = np.asarray(paper.convert("RGB")).astype(np.float32)
    arr += np.random.RandomState(spec["seed"] + 3).normal(0, 4.5, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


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
