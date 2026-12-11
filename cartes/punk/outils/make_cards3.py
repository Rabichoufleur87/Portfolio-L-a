import sys, math, random, importlib.util
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

D = "/tmp/claude-0/s/317799179840/scratchpad/punk/"
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else D + "out4/"
ONLY = sys.argv[2:] if len(sys.argv) > 2 else None

_argv = sys.argv; sys.argv = ["x"]
_sp = importlib.util.spec_from_file_location("mc", D + "make_cards.py")
mc = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(mc)
sys.argv = _argv

TW, TH, BLEED = 1260, 1760, 60
BW, BH = TW + 2 * BLEED, TH + 2 * BLEED
INK, PINK = mc.INK, mc.PINK

# s = scale (card px per working-crop px); eyes_t = where the eyes land on the card (incl. bleed)
CARDS = {
    "grand-mere": dict(img="grandma", clean=True, keep_arm=False, box=(100, 0, 500, 559), eyes=(300, 207), s=3.9, eyes_t=(700, 700),
                       star_rot=14, star_r=330, seed=7, cell=11, edgec=15, edgeb=105),
    "fils":       dict(img="boy", clean=False, keep_arm=True, box=(50, 20, 545, 879), eyes=(372, 186), s=3.5, eyes_t=(700, 760),
                       star_rot=-12, star_r=210, seed=21, cell=5, edgec=11, edgeb=125, gam=0.40, dthr=24, clip=1.2),
    "fille":      dict(img="girl2", clean=False, keep_arm=False, box=(80, -20, 490, 888), eyes=(268, 252), s=3.55, eyes_t=(660, 900),
                       star_rot=10, star_r=320, seed=33, cell=7, edgec=9, edgeb=135),
}


def big_scribbles(rng, size, colour):
    w, h = size
    lay = Image.new("RGBA", size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)

    def brush(pts, wmax):
        path = mc.catmull(pts)
        N = len(path)
        for i, (x, y) in enumerate(path):
            t = i / max(N - 1, 1)
            r = max(4, wmax * (0.35 + 0.65 * math.sin(math.pi * t) ** 0.6) / 2)
            dr.ellipse([x - r, y - r, x + r, y + r], fill=colour + (255,))
    for _ in range(7):   # big zigzags
        x, y = rng.uniform(0, w), rng.uniform(0, h); ang = rng.uniform(0, 6.28)
        pts = [(x, y)]
        for k in range(rng.randint(5, 8)):
            ang += (math.pi - rng.uniform(0.45, 1.0)) * (1 if k % 2 == 0 else -1)
            L = rng.uniform(220, 400); x += L * math.cos(ang); y += L * math.sin(ang); pts.append((x, y))
        brush(pts, rng.randint(60, 95))
    for _ in range(5):   # huge sweeps
        x, y = rng.uniform(-150, w), rng.uniform(-150, h); ang = rng.uniform(0, 6.28)
        pts = [(x, y)]
        for k in range(4):
            ang += rng.uniform(-0.8, 0.8); L = rng.uniform(320, 540); x += L * math.cos(ang); y += L * math.sin(ang); pts.append((x, y))
        brush(pts, rng.randint(130, 210))
    for _ in range(7):   # thick drips
        x = rng.uniform(0, w); y = rng.uniform(0, h * 0.7); L = rng.uniform(140, 380)
        dr.rounded_rectangle([x, y, x + rng.randint(18, 34), y + L], radius=12, fill=colour + (255,))
    return lay


def build(name, spec):
    rng = random.Random(spec["seed"])
    crop, mask = mc.load_person(spec["img"], spec["clean"], spec["box"], spec["keep_arm"])
    bx0, by0, bx1, by1 = spec["box"]
    s = spec["s"]
    PW = int((bx1 - bx0) * s); PH = int(PW * crop.shape[0] / crop.shape[1])
    ink, m = mc.stylize(crop, mask, (PW, PH), spec["cell"], spec["edgec"], spec["edgeb"], spec.get("gam", 0.52), spec.get("dthr", 38), spec.get("clip", 1.8))

    ex, ey = spec["eyes"]
    px, py = (ex - bx0) * s, (ey - by0) * s          # eyes inside the person image
    ox, oy = int(spec["eyes_t"][0] - px), int(spec["eyes_t"][1] - py)

    base = np.full((BH, BW, 3), mc.PAPER_GREY, np.float32)
    base += np.random.RandomState(spec["seed"]).normal(0, 3.0, base.shape)
    paper = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGBA")

    sc = big_scribbles(rng, (BW, BH), PINK).filter(ImageFilter.GaussianBlur(0.6))
    paper.alpha_composite(sc, (7, 5))

    # person: black shadow, white sticker outline, halftone ink (pasted with clipping to the canvas)
    mk = Image.fromarray(m)
    border = mk.filter(ImageFilter.MaxFilter(31))
    layer = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (PW, PH), INK + (255,)); shadow.putalpha(border)
    layer.alpha_composite(shadow, (max(ox + 16, 0), max(oy + 18, 0)), (max(-(ox + 16), 0), max(-(oy + 18), 0))) if False else None
    for img_, off in ((shadow, (ox + 16, oy + 18)),):
        paper.alpha_composite(img_.crop((max(-off[0], 0), max(-off[1], 0), min(PW, BW - off[0]), min(PH, BH - off[1]))), (max(off[0], 0), max(off[1], 0)))
    white = Image.new("RGBA", (PW, PH), (247, 247, 244, 255)); white.putalpha(border)
    paper.alpha_composite(white.crop((max(-ox, 0), max(-oy, 0), min(PW, BW - ox), min(PH, BH - oy))), (max(ox, 0), max(oy, 0)))
    pers = Image.fromarray(np.dstack([ink, ink, ink]).astype(np.uint8)).convert("RGBA"); pers.putalpha(mk)
    paper.alpha_composite(pers.crop((max(-ox, 0), max(-oy, 0), min(PW, BW - ox), min(PH, BH - oy))), (max(ox, 0), max(oy, 0)))

    # pink star over the eyes
    sx, sy = spec["eyes_t"]
    R = spec["star_r"]
    star = Image.new("L", (BW, BH), 0)
    sp = mc.star_poly(sx, sy, R, R * 0.4, spec["star_rot"])
    ImageDraw.Draw(star).polygon(sp, fill=255)
    star = star.filter(ImageFilter.GaussianBlur(1.2))
    arr = np.asarray(paper.convert("RGB")).astype(np.float32)
    a = (np.asarray(star).astype(np.float32) / 255.0 * 0.36)[..., None]
    col = np.array(PINK, np.float32)[None, None, :] / 255.0
    arr = arr * (1 - a + a * col)
    paper = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(paper)
    d.line(sp + [sp[0]], fill=INK + (190,), width=5)

    # doodle stars bottom-left
    for (cx, cy, r) in [(BLEED + 120, BH - BLEED - 130, 62), (BLEED + 235, BH - BLEED - 80, 40), (BLEED + 100, BH - BLEED - 255, 38)]:
        pts = mc.star_poly(cx, cy, r, r * 0.42, rng.randint(-15, 15))
        d.polygon(pts, fill=(247, 247, 244, 255), outline=INK + (255,))
        d.line(pts + [pts[0]], fill=INK + (255,), width=7, joint="curve")
        for k in range(5):
            d.line([(cx - r * 0.5 + k * r * 0.25, cy - r * 0.3), (cx - r * 0.2 + k * r * 0.25, cy + r * 0.45)], fill=INK + (255,), width=3)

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
        im.save(OUTDIR + f"{name}-punk-sans-texte-fond-perdu.png")
        im.crop((BLEED, BLEED, BLEED + TW, BLEED + TH)).save(OUTDIR + f"{name}-punk-sans-texte.png")
        print("ok", name)
