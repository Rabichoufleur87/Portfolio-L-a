import sys, math, random, os, importlib.util
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

D = "/tmp/claude-0/s/317799179840/scratchpad/punk/"
OUT = sys.argv[1] if len(sys.argv) > 1 else D + "calques/"
ONLY = sys.argv[2:] if len(sys.argv) > 2 else None

_argv = sys.argv; sys.argv = ["x"]
_sp = importlib.util.spec_from_file_location("mc", D + "make_cards.py")
mc = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(mc)
sys.argv = _argv
INK, PINK = mc.INK, mc.PINK
BLEED = 60
CW, CH = 1260 + 2 * BLEED, 1760 + 2 * BLEED          # card with bleed, 1x

# crops are the whole photo of each person; eyes are in the crop's own pixel coordinates
PEOPLE = {
    "grand-mere": dict(crop="grandma_crop_clean.png", mask="grandma_mask.png", s=3.9, eyes=(300, 207), star_r=330, star_rot=14,
                       cell=11, edgec=15, edgeb=105, seed=7),
    "fils":       dict(crop="boy3_crop.png", mask="boy3_mask.png", s=4.58, eyes=(386, 161), star_r=210, star_rot=-12,
                       cell=5, edgec=11, edgeb=125, gam=0.40, dthr=24, clip=1.2, seed=21),
    "fille":      dict(crop="girl3_crop.png", mask="girl3_mask.png", s=3.55, eyes=(268, 252), star_r=320, star_rot=10,
                       cell=7, edgec=9, edgeb=135, seed=33),
}


def scribbles(rng, size, k):
    w, h = size
    lay = Image.new("RGBA", size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)

    def brush(pts, wmax):
        path = mc.catmull(pts)
        N = len(path)
        for i, (x, y) in enumerate(path):
            t = i / max(N - 1, 1)
            r = max(4 * k, wmax * (0.35 + 0.65 * math.sin(math.pi * t) ** 0.6) / 2)
            dr.ellipse([x - r, y - r, x + r, y + r], fill=PINK + (255,))
    for _ in range(7):
        x, y = rng.uniform(0, w), rng.uniform(0, h); ang = rng.uniform(0, 6.28)
        pts = [(x, y)]
        for j in range(rng.randint(5, 8)):
            ang += (math.pi - rng.uniform(0.45, 1.0)) * (1 if j % 2 == 0 else -1)
            L = rng.uniform(220, 400) * k; x += L * math.cos(ang); y += L * math.sin(ang); pts.append((x, y))
        brush(pts, rng.randint(60, 95) * k)
    for _ in range(5):
        x, y = rng.uniform(-150 * k, w), rng.uniform(-150 * k, h); ang = rng.uniform(0, 6.28)
        pts = [(x, y)]
        for j in range(4):
            ang += rng.uniform(-0.8, 0.8); L = rng.uniform(320, 540) * k; x += L * math.cos(ang); y += L * math.sin(ang); pts.append((x, y))
        brush(pts, rng.randint(130, 210) * k)
    for _ in range(7):
        x = rng.uniform(0, w); y = rng.uniform(0, h * 0.7); L = rng.uniform(140, 380) * k
        dr.rounded_rectangle([x, y, x + rng.randint(18, 34) * k, y + L], radius=12 * k, fill=PINK + (255,))
    return lay.filter(ImageFilter.GaussianBlur(0.6 * k))


def splatter(rng, size, k):
    w, h = size
    lay = Image.new("RGBA", size, (0, 0, 0, 0)); sd = ImageDraw.Draw(lay)
    for _ in range(230):
        x = rng.gauss(w * rng.choice([0.2, 0.8, 0.5]), 260 * k); y = rng.gauss(h * rng.choice([0.25, 0.75]), 330 * k)
        r = (abs(rng.gauss(0, 4)) + 1.2) * k
        sd.ellipse([x - r, y - r, x + r, y + r], fill=INK + (rng.randint(140, 235),))
    for _ in range(14):
        x = rng.uniform(0, w); y = rng.uniform(0, h); r = rng.uniform(8, 16) * k
        sd.ellipse([x - r, y - r, x + r, y + r], fill=INK + (225,))
        sd.line([(x, y), (x + rng.uniform(-60, 60) * k, y + rng.uniform(-60, 60) * k)], fill=INK + (225,), width=int(3 * k))
    return lay


def paper(size, seed, k):
    w, h = size
    base = np.full((h, w, 3), mc.PAPER_GREY, np.float32)
    base += np.random.RandomState(seed).normal(0, 3.0, base.shape)
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGBA")


def doodle_stars(size, k, seed=1):
    w, h = size
    rng = random.Random(seed)
    lay = Image.new("RGBA", size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    for (cx, cy, r) in [(BLEED + 120, h / k - BLEED - 130, 62), (BLEED + 235, h / k - BLEED - 80, 40), (BLEED + 100, h / k - BLEED - 255, 38)]:
        pts = mc.star_poly(cx * k, cy * k, r * k, r * 0.42 * k, rng.randint(-15, 15))
        d.polygon(pts, fill=(247, 247, 244, 255), outline=INK + (255,))
        d.line(pts + [pts[0]], fill=INK + (255,), width=int(7 * k), joint="curve")
        for j in range(5):
            d.line([(cx * k - r * k * 0.5 + j * r * k * 0.25, cy * k - r * k * 0.3), (cx * k - r * k * 0.2 + j * r * k * 0.25, cy * k + r * k * 0.45)], fill=INK + (255,), width=int(3 * k))
    return lay


def save(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path, optimize=True)


def person(name, spec):
    import cv2
    crop = cv2.imread(D + spec["crop"]); mask = cv2.imread(D + spec["mask"], 0)
    s = spec["s"]
    PW = int(crop.shape[1] * s); PH = int(crop.shape[0] * s)
    ink, m = mc.stylize(crop, mask, (PW, PH), spec["cell"], spec["edgec"], spec["edgeb"], spec.get("gam", 0.52), spec.get("dthr", 38), spec.get("clip", 1.8))
    PAD = 80
    W, H = PW + 2 * PAD, PH + 2 * PAD
    mk = Image.new("L", (W, H), 0); mk.paste(Image.fromarray(m), (PAD, PAD))
    inkimg = Image.new("L", (W, H), 255); inkimg.paste(Image.fromarray(ink), (PAD, PAD))
    # person only (halftone, no outline)
    only = Image.merge("RGBA", (inkimg, inkimg, inkimg, mk))
    # sticker: black shadow, white outline, halftone
    border = mk.filter(ImageFilter.MaxFilter(31))
    sticker = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh = Image.new("RGBA", (W, H), INK + (255,)); sh.putalpha(border)
    sticker.alpha_composite(sh, (16, 18))
    wh = Image.new("RGBA", (W, H), (247, 247, 244, 255)); wh.putalpha(border)
    sticker.alpha_composite(wh)
    sticker.alpha_composite(only)
    # star on the eyes, same canvas
    ex, ey = spec["eyes"]; cx, cy = PAD + ex * s, PAD + ey * s
    R = spec["star_r"]
    sp = mc.star_poly(cx, cy, R, R * 0.4, spec["star_rot"])
    star = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fill = Image.new("L", (W, H), 0); ImageDraw.Draw(fill).polygon(sp, fill=int(255 * 0.45))
    pk = Image.new("RGBA", (W, H), PINK + (255,)); pk.putalpha(fill.filter(ImageFilter.GaussianBlur(1.2)))
    star.alpha_composite(pk)
    ImageDraw.Draw(star).line(sp + [sp[0]], fill=INK + (200,), width=5)
    return sticker, only, star


if __name__ == "__main__":
    for name, spec in PEOPLE.items():
        if ONLY and name not in ONLY:
            continue
        base = OUT + name + "/"
        st, only, star = person(name, spec)
        save(st, base + f"{name}-perso-autocollant.png")
        save(only, base + f"{name}-perso-seul-sans-contour.png")
        save(star, base + f"{name}-etoile-rose.png")
        for k, suf in ((1, ""), (2, "-xl")):
            size = (CW * k, CH * k)
            sc = scribbles(random.Random(spec["seed"] + 100), size, k)
            sp = splatter(random.Random(spec["seed"] + 200), size, k)
            save(sc, base + f"{name}-gribouillis-roses{suf}.png")
            save(sp, base + f"{name}-eclaboussures{suf}.png")
            bg = paper(size, spec["seed"], k)
            bg.alpha_composite(sc); bg.alpha_composite(sp)
            save(bg.convert("RGB"), base + f"{name}-fond-complet{suf}.png")
        print("ok", name, st.size)
    if not ONLY:
        for k, suf in ((1, ""), (2, "-xl")):
            size = (CW * k, CH * k)
            save(paper(size, 5, k).convert("RGB"), OUT + f"communs/papier-gris{suf}.png")
            save(doodle_stars(size, k), OUT + f"communs/petites-etoiles{suf}.png")
        print("communs ok")
