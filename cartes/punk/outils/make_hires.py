import sys, math, random, os, importlib.util
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

D = "/tmp/claude-0/s/317799179840/scratchpad/punk/"
K = int(sys.argv[1]) if len(sys.argv) > 1 else 2
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "hd/"
ONLY = sys.argv[3:] if len(sys.argv) > 3 else None

_argv = sys.argv; sys.argv = ["x"]
_sp = importlib.util.spec_from_file_location("ml", D + "make_layers.py")
ml = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(ml)
sys.argv = _argv
mc = ml.mc
INK, PINK = mc.INK, mc.PINK
CW, CH, BLEED = ml.CW, ml.CH, ml.BLEED
W, H = CW * K, CH * K

EYES_T = {"grand-mere": (700, 700), "fils": (700, 760), "fille": (660, 900)}   # where the eyes land on the card (1x, with bleed)


def odd(n):
    n = int(n)
    return n if n % 2 == 1 else n + 1


def stylize_k(crop, mask, size, spec):
    """same look as mc.stylize, but every pixel size scales with K, plus a light sharpening of the source"""
    pw, ph = size
    cell = spec["cell"] * K
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=spec.get("clip", 1.8), tileGridSize=(4, 4)).apply(g)
    g = cv2.resize(g, (pw, ph), interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(g, (0, 0), 2.2 * K)
    g = cv2.addWeighted(g, 1.55, blur, -0.55, 0)                      # unsharp mask: recovers edges lost in the upscale
    m = cv2.resize(mask, (pw, ph), interpolation=cv2.INTER_LINEAR)
    m = (cv2.GaussianBlur(m, (0, 0), 1.6 * K) > 127).astype(np.uint8) * 255
    gb = cv2.GaussianBlur(g, (0, 0), 1.6 * K).astype(np.float32)
    gl = 255.0 * (gb / 255.0) ** spec.get("gam", 0.52)
    dots = mc.halftone(gl, cell=cell, gamma=1.0)
    dark = gb < spec.get("dthr", 38)
    bs = odd((31 if spec["cell"] < 10 else 41) * K)
    edge = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, spec["edgec"]) == 0
    edge &= gb < spec["edgeb"]
    edge = cv2.morphologyEx(edge.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2 * K, 2 * K), np.uint8)).astype(bool)
    ink = dark | dots | edge
    return np.where(ink, 18, 246).astype(np.uint8), m


def dilate_px(mask_u8, r):
    inv = (mask_u8 < 128).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    return ((dist <= r) * 255).astype(np.uint8)


def person_on_card(name, spec):
    crop = cv2.imread(D + spec["crop"]); mask = cv2.imread(D + spec["mask"], 0)
    S = spec["s"] * K
    ex, ey = spec["eyes"]; tx, ty = EYES_T[name]
    ox = tx * K - ex * S; oy = ty * K - ey * S
    wc, hc = crop.shape[1], crop.shape[0]
    mar = 60 * K
    x0 = max(0, int(math.floor((-mar - ox) / S))); x1 = min(wc, int(math.ceil((W + mar - ox) / S)))
    y0 = max(0, int(math.floor((-mar - oy) / S))); y1 = min(hc, int(math.ceil((H + mar - oy) / S)))
    sub, subm = crop[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    pw, ph = int(round((x1 - x0) * S)), int(round((y1 - y0) * S))
    ink, m = stylize_k(sub, subm, (pw, ph), spec)
    px, py = int(round(ox + x0 * S)), int(round(oy + y0 * S))

    mk = Image.new("L", (W, H), 0); mk.paste(Image.fromarray(m), (px, py))
    inkimg = Image.new("L", (W, H), 255); inkimg.paste(Image.fromarray(ink), (px, py))
    border = Image.fromarray(dilate_px(np.asarray(mk), 15 * K))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh = Image.new("RGBA", (W, H), INK + (255,)); sh.putalpha(border)
    layer.alpha_composite(sh, (16 * K, 18 * K)) if False else None
    shifted = Image.new("L", (W, H), 0); shifted.paste(border, (16 * K, 18 * K))
    sh.putalpha(shifted); layer.alpha_composite(sh)
    wh = Image.new("RGBA", (W, H), (247, 247, 244, 255)); wh.putalpha(border); layer.alpha_composite(wh)
    pers = Image.merge("RGBA", (inkimg, inkimg, inkimg, mk)); layer.alpha_composite(pers)
    # star
    R = spec["star_r"] * K
    sp = mc.star_poly(tx * K, ty * K, R, R * 0.4, spec["star_rot"])
    fill = Image.new("L", (W, H), 0); ImageDraw.Draw(fill).polygon(sp, fill=int(255 * 0.30))
    pk = Image.new("RGBA", (W, H), PINK + (255,)); pk.putalpha(fill.filter(ImageFilter.GaussianBlur(1.2 * K)))
    layer.alpha_composite(pk)
    ImageDraw.Draw(layer).line(sp + [sp[0]], fill=INK + (200,), width=5 * K)
    return layer


def build(name, spec):
    size = (W, H)
    bg = ml.paper(size, spec["seed"], K)
    bg.alpha_composite(ml.scribbles(random.Random(spec["seed"] + 100), size, K))
    bg.alpha_composite(person_on_card(name, spec))
    bg.alpha_composite(ml.doodle_stars(size, K))
    bg.alpha_composite(ml.splatter(random.Random(spec["seed"] + 200), size, K))
    arr = np.asarray(bg.convert("RGB")).astype(np.float32)
    noise = np.random.RandomState(spec["seed"] + 3).normal(0, 4.5, (CH, CW)).astype(np.float32)
    noise = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
    arr += noise
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, spec in ml.PEOPLE.items():
        if ONLY and name not in ONLY:
            continue
        im = build(name, spec)
        im.crop((BLEED * K, BLEED * K, (BLEED + 1260) * K, (BLEED + 1760) * K)).save(OUT + f"{name}-punk-sans-texte-HD-x{K}.png")
        im.save(OUT + f"{name}-punk-sans-texte-HD-x{K}-fond-perdu.png")
        print("ok", name, im.size)
