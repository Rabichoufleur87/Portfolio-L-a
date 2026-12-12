#!/usr/bin/env python3
"""Filtre « vieille photo / vieux papier » utilisé pour les cartes New Wave.

Utilisation (sur n'importe quelle image) :
    python filtre_ancien.py image.png image-ancienne.png
    python filtre_ancien.py image.png image-ancienne.png --force 0.6     (filtre plus léger)
    python filtre_ancien.py --calques                                    (régénère les calques PNG transparents)

Il faut : Python 3, numpy, opencv-python, pillow  ->  pip install numpy opencv-python pillow
"""
import argparse, math, random
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def calque_defauts(w, h, seed=1, force=1.0):
    """poussières, poils, rayures et plis, sur fond transparent"""
    rnd = random.Random(seed)
    k = max(w, h) / 1880.0
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0)); dr = ImageDraw.Draw(lay)
    for _ in range(int(260 * force)):
        x, y = rnd.uniform(0, w), rnd.uniform(0, h); r = (abs(rnd.gauss(0, 2.4)) + 0.8) * k
        col = (250, 250, 240, rnd.randint(110, 220)) if rnd.random() < 0.65 else (20, 25, 25, rnd.randint(90, 190))
        dr.ellipse([x - r, y - r, x + r, y + r], fill=col)
    for _ in range(int(9 * force)):
        x, y = rnd.uniform(0, w), rnd.uniform(0, h); pts = [(x, y)]; a = rnd.uniform(0, 6.28)
        for _ in range(8):
            a += rnd.uniform(-0.7, 0.7); x += 14 * k * math.cos(a); y += 14 * k * math.sin(a); pts.append((x, y))
        dr.line(pts, fill=(20, 22, 22, 150) if rnd.random() < 0.6 else (245, 245, 235, 150), width=max(1, int(2 * k)))
    for _ in range(int(5 * force)):
        x = rnd.uniform(0, w); y0 = rnd.uniform(-100, h * 0.6); L = rnd.uniform(h * 0.2, h * 0.7)
        dr.line([(x, y0), (x + rnd.uniform(-8, 8) * k, y0 + L)], fill=(250, 248, 236, rnd.randint(60, 120)), width=max(1, int(rnd.choice([1, 2]) * k)))
    for (x0, y0, x1, y1) in [(w * 0.50, 0, w * 0.505, h), (0, h * 0.52, w, h * 0.515)]:
        dr.line([(x0 + 3 * k, y0 + 3 * k), (x1 + 3 * k, y1 + 3 * k)], fill=(10, 20, 20, 60), width=max(1, int(4 * k)))
        dr.line([(x0, y0), (x1, y1)], fill=(250, 248, 236, 85), width=max(1, int(3 * k)))
    return lay.filter(ImageFilter.GaussianBlur(0.8 * k))


def calque_bords(w, h, force=1.0):
    """bords assombris (noir transparent)"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    a = 0.30 * force * np.clip(r - 0.55, 0, 1) ** 1.6
    out = np.zeros((h, w, 4), np.uint8); out[..., 3] = np.clip(a * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def calque_grain(w, h, seed=1):
    """grain gris moyen (128) à mettre en fusion « Incrustation » / « Overlay »"""
    rs = np.random.RandomState(seed)
    n = rs.normal(0, 16.0, (h, w)).astype(np.float32)
    low = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 40 * max(w, h) / 1880.0)
    n += (low - low.mean()) / (low.std() + 1e-6) * 7.0
    return Image.fromarray(np.clip(128 + n, 0, 255).astype(np.uint8), "L")


def appliquer(rgb, seed=1, force=1.0):
    """rgb : tableau numpy h x w x 3 (RGB, uint8). Retourne l'image vieillie (RGB, uint8)."""
    rs = np.random.RandomState(seed)
    h, w = rgb.shape[:2]
    k = max(w, h) / 1880.0
    img = rgb.astype(np.float32)
    s = 0.45 * force
    img = img * (1 - s) + cv2.GaussianBlur(img, (0, 0), 1.8 * k) * s                       # adoucir
    sh = np.roll(img[..., 0], int(3 * k), axis=1); sh = np.roll(sh, int(2 * k), axis=0); img[..., 0] = sh  # décalage du rouge
    img = img * (1 - 0.14 * force) + 26 * force                                              # fané : noirs relevés, contraste réduit
    img += np.array([7, 3, -9], np.float32) * force                                          # teinte chaude
    img += rs.normal(0, 9.0 * force, (h, w, 1)).astype(np.float32)                           # grain
    low = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 40 * k)
    img += ((low - low.mean()) / (low.std() + 1e-6) * 5.0 * force)[..., None]                # taches de ton
    img = np.clip(img, 0, 255)
    base = Image.fromarray(img.astype(np.uint8)).convert("RGBA")
    base.alpha_composite(calque_bords(w, h, force))
    base.alpha_composite(calque_defauts(w, h, seed, force))
    return np.asarray(base.convert("RGB"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("entree", nargs="?"); ap.add_argument("sortie", nargs="?")
    ap.add_argument("--force", type=float, default=1.0, help="1 = comme les cartes, 0.5 = plus léger")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--calques", action="store_true", help="écrit les calques PNG transparents (1380 x 1880 px)")
    a = ap.parse_args()
    if a.calques:
        W, H = 1380, 1880
        calque_defauts(W, H, a.seed).save("calque-poussieres-rayures-plis.png")
        calque_bords(W, H).save("calque-bords-sombres.png")
        calque_grain(W, H, a.seed).save("calque-grain-incrustation.png")
        print("calques écrits")
    elif a.entree and a.sortie:
        im = np.array(Image.open(a.entree).convert("RGB"))
        Image.fromarray(appliquer(im, a.seed, a.force)).save(a.sortie)
        print("ok", a.sortie)
    else:
        ap.print_help()
