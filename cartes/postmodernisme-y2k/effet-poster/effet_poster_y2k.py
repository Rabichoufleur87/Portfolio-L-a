#!/usr/bin/env python3
"""Effet « vieux poster Y2K » des cartes postmodernisme.

    python effet_poster_y2k.py carte.png carte-poster.png                 texture seule (grain, plis, poussières, halo)
    python effet_poster_y2k.py carte.png carte-poster.png --couleurs      + virage bleu-lavande / peaux orangées (pour une photo sans texte)
    python effet_poster_y2k.py carte.png carte-poster.png --chrome texte.png   lettres chromées à partir d'un PNG transparent de ton texte
    python effet_poster_y2k.py carte.png carte-chrome.png --texte-auto   CARTE ENTIÈRE : repère ton texte (bleu-vert à contour jaune) et le met en lettres chromées
    python effet_poster_y2k.py --calques                                  écrit les calques PNG pour Illustrator

Il faut : Python 3, numpy, opencv-python, pillow.   --force 0.6 = plus léger   --seed 2 = autre emplacement des poussières
"""
import argparse, math, random
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFilter

LUM = np.array([0.299, 0.587, 0.114], np.float32)


def couleurs(rgb):
    f = rgb.astype(np.float32) / 255.0
    f = np.clip((f - 0.5) * 1.18 + 0.5, 0, 1)
    mx, mn = f.max(2), f.min(2)
    sat = cv2.GaussianBlur((mx - mn) / (mx + 1e-4), (0, 0), 7)
    lum = f @ LUM
    neutral = np.clip(1.0 - sat * 2.6, 0, 1)[..., None]
    lav = np.array([0.70, 0.73, 0.97], np.float32)[None, None, :]
    f = f * (1 - neutral * (lum[..., None] ** 1.2) * (1 - lav))
    f += neutral * ((1 - lum[..., None]) ** 1.6) * np.array([0.13, 0.08, 0.26], np.float32)
    g = f @ LUM
    f = g[..., None] + (f - g[..., None]) * (1.0 + 0.55 * (1 - neutral))
    f += (1 - neutral) * np.array([0.07, -0.015, -0.07], np.float32)[None, None, :]
    return np.clip(0.07 + f * 0.92, 0, 1)


def halo(f, force=1.0):
    bright = np.clip((f - 0.62) / 0.38, 0, 1)
    return np.clip(f + cv2.GaussianBlur(bright, (0, 0), 16) * np.array([0.10, 0.05, 0.11], np.float32) * force, 0, 1)


def plis_masque(h, w, rs, seed):
    rr = random.Random(seed)
    lay = np.zeros((h, w), np.float32); dk = np.zeros((h, w), np.float32)
    x0 = w * 0.50 + rr.uniform(-6, 6); y0 = h * 0.51 + rr.uniform(-6, 6)
    col = np.arange(w) - x0; row = np.arange(h) - y0
    lay += np.exp(-(col ** 2) / (2 * 1.6 ** 2))[None, :]; dk += np.exp(-((col - 4) ** 2) / (2 * 3.5 ** 2))[None, :]
    lay += np.exp(-(row ** 2) / (2 * 1.6 ** 2))[:, None]; dk += np.exp(-((row - 4) ** 2) / (2 * 3.5 ** 2))[:, None]
    brk = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 3); brk = (brk - brk.mean()) / (brk.std() + 1e-6)
    lay = np.clip(lay * np.clip(0.80 + brk * 0.35, 0, 1.2), 0, 1)
    return lay, dk


def plis(f, rs, seed, force=1.0):
    h, w = f.shape[:2]
    lay, dk = plis_masque(h, w, rs, seed)
    f = f + (1 - f) * (lay[..., None] * 0.80 * force)
    f = f * (1 - np.clip(dk * 0.12 * force, 0, 0.2)[..., None])
    sp = cv2.dilate((rs.rand(h, w) < 0.0022 * force).astype(np.uint8), np.ones((2, 2), np.uint8)).astype(np.float32)
    near = np.clip(cv2.GaussianBlur(lay, (0, 0), 25) * 6, 0, 1) + 0.25
    return np.clip(f + (1 - f) * (sp * np.clip(near, 0, 1) * 0.55)[..., None], 0, 1)


def poussieres_calque(w, h, seed):
    rr = random.Random(seed); k = max(w, h) / 1880.0
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0)); dr = ImageDraw.Draw(lay)
    for _ in range(170):
        x, y, r = rr.uniform(0, w), rr.uniform(0, h), (abs(rr.gauss(0, 1.8)) + 0.6) * k
        dr.ellipse([x - r, y - r, x + r, y + r], fill=(255, 250, 245, rr.randint(70, 170)) if rr.random() < 0.7 else (40, 25, 50, rr.randint(60, 130)))
    return lay.filter(ImageFilter.GaussianBlur(0.6 * k))


def grain_poussieres(f, rs, seed, force=1.0):
    h, w = f.shape[:2]
    g = cv2.GaussianBlur(rs.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.9) * 2.0
    luma = f @ LUM
    f = f + (g * 0.058 * force * (0.55 + 0.9 * (1 - np.abs(luma - 0.5) * 1.2)))[..., None]
    f = f + cv2.GaussianBlur(rs.normal(0, 1, (h, w, 3)).astype(np.float32), (0, 0), 1.1) * 0.012 * force
    low = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 55); low = (low - low.mean()) / (low.std() + 1e-6)
    f = f * (1 + low[..., None] * 0.018 * force)
    img = Image.fromarray((np.clip(f, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    img.alpha_composite(poussieres_calque(w, h, seed))
    return np.asarray(img.convert("RGB")).astype(np.float32) / 255.0


def chrome(f, A, rs, warp=3.5):
    """lettres bulles chromées : A = masque du texte (0..1, même taille que la carte)"""
    h, w = f.shape[:2]
    k = max(w, h) / 1880.0
    if warp > 0:
        dx = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 24 * k); dy = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 24 * k)
        dx = (dx - dx.mean()) / (dx.std() + 1e-6) * warp * k; dy = (dy - dy.mean()) / (dy.std() + 1e-6) * warp * k
        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        A = cv2.remap(A.astype(np.float32), xx + dx, yy + dy, cv2.INTER_LINEAR, borderValue=0)
    A = A.astype(np.float32)
    A = np.clip((cv2.GaussianBlur(A, (0, 0), 3.0 * k) - 0.5) * 6 + 0.5, 0, 1)
    hgt = cv2.GaussianBlur(A, (0, 0), 14 * k)
    gx = cv2.Sobel(hgt, cv2.CV_32F, 1, 0, ksize=3) * 9.0 / k; gy = cv2.Sobel(hgt, cv2.CV_32F, 0, 1, ksize=3) * 9.0 / k
    n = np.dstack([-gx, -gy, np.ones_like(gx)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    L = np.array([-0.45, -0.65, 0.62], np.float32); L /= np.linalg.norm(L)
    diff = np.clip(n @ L, 0, 1)
    Hv = L + np.array([0, 0, 1], np.float32); Hv /= np.linalg.norm(Hv)
    spec = np.clip(n @ Hv, 0, 1) ** 38
    t = np.clip(0.5 - n[..., 1] * 3.2, 0, 1)[..., None]
    sky, mid, ground = np.array([0.80, 0.92, 1.00]), np.array([0.28, 0.58, 0.90]), np.array([0.10, 0.30, 0.62])
    env = np.where(t < 0.5, ground + (mid - ground) * (t * 2), mid + (sky - mid) * ((t - 0.5) * 2))
    col = (np.array([0.50, 0.76, 0.95], np.float32) * 0.45 + env * 0.55) * (0.70 + 0.50 * diff[..., None]) + spec[..., None] * 0.85
    inner = A * (1 - cv2.GaussianBlur(A, (0, 0), 7 * k))
    col = np.clip(col * (1 - 0.40 * np.clip(inner * 2.6, 0, 1))[..., None], 0, 1)
    dist = cv2.distanceTransform((A < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    ring1 = np.clip(1 - np.abs(dist - 6 * k) / (3.5 * k), 0, 1)
    ring2 = np.clip(1 - np.abs(dist - 17 * k) / (9.5 * k), 0, 1) * 0.85
    sh = np.zeros_like(A); sh[int(16 * k):, int(10 * k):] = A[:-int(16 * k), :-int(10 * k)]; sh = cv2.GaussianBlur(sh, (0, 0), 14 * k)
    out = f * (1 - sh[..., None] * 0.38) + np.array([0.16, 0.10, 0.34])[None, None, :] * (sh[..., None] * 0.38)
    out = out * (1 - ring2[..., None]) + np.array([0.52, 0.60, 0.80])[None, None, :] * ring2[..., None]
    out = out * (1 - ring1[..., None]) + np.array([0.84, 0.91, 0.38])[None, None, :] * ring1[..., None]
    return out * (1 - A[..., None]) + col * A[..., None]


def detecter_texte(rgb, teinte=96, teinte_contour=32):
    """masque du texte : remplissage de couleur unie (teinte OpenCV 0-179, 96 = bleu-vert) + contour (32 = jaune)"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    fill = ((np.abs(H - teinte) <= 8) & (S > 90) & (V > 60) & (V < 200)).astype(np.uint8)
    fill = cv2.morphologyEx(fill, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fill)
    keep = np.zeros_like(fill)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] > 400: keep[lab == k] = 1
    near = cv2.dilate(keep, np.ones((13, 13), np.uint8))
    out = ((np.abs(H - teinte_contour) <= 10) & (S > 120) & (V > 140)).astype(np.uint8) & near
    return cv2.morphologyEx(keep | out, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def chrome_sur_carte(rgb, seed=1, echelle=2, force=1.0, teinte=96, teinte_contour=32, masque=None):
    """remplace le texte de la carte par des lettres chromées ; le reste de la carte n'est pas touché"""
    rs = np.random.RandomState(seed)
    h0, w0 = rgb.shape[:2]
    m0 = (masque if masque is not None else detecter_texte(rgb, teinte, teinte_contour)).astype(np.float32)
    w, h = w0 * echelle, h0 * echelle
    up = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LANCZOS4).astype(np.float32) / 255.0
    A = cv2.resize(m0, (w, h), interpolation=cv2.INTER_CUBIC)
    A = np.clip((cv2.GaussianBlur(A, (0, 0), 1.2 * echelle) - 0.5) * 4 + 0.5, 0, 1)
    A = cv2.dilate(A, np.ones((2 * echelle + 1, 2 * echelle + 1), np.uint8))
    out = chrome(up, A, rs, warp=0)
    k = max(w, h) / 1880.0
    chg = np.clip(np.abs(out - up).max(2) * 4, 0, 1)
    M = cv2.GaussianBlur(chg, (0, 0), 2 * k)[..., None]
    # same fold lines as the card (same seed), only over the new lettering
    lay, dk = plis_masque(1880, 1380, np.random.RandomState(seed), seed)
    lay = cv2.resize(lay, (w, h)); dk = cv2.resize(dk, (w, h))
    out = out + (1 - out) * (lay[..., None] * 0.80 * force * M)
    out = out * (1 - (np.clip(dk * 0.12 * force, 0, 0.2)[..., None] * M))
    # grain only where the lettering was drawn
    g = cv2.GaussianBlur(rs.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.9 * echelle) * 2.0
    luma = out @ LUM
    out = out + (g * 0.058 * force * (0.55 + 0.9 * (1 - np.abs(luma - 0.5) * 1.2)))[..., None] * M
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def appliquer(rgb, seed=1, force=1.0, avec_couleurs=False, masque_texte=None):
    rs = np.random.RandomState(seed)
    f = (couleurs(rgb) if avec_couleurs else rgb.astype(np.float32) / 255.0)
    f = halo(f, force)
    if masque_texte is not None:
        f = chrome(f, masque_texte, rs)
    f = plis(f, rs, seed, force)
    f = grain_poussieres(f, rs, seed, force)
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def calques(W=1380, H=1880, seed=1):
    rs = np.random.RandomState(seed)
    lay, dk = plis_masque(H, W, rs, seed)
    a = np.zeros((H, W, 4), np.uint8); a[..., :3] = 255; a[..., 3] = (np.clip(lay * 0.80, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(a, "RGBA").save("calque-plis-clairs.png")
    b = np.zeros((H, W, 4), np.uint8); b[..., 3] = (np.clip(dk * 0.12, 0, 0.2) * 255).astype(np.uint8)
    Image.fromarray(b, "RGBA").save("calque-plis-ombre.png")
    poussieres_calque(W, H, seed).save("calque-poussieres.png")
    n = rs.normal(0, 1, (H, W)).astype(np.float32); n = cv2.GaussianBlur(n, (0, 0), 0.9) * 2.0
    low = cv2.GaussianBlur(rs.rand(H, W).astype(np.float32), (0, 0), 55); low = (low - low.mean()) / (low.std() + 1e-6)
    Image.fromarray(np.clip(128 + n * 0.058 * 255 * 0.9 + low * 5, 0, 255).astype(np.uint8), "L").save("calque-grain-incrustation.png")
    print("calques écrits")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("entree", nargs="?"); ap.add_argument("sortie", nargs="?")
    ap.add_argument("--force", type=float, default=1.0); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--couleurs", action="store_true"); ap.add_argument("--chrome")
    ap.add_argument("--calques", action="store_true")
    ap.add_argument("--texte-auto", action="store_true", help="carte entière : repère le texte par sa couleur et le remplace par des lettres chromées")
    ap.add_argument("--echelle", type=int, default=2); ap.add_argument("--teinte", type=int, default=96); ap.add_argument("--teinte-contour", type=int, default=32)
    a = ap.parse_args()
    if a.calques:
        calques(seed=a.seed)
    elif a.entree and a.sortie and a.texte_auto:
        im = np.array(Image.open(a.entree).convert("RGB"))
        Image.fromarray(chrome_sur_carte(im, a.seed, a.echelle, a.force, a.teinte, a.teinte_contour)).save(a.sortie)
        print("ok", a.sortie)
    elif a.entree and a.sortie:
        im = np.array(Image.open(a.entree).convert("RGB"))
        m = None
        if a.chrome:
            m = np.array(Image.open(a.chrome).convert("RGBA").resize((im.shape[1], im.shape[0])))[..., 3].astype(np.float32) / 255.0
        Image.fromarray(appliquer(im, a.seed, a.force, a.couleurs, m)).save(a.sortie)
        print("ok", a.sortie)
    else:
        ap.print_help()
