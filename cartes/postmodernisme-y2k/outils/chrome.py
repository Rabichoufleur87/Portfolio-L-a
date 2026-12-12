import math
import numpy as np, cv2
from PIL import Image


def _poly_mask(pts, size):
    m = np.zeros((size, size), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(pts)).astype(np.int32)], 255)
    return m


def star_pts(size):
    """asymmetric, spiky star with one long tail (like a speed-star sticker)"""
    c = size / 2
    tips = [(-105, 0.50), (-8, 0.98), (62, 0.46), (140, 0.62), (212, 0.95)]
    inner = 0.29
    pts = []
    for i, (a, r) in enumerate(tips):
        ang = math.radians(a)
        pts.append((c + r * c * math.cos(ang), c + r * c * math.sin(ang)))
        a2 = (a + tips[(i + 1) % len(tips)][0] + (360 if i == len(tips) - 1 else 0)) / 2
        ang2 = math.radians(a2)
        pts.append((c + inner * c * math.cos(ang2), c + inner * c * math.sin(ang2)))
    return pts


def flower_pts(size, n=5, wob=0.24):
    c = size / 2
    out = []
    for k in range(720):
        t = 2 * math.pi * k / 720
        r = 0.70 * c * (1 + wob * math.cos(n * t + 0.3) + 0.04 * math.cos(2 * n * t + 1.0))
        out.append((c + r * math.cos(t), c + r * math.sin(t)))
    return out


def tube(mask_poly, width):
    d_in = cv2.distanceTransform(mask_poly, cv2.DIST_L2, 5)
    ring = ((mask_poly > 0) & (d_in <= width)).astype(np.uint8) * 255
    return ring


def shade(ring, width):
    d = cv2.distanceTransform(ring, cv2.DIST_L2, 5)
    half = max(2.0, width / 2.0)
    h = np.clip(d / half, 0, 1) ** 0.55
    hs = cv2.GaussianBlur(h, (0, 0), max(1.5, width * 0.06))
    k = half * 1.15
    gx = cv2.Sobel(hs, cv2.CV_32F, 1, 0, ksize=3) / 8.0 * k
    gy = cv2.Sobel(hs, cv2.CV_32F, 0, 1, ksize=3) / 8.0 * k
    n = np.dstack([-gx, -gy, np.ones_like(gx)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    t = 0.5 + 0.5 * n[..., 1] * 1.5 + 0.12 * n[..., 0]
    v = 0.52 + 0.46 * np.cos(2 * math.pi * (t * 1.45 + 0.08))                      # banded studio reflections
    v += 0.10 * np.sin(n[..., 0] * 7.0)
    L = np.array([-0.45, -0.6, 0.66], np.float32); L /= np.linalg.norm(L)
    Hv = L + np.array([0, 0, 1], np.float32); Hv /= np.linalg.norm(Hv)
    spec = np.clip(n @ Hv, 0, 1) ** 70
    v = np.clip(v, 0.05, 1.0) * (0.72 + 0.28 * h) + spec * 0.9
    tint = np.array([0.88, 0.95, 1.02], np.float32)
    rgb = np.clip(v[..., None] * tint + 0.03, 0, 1)
    a = cv2.GaussianBlur((ring > 0).astype(np.float32), (0, 0), 0.9)
    return rgb, a


def sprite(kind, size=640):
    pts = star_pts(size) if kind == "star" else flower_pts(size)
    poly = _poly_mask(pts, size)
    width = size * (0.044 if kind == "star" else 0.105)
    ring = tube(poly, width)
    rgb, a = shade(ring, width)
    # soft contact shadow
    sh = np.zeros_like(a); sh[12:, 8:] = a[:-12, :-8]; sh = cv2.GaussianBlur(sh, (0, 0), size * 0.02)
    out = np.zeros((size, size, 4), np.float32)
    out[..., :3] = rgb * a[..., None]                                              # premultiplied
    out[..., 3] = a
    shadow = np.zeros_like(out); shadow[..., 3] = sh * 0.35
    shadow[..., :3] = 0
    comp = shadow.copy()
    comp[..., :3] = shadow[..., :3] * (1 - a[..., None]) + out[..., :3]
    comp[..., 3] = shadow[..., 3] * (1 - a) + a
    return comp                                                                    # premultiplied RGBA


def to_pil(sp):
    a = sp[..., 3:4]
    rgb = np.where(a > 1e-4, sp[..., :3] / np.maximum(a, 1e-4), 0)
    return Image.fromarray((np.clip(np.dstack([rgb, a[..., 0]]), 0, 1) * 255).astype(np.uint8), "RGBA")


if __name__ == "__main__":
    import sys
    out = sys.argv[1]
    s1, s2 = to_pil(sprite("star")), to_pil(sprite("flower"))
    bg = Image.new("RGBA", (1400, 700), (170, 165, 235, 255))
    bg.alpha_composite(s1, (30, 30)); bg.alpha_composite(s2, (720, 30))
    bg.convert("RGB").save(out)
