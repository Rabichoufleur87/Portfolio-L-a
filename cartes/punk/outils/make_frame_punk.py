import sys, os
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, "/home/user/Portfolio-L-a/cartes/new-wave/filtre-ancien")

OUT = sys.argv[1]
TW, TH, BL = 1260, 1760, 60
W, H = TW + 2 * BL, TH + 2 * BL
INK, PAPER, PINK = (18, 16, 15), (247, 247, 244), (238, 92, 181)


def inside_mask(thick, seed, amp=1.0):
    rs = np.random.RandomState(seed)
    t = BL + thick

    def edge(n):
        a = cv2.GaussianBlur(rs.rand(1, n).astype(np.float32), (0, 0), 22)[0]
        b = cv2.GaussianBlur(rs.rand(1, n).astype(np.float32), (0, 0), 5)[0]
        c = cv2.GaussianBlur(rs.rand(1, n).astype(np.float32), (0, 0), 1.2)[0]
        z = lambda v: (v - v.mean()) / (v.std() + 1e-6)
        return (z(a) * 6.0 + z(b) * 3.2 + z(c) * 1.4) * amp
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dl, dr, dt, db = edge(H)[:, None], edge(H)[:, None], edge(W)[None, :], edge(W)[None, :]
    return (xx > t + dl) & (xx < W - t - dr) & (yy > t + dt) & (yy < H - t - db)


def halftone_cov(dist, band, cell=15):
    """toner dots that shrink towards the inner edge (photocopy fade)"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    s2 = np.sqrt(2)
    u, v = (xx + yy) / s2, (xx - yy) / s2
    uc, vc = (np.floor(u / cell) + 0.5) * cell, (np.floor(v / cell) + 0.5) * cell
    d = np.hypot(u - uc, v - vc)
    cov = np.clip(dist / band, 0, 1)
    return (d < cell * 0.78 * np.sqrt(cov)) | (dist >= band)


def finish(rgb, alpha):
    out = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.clip(alpha * 255, 0, 255).astype(np.uint8)])
    return Image.fromarray(out, "RGBA")


def black(seed=2):
    rs = np.random.RandomState(seed)
    ins = inside_mask(80, seed)
    dist = cv2.distanceTransform((~ins).astype(np.uint8), cv2.DIST_L2, 5)
    solid = halftone_cov(dist, 46)
    alpha = ((~ins) & solid).astype(np.float32)
    # toner dropouts: tiny holes in the black
    holes = cv2.dilate((rs.rand(H, W) < 0.0016).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    alpha[holes & (dist > 46)] = 0
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.7)
    rgb = np.empty((H, W, 3), np.float32); rgb[:] = INK
    rgb += rs.normal(0, 5.0, (H, W, 1))
    return finish(rgb, alpha)


def white(seed=3):
    rs = np.random.RandomState(seed)
    ins = inside_mask(80, seed, 1.15)
    out = (~ins)
    # black shadow cast on the card, offset down-right, like the character stickers
    sh = np.zeros((H, W), np.uint8); sh[16:, 14:] = out[:-16, :-14]
    sh_only = (sh > 0) & ins
    rgb = np.empty((H, W, 3), np.float32); rgb[:] = PAPER
    rgb += rs.normal(0, 3.0, (H, W, 1))
    low = cv2.GaussianBlur(rs.rand(H, W).astype(np.float32), (0, 0), 30)
    rgb += ((low - low.mean()) / (low.std() + 1e-6) * 2.5)[..., None]
    rgb[sh_only] = INK
    alpha = (out | sh_only).astype(np.float32)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.8)
    return finish(rgb, alpha)


def pink(seed=4):
    rs = np.random.RandomState(seed)
    ins = inside_mask(80, seed)
    out = ~ins
    ring_in = cv2.dilate(ins.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
    ring = ring_in & out                                       # ~10 px band along the inner edge
    shifted = np.zeros_like(ring); shifted[5:, 4:] = ring[:-5, :-4]   # misregistered pink
    base = out & ~ring
    rgb = np.empty((H, W, 3), np.float32); rgb[:] = INK
    rgb += rs.normal(0, 5.0, (H, W, 1))
    pk = shifted & out
    rgb[pk] = PINK
    rgb[ring & ~pk] = INK
    alpha = out.astype(np.float32)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.7)
    return finish(rgb, alpha)


os.makedirs(OUT, exist_ok=True)
for name, f in (("cadre-punk-noir-photocopie", black), ("cadre-punk-blanc-decoupe", white), ("cadre-punk-noir-et-rose", pink)):
    img = f()
    img.save(OUT + f"{name}-fond-perdu.png")
    img.crop((BL, BL, BL + TW, BL + TH)).save(OUT + f"{name}.png")
    print("ok", name)
