import sys, os, math
import numpy as np
from PIL import Image

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-0/s/317799179840/scratchpad/px/out/"
ONLY = sys.argv[2:] if len(sys.argv) > 2 else None

GW, GH = 28, 39            # visible grid (card 63 x 88 mm), 1 cell = 45 px = 2.25 mm
M = 2                      # extra cells around, for the bleed
CELL = 45
xs = np.arange(-M, GW + M); ys = np.arange(-M, GH + M)
X, Y = np.meshgrid(xs, ys)
CX = (GW - 1) / 2          # 13.5
BLACK = (24, 22, 26)


def ell(cx, cy, rx, ry):
    return ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1.0


def rect(x0, x1, y0, y1):
    return (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)


def pts(lst):
    m = np.zeros(X.shape, bool)
    for (x, y) in lst:
        m |= (X == x) & (Y == y)
    return m


def rnd(pct, salt=0):
    h = ((X + 11) * 73856093) ^ ((Y + 7) * 19349663) ^ (salt * 83492791)
    return (np.abs(h) % 100) < pct


def shift(m, dx, dy):
    """value at (x, y) <- m at (x - dx, y - dy)"""
    out = np.zeros_like(m)
    H, W = m.shape
    ys0, ys1 = max(0, dy), min(H, H + dy); xs0, xs1 = max(0, dx), min(W, W + dx)
    out[ys0:ys1, xs0:xs1] = m[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def sym(lst):
    """mirror a list of (x, y) around the vertical axis (x -> 27 - x)"""
    return lst + [(GW - 1 - x, y) for (x, y) in lst]


class Canvas:
    def __init__(self):
        self.img = np.zeros(X.shape + (3,), np.uint8)
        self.used = np.zeros(X.shape, bool)
        self.layers = {}

    def paint(self, mask, color, name=None):
        self.img[mask] = color
        self.used |= mask
        if name: self.layers[name] = mask.copy()

    def finish(self):
        # black outline around the whole silhouette (4-neighbours of used pixels)
        n = shift(self.used, 1, 0) | shift(self.used, -1, 0) | shift(self.used, 0, 1) | shift(self.used, 0, -1)
        outline = n & ~self.used
        self.img[outline] = BLACK
        return self.img


def shade_rims(c, mask, base, light, dark, sparse=11):
    """top-left rim lighter, bottom-right rim darker, a few sparkles: simple pixel-art shading"""
    tl = mask & ~shift(mask, 1, 1)            # pixel whose up-left neighbour is outside
    br = mask & ~shift(mask, -1, -1)          # pixel whose down-right neighbour is outside
    sp = mask & rnd(5, sparse)
    c.paint(mask, base)
    c.paint(mask & (tl | sp) & ~br, light)
    c.paint(mask & br & ~tl, dark)


def build(name):
    c = Canvas()
    # ---------------- palettes (colours picked from the photos) ----------------
    if name == "mere":
        SK, SKD, SKL = (246, 199, 165), (226, 165, 132), (251, 214, 186)
        HR, HRL, HRD = (74, 46, 36), (112, 72, 54), (50, 30, 24)
        CL, CLL, CLD = (58, 58, 66), (84, 84, 94), (40, 40, 46)
    elif name == "fille":
        SK, SKD, SKL = (250, 214, 190), (232, 170, 140), (254, 226, 208)
        HR, HRL, HRD = (150, 100, 62), (196, 140, 86), (116, 74, 44)
        CL, CLL, CLD = (216, 216, 220), (236, 236, 240), (184, 184, 192)
    else:
        SK, SKD, SKL = (242, 201, 176), (219, 165, 138), (249, 218, 198)
        HR, HRL, HRD = (92, 54, 40), (128, 80, 58), (64, 36, 28)
        CL, CLL, CLD = (135, 174, 214), (170, 200, 232), (100, 140, 184)
    BLUSH = (244, 150, 150)
    NOSE = (214, 130, 100)
    EYE = BLACK

    # ---------------- body ----------------
    hw = np.where(Y < 25, -1, 4 + (Y - 25) * 2.6)
    body = (np.abs(X - CX) <= hw) & (Y >= 25)
    shade_rims(c, body, CL, CLL, CLD, 13)

    if name == "fille":
        c.paint(rect(6, 21, 17, 27) & ~body, HRD)
    # ---------------- neck ----------------
    neck = rect(11, 16, 22, 27) & ~body | rect(11, 16, 22, 26)
    c.paint(neck, SK)
    c.paint(rect(11, 16, 24, 27) & neck, SKD)               # shadow under the chin

    # ---------------- clothes details ----------------
    if name == "mere":
        # turtleneck collar + ribbed knit
        collar = rect(10, 17, 24, 26)
        c.paint(collar, CLL)
        c.paint(collar & ((X % 2) == 0), CL)
        rib = body & (Y >= 28) & ((X % 2) == 0)
        c.paint(rib, CLD)
    elif name == "fille":
        c.paint(rect(10, 17, 26, 27), CLD)                  # round neckline rib
        c.paint(rect(11, 16, 26, 26), SKD)
        # blue "college" print on the chest
        blue = (42, 84, 200)
        letters = []
        for x0 in (7, 10, 13, 16, 19):
            letters += [(x0, 33), (x0, 34), (x0, 35), (x0 + 1, 33), (x0 + 1, 35)]
        c.paint(pts(letters), blue)
    else:
        # V seam + gold necklace with pendant
        seam = pts([(5 + i, 28 + i) for i in range(9)] + [(22 - i, 28 + i) for i in range(9)])
        c.paint(seam & body, CLD)
        gold = (226, 178, 62)
        chain = pts([(10, 26), (11, 27), (11, 28), (12, 29), (12, 30), (13, 31), (14, 31), (15, 30), (15, 29), (16, 28), (16, 27), (17, 26)])
        c.paint(chain, gold)
        c.paint(pts([(13, 32), (14, 32), (13, 33), (14, 33)]), gold)
        c.paint(pts([(13, 32)]), (255, 226, 130))

    # ---------------- long hair behind / beside (girl) ----------------
    if name == "fille":
        wave = np.round(1.3 * np.sin(Y * 0.85)).astype(int)
        left = (X >= 0 + wave) & (X <= 6 + wave) & (Y >= 17) & (Y <= 35)
        left &= ~((X >= 7) & (Y < 25))
        left &= ~((X >= 8) & (Y >= 25))
        right = (X >= 21 - wave) & (X <= 27 - wave) & (Y >= 17) & (Y <= 35)
        right &= ~((X <= 20) & (Y < 25))
        right &= ~((X <= 19) & (Y >= 25))
        curtain = left | right
        c.paint(curtain, HR)
        hl = curtain & (rnd(10, 5) | (rnd(35, 6) & ((X + Y) % 4 == 0)))
        c.paint(hl, HRL)
        c.paint(curtain & ~shift(curtain, -1, -1) & ~hl, HRD)

    # ---------------- face ----------------
    face = ell(CX, 15.3, 8.4 if name == "mere" else 8.9, 8.5)
    if name == "mere":
        hairline = 8.6 + 0.085 * (X - CX) ** 2
    elif name == "fille":
        hairline = 9.0 + 0.10 * (X - CX) ** 2 * (np.abs(X - CX) / 8.0)
        hairline = np.where(X < CX, hairline - 0.6, hairline + 0.8)       # side-swept parting
    else:
        hairline = 10.6 + 0.035 * (X - CX) ** 2
    skin = face & (Y >= hairline)
    ears = np.zeros(X.shape, bool)
    if name == "mere":
        ears = rect(4, 4, 15, 17) | rect(23, 23, 15, 17)
        c.paint(ears, SK)
    c.paint(skin, SK)
    # jaw shadow, cheek light
    tl = skin & ~shift(skin, 1, 1)
    br = skin & ~shift(skin, -1, -1)
    c.paint(br & ~tl & (Y > 17), SKD)
    c.paint(skin & shift(~skin & ~face, 0, 0) & False, SKD)

    # ---------------- hair on top ----------------
    if name == "mere":
        head = ell(CX, 13.0, 11.3, 10.4)
        hair = head & ~skin & ~ears & (Y <= 17)
    elif name == "fille":
        head = ell(CX, 13.0, 11.8, 11.0)
        hair = head & ~skin & (Y <= 17)
        hair |= ell(CX, 10.0, 12.3, 8.5) & ~skin & (Y <= 17)
    else:
        head = ell(CX, 12.4, 12.6, 10.3)
        bumps = np.zeros(X.shape, bool)
        for k in range(0, 360, 24):
            a = math.radians(k)
            bx = CX + 12.3 * math.cos(a); by = 12.4 + 10.0 * math.sin(a)
            if by < 19:
                bumps |= ell(bx, by, 2.2, 2.2)
        hair = (head | bumps) & ~skin & (Y <= 20)
    # keep the head silhouette in front of the neck / body
    c.paint(hair, HR)
    if name == "mere":
        part = pts([(13, y) for y in range(3, 9)] + [(14, y) for y in range(3, 9)])
        c.paint(part & hair, HRD)
    hl = hair & (rnd(8, 3) | (~shift(hair, 1, 1) & rnd(45, 4)))
    c.paint(hl, HRL)
    edge_dark = hair & ~shift(hair, -1, -1)
    c.paint(edge_dark & ~hl, HRD)
    if name == "fille":
        # bangs shadow on the forehead
        c.paint(skin & shift(hair, 0, 1), SKD)

    # ---------------- features ----------------
    # eyes: 1 x 2 black pixels, like the reference; cheeks pink; mouth tiny; nose = 2 darker pixels
    eyes = pts(sym([(9, 15), (9, 16)]))
    blush = pts(sym([(6, 18), (7, 18)]))
    nose = pts([(13, 18), (14, 18)])
    if name == "mere":
        mouth = pts([(12, 20), (13, 20), (14, 20), (15, 20), (16, 19)])
    elif name == "fille":
        mouth = pts([(13, 20), (14, 20)])
    else:
        mouth = pts([(12, 20), (13, 20), (14, 20), (15, 20), (11, 19), (16, 19)])
    if name == "fille":
        freckles = pts([(10, 17), (12, 17), (15, 17), (17, 17), (9, 19), (18, 19)])
        c.paint(freckles, SKD)
        lashes = pts([(8, 14), (19, 14), (8, 15), (19, 15)])
        c.paint(lashes, EYE)
        c.paint(pts([(9, 14), (18, 14)]), (60, 60, 70))
    if name == "grandma" or name == "grand-mere":
        frame = (178, 112, 62)
        lens = (252, 236, 222)
        for (a, b) in ((6, 11), (16, 21)):
            c.paint(rect(a, b, 14, 17), frame)
            c.paint(rect(a + 1, b - 1, 15, 16), lens)
        c.paint(rect(12, 15, 15, 15), frame)
        c.paint(pts([(5, 15), (22, 15), (4, 14), (23, 14)]), frame)
        c.paint(pts([(24, 20), (3, 20)]), (43, 77, 143))                  # small blue earrings
    c.paint(blush, BLUSH)
    c.paint(nose, NOSE)
    c.paint(eyes, EYE)
    c.paint(mouth, EYE)
    if name == "mere":
        # hoop earrings
        c.paint(pts([(4, 18), (4, 19), (23, 18), (23, 19)]), (206, 210, 216))
    return c.finish()


# ---------------- rendering ----------------
def grid_background(w, h, ox, oy):
    """white grid paper: thin light lines every cell, darker line every 5 cells (like the reference)"""
    img = np.full((h, w, 3), 255, np.uint8)
    for gx in range(-M, GW + M + 1):
        px = ox + gx * CELL
        major = (gx % 5 == 0)
        col = (120, 120, 126) if major else (206, 206, 212)
        t = 3 if major else 2
        if 0 <= px < w:
            img[:, max(0, px - t // 2): px + (t + 1) // 2] = col
    for gy in range(-M, GH + M + 1):
        py = oy + gy * CELL
        major = (gy % 5 == 0)
        col = (120, 120, 126) if major else (206, 206, 212)
        t = 3 if major else 2
        if 0 <= py < h:
            img[max(0, py - t // 2): py + (t + 1) // 2, :] = col
    return img


def render(sprite):
    vh, vw = sprite.shape[:2]
    W, H = vw * CELL, vh * CELL
    bg = grid_background(W, H, M * CELL, M * CELL)
    big = np.kron(sprite, np.ones((CELL, CELL, 1), np.uint8))
    empty = (sprite.sum(axis=2) == 0)
    mask = np.kron(~empty, np.ones((CELL, CELL), bool))
    out = bg.copy()
    out[mask] = big[mask]
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name in ("grand-mere", "fille", "mere"):
        if ONLY and name not in ONLY:
            continue
        spr = build(name)
        full = render(spr)
        # trim origin = cell (0, 0) = pixel (M * CELL); bleed = 60 px around it
        t0 = M * CELL
        bleed = full[t0 - 60: t0 - 60 + 1880, t0 - 60: t0 - 60 + 1380]
        trim = bleed[60:60 + 1760, 60:60 + 1260]
        Image.fromarray(trim).save(OUT + f"{name}-pixelart.png")
        Image.fromarray(bleed).save(OUT + f"{name}-pixelart-fond-perdu.png")
        small = spr[M:M + GH, M:M + GW]
        a = np.where((small.sum(axis=2) == 0)[..., None], np.array([255, 255, 255]), small).astype(np.uint8)
        Image.fromarray(a).save(OUT + f"{name}-sprite-{GW}x{GH}.png")
        print("ok", name, trim.shape)
