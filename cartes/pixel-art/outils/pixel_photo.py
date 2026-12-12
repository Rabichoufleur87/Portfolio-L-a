import sys, os, math
import cv2
import numpy as np
from PIL import Image

IMG = "/tmp/claude-0/-home-user-Portfolio-L-a/04820583-2ba6-58bc-a9f1-66c0a2eca17b/images/"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-0/s/317799179840/scratchpad/pp/out/"
COLS = int(sys.argv[2]) if len(sys.argv) > 2 else 28
ONLY = sys.argv[3:] if len(sys.argv) > 3 else None

TW, TH, BL = 1260, 1760, 60
CELL = TW // COLS                                  # 45 px for 28 columns, 35 px for 36
M = 2
ROWS = math.ceil(TH / CELL)

PEOPLE = {
    "grand-mere": dict(f="108.jpg", face=(110, 249, 417, 417), fc=(14.0, 18.0)),
    "fille":      dict(f="107.jpg", face=(127, 230, 437, 437), fc=(14.0, 18.0)),
    "mere":       dict(f="106.jpg", face=(158, 258, 313, 313), fc=(14.0, 18.0)),
}
FACE_CELLS = 18.0 * COLS / 28.0                    # width of the face box, in grid cells


def load(f):
    return np.array(Image.open(IMG + f).convert("RGB"))[..., ::-1].copy()


def prep(im):
    """light touch: a little contrast and colour, sharpened so that eyes and mouth keep their shape"""
    im = cv2.convertScaleAbs(im, alpha=1.08, beta=-6)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.10, 0, 255)
    im = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    blur = cv2.GaussianBlur(im, (0, 0), 2.5)
    return cv2.addWeighted(im, 1.6, blur, -0.6, 0)


def pixelate(name, spec):
    im = load(spec["f"])
    x, y, w, h = spec["face"]
    cp = w / FACE_CELLS                                  # photo pixels per grid cell
    vcols, vrows = COLS + 2 * M, ROWS + 2 * M
    fx, fy = spec["fc"][0] * COLS / 28.0, spec["fc"][1] * ROWS / 39.0
    x0 = (x + w / 2) - (fx + M) * cp
    y0 = (y + h / 2) - (fy + M) * cp
    # sample region in the photo, padded by edge replication where it leaves the picture
    pad = int(cp * 6)
    big = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    rx0, ry0 = int(round(x0)) + pad, int(round(y0)) + pad
    rw, rh = int(round(vcols * cp)), int(round(vrows * cp))
    reg = big[ry0:ry0 + rh, rx0:rx0 + rw]
    reg = prep(reg)
    small = cv2.resize(reg, (vcols, vrows), interpolation=cv2.INTER_AREA)
    # flatten the palette a little, like a limited pixel-art palette
    z = small.reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lab, cen = cv2.kmeans(z, 64, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    small = cen[lab.flatten()].reshape(small.shape).astype(np.uint8)
    return small[..., ::-1]                                # RGB, virtual grid


def render(small):
    big = np.kron(small, np.ones((CELL, CELL, 1), np.uint8))
    t0 = M * CELL
    bleed = big[t0 - BL: t0 - BL + TH + 2 * BL, t0 - BL: t0 - BL + TW + 2 * BL]
    if bleed.shape[0] < TH + 2 * BL:                       # safety: pad the bottom edge
        bleed = np.vstack([bleed, np.repeat(bleed[-1:], TH + 2 * BL - bleed.shape[0], axis=0)])
    trim = bleed[BL:BL + TH, BL:BL + TW]
    return trim, bleed


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, spec in PEOPLE.items():
        if ONLY and name not in ONLY:
            continue
        small = pixelate(name, spec)
        trim, bleed = render(small)
        Image.fromarray(trim).save(OUT + f"{name}-pixelphoto-{COLS}.png")
        Image.fromarray(bleed).save(OUT + f"{name}-pixelphoto-{COLS}-fond-perdu.png")
        Image.fromarray(small[M:M + ROWS, M:M + COLS]).save(OUT + f"{name}-pixelphoto-{COLS}-sprite.png")
        print("ok", name, COLS, "x", ROWS, trim.shape)
