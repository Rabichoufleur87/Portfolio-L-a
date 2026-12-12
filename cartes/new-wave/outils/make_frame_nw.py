import sys, os
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, "/home/user/Portfolio-L-a/cartes/new-wave/filtre-ancien")
import filtre_ancien as fa

OUT = sys.argv[1]
TW, TH, BL = 1260, 1760, 60


def frame(thick, line=False, seed=5):
    W, H = TW + 2 * BL, TH + 2 * BL                      # canvas with bleed; trim starts at BL
    rs = np.random.RandomState(seed)
    t = BL + thick                                       # inner edge distance from the canvas edge

    def edge(n):                                         # smooth + fine wobble along an edge, in px
        a = cv2.GaussianBlur(rs.rand(1, n).astype(np.float32), (0, 0), 18)[0]
        b = cv2.GaussianBlur(rs.rand(1, n).astype(np.float32), (0, 0), 2)[0]
        return ((a - a.mean()) / (a.std() + 1e-6)) * 2.0 + ((b - b.mean()) / (b.std() + 1e-6)) * 0.8
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dl, dr = edge(H)[:, None], edge(H)[:, None]
    dt, db = edge(W)[None, :], edge(W)[None, :]
    inside = (xx > t + dl) & (xx < W - t - dr) & (yy > t + dt) & (yy < H - t - db)
    alpha = (~inside).astype(np.float32)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.9)
    # worn black: lifted blacks, grain, blotches
    base = np.full((H, W, 3), (36, 36, 38), np.float32)
    base += rs.normal(0, 7.0, (H, W, 1)).astype(np.float32)
    low = cv2.GaussianBlur(rs.rand(H, W).astype(np.float32), (0, 0), 40)
    base += ((low - low.mean()) / (low.std() + 1e-6) * 4.0)[..., None]
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGBA")
    if line:                                             # thin pale line inside the black
        li = inside | cv2.dilate(inside.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        ring = li & ~inside
        arr = np.asarray(img).copy(); arr[ring] = (190, 190, 184, 255)
        img = Image.fromarray(arr)
        alpha = np.maximum(alpha, ring.astype(np.float32))
    # same dust / scratches / creases as the cards, only on the frame
    img.alpha_composite(fa.calque_defauts(W, H, 1))
    out = np.asarray(img).copy()
    out[..., 3] = np.clip(alpha * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


os.makedirs(OUT, exist_ok=True)
for name, thick, line in (("cadre-noir", 80, False), ("cadre-noir-fin", 50, False), ("cadre-noir-liseré", 80, True)):
    f = frame(thick, line)
    f.save(OUT + f"{name}-fond-perdu.png")
    f.crop((BL, BL, BL + TW, BL + TH)).save(OUT + f"{name}.png")
    print("ok", name, f.size)
