import sys, os, math
import numpy as np, cv2
from PIL import Image
OUT = sys.argv[1]
sys.argv = ["x"]
import importlib.util
sp = importlib.util.spec_from_file_location("mp", "/tmp/claude-0/s/317799179840/scratchpad/pop/make_pop.py")
mp = importlib.util.module_from_spec(sp); sp.loader.exec_module(mp)

sys.path.insert(0, '.')
import masks
_orig = mp.person_mask
MANUAL = {'mere': masks.mask_mere, 'grand-pere': masks.mask_gp}
CUR = {}
mp.person_mask = lambda rgb, face, spec=None: MANUAL[CUR['n']](rgb) if CUR['n'] in MANUAL else _orig(rgb, face, spec)

INK = np.array([22, 18, 26], np.uint8)
NAMES = {"grand-mere": "grand-mere", "mere": "mere", "grand-pere": "grand-pere"}


def scan_look(ink, A, rs, s):
    """rough ink edges, pinholes and specks, like a scanned print"""
    h, w = ink.shape
    n1 = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 0.9 * s / 2); n1 = (n1 - n1.mean()) / (n1.std() + 1e-6)
    n2 = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 3.0 * s / 2); n2 = (n2 - n2.mean()) / (n2.std() + 1e-6)
    f = cv2.GaussianBlur(ink, (0, 0), 1.4 * s / 3)
    f = f + 0.10 * n1 + 0.07 * n2
    out = (f > 0.5).astype(np.float32)
    pin = (rs.rand(h, w) < 0.0011); pin = cv2.dilate(pin.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out[pin & (ink > 0.5)] = 0                                          # white pinholes inside the black
    spk = (rs.rand(h, w) < 0.00035); spk = cv2.dilate(spk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out[spk & (A > 0.5) & (ink < 0.5)] = 1                              # a few black specks on the paper
    return cv2.GaussianBlur(out, (0, 0), 0.7)


for name, spec0 in mp.PEOPLE.items():
    spec = dict(spec0); spec["fw"] = 0.55; spec["fcy"] = 0.36
    spec.update({
        "grand-mere": dict(thr_ratio=0.55),
        "mere": dict(hair=(0.95, 0.95), thr_ratio=0.62, clipw=0.88, clipy=1.0),
        "grand-pere": dict(bgcolor=(130, 75, 28), bgthr=70, thr_ratio=0.62),
    }[name])
    CUR['n'] = name
    rs = np.random.RandomState(spec["seed"])
    ink, A, _ = mp.ink_and_alpha(spec)
    # recompute where the photo ends, to cut there (no invented clothes)
    rgb = mp.load(spec["f"]); ih = rgb.shape[0]
    fx, fy, fw, fh = spec["face"]; s = spec["fw"] * mp.W / fw
    ty = spec["fcy"] * mp.H; yb = int(ty + (ih - (fy + fh / 2)) * s)
    A = A.copy(); A[yb:] = 0
    # undo the black extension that make_pop adds below the photo
    ink = ink.copy(); ink[yb:] = 0
    ys, xs = np.where(A > 0.5); y0, y1, x0, x1 = ys.min(), min(ys.max() + 1, yb), xs.min(), xs.max() + 1
    pad = 40
    sl = (slice(max(0, y0 - pad), min(A.shape[0], y1 + pad)), slice(max(0, x0 - pad), min(A.shape[1], x1 + pad)))
    inkc, Ac = ink[sl], A[sl]
    inkr = scan_look(inkc, Ac, rs, s) * (Ac > 0.5)
    # outline of the silhouette (thin black contour like the reference)
    sil = (Ac > 0.5).astype(np.uint8)
    contour = cv2.dilate(sil, np.ones((7, 7), np.uint8)) - sil
    inkr = np.maximum(inkr, contour.astype(np.float32) * (np.clip(cv2.GaussianBlur(rs.rand(*sil.shape).astype(np.float32), (0, 0), 2), 0, 1) > 0.15))
    H_, W_ = sil.shape
    full = np.maximum(sil.astype(np.float32), inkr)                      # silhouette incl. contour
    # 1) black ink only
    a1 = np.dstack([np.broadcast_to(INK, (H_, W_, 3)), (np.clip(inkr, 0, 1) * 255).astype(np.uint8)])
    Image.fromarray(a1, "RGBA").save(OUT + f"{name}-encre-noire.png")
    # 2) white silhouette + black ink
    col = np.where(inkr[..., None] > 0.5, INK[None, None, :].astype(np.float32), np.float32(255)) * np.ones((H_, W_, 3), np.float32)
    col = col * np.clip(inkr[..., None], 0, 1) + 255.0 * (1 - np.clip(inkr[..., None], 0, 1))
    a2 = np.dstack([np.clip(col, 0, 255).astype(np.uint8), (np.clip(full, 0, 1) * 255).astype(np.uint8)])
    Image.fromarray(a2, "RGBA").save(OUT + f"{name}-silhouette-blanche-et-encre.png")
    # 3) light zone (skin and light clothes) = silhouette minus ink, to be filled with a flag or stripes
    light = np.clip(sil.astype(np.float32) - inkr, 0, 1)
    a3 = np.dstack([np.full((H_, W_, 3), 255, np.uint8), (light * 255).astype(np.uint8)])
    Image.fromarray(a3, "RGBA").save(OUT + f"{name}-zone-claire.png")
    # preview on pink
    bg = Image.new("RGBA", (W_, H_), (238, 92, 181, 255)); bg.alpha_composite(Image.fromarray(a2, "RGBA"))
    bg.convert("RGB").save(OUT + f"_prev-{name}.png")
    print("ok", name, (W_, H_))
