import sys, os, math, random
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

D = "/tmp/claude-0/s/317799179840/scratchpad/y2k/"
IMG = "/tmp/claude-0/-home-user-Portfolio-L-a/04820583-2ba6-58bc-a9f1-66c0a2eca17b/images/"
OUT = sys.argv[1] if len(sys.argv) > 1 else D + "out/"
ONLY = sys.argv[2:] if len(sys.argv) > 2 else None

TW, TH, BL = 1260, 1760, 60
W, H = TW + 2 * BL, TH + 2 * BL
FONT = D + "fonts/BagelFatOne-Regular.ttf"

# face boxes from the detector (x, y, w, h); K = region width / face width; ey = height of the face centre on the card
PEOPLE = {
    "grand-mere": dict(f="116.jpg", face=(278, 126, 97, 97), K=1.95, cy=0.58, title="GRANDMA", seed=3),
    "mere":       dict(f="118.jpg", face=(183, 70, 74, 74),  K=2.6, cy=0.56, title="MOM", seed=5),
    "pere":       dict(f="117.jpg", face=(171, 112, 103, 103), K=2.5, cy=0.56, title="DAD", seed=7),
}


def sr_up(im):
    try:
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel("/tmp/claude-0/s/317799179840/scratchpad/sr/EDSR_x4.pb"); sr.setModel("edsr", 4)
        return sr.upsample(im)
    except Exception as e:
        print("sr failed:", e)
        return cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_LANCZOS4)


def crop_photo(spec):
    ck = D + "cache_" + spec["f"] + f"_{spec['K']}_{spec['cy']}.npy"
    if os.path.exists(ck):
        return np.load(ck)
    out = _crop_photo(spec)
    np.save(ck, out)
    return out


def _crop_photo(spec):
    im = cv2.cvtColor(np.array(Image.open(IMG + spec["f"]).convert("RGB")), cv2.COLOR_RGB2BGR)
    x, y, w, h = spec["face"]
    Wr = w * spec["K"]; Hr = Wr * H / W
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = cx - Wr / 2, cy - spec["cy"] * Hr
    pad = int(max(0, -x0, -y0, x0 + Wr - im.shape[1], y0 + Hr - im.shape[0])) + 2
    im = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    x0, y0 = int(round(x0 + pad)), int(round(y0 + pad))
    sub = im[y0:y0 + int(round(Hr)), x0:x0 + int(round(Wr))]
    sub = sr_up(sub)
    return cv2.cvtColor(cv2.resize(sub, (W, H), interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_BGR2RGB)


def grade(rgb):
    """poster look: neutrals go lavender-blue, shadows go purple, skin stays hot orange-red, strong saturation"""
    f = rgb.astype(np.float32) / 255.0
    f = np.clip((f - 0.5) * 1.18 + 0.5, 0, 1)                                     # contrast
    mx, mn = f.max(2), f.min(2)
    sat = (mx - mn) / (mx + 1e-4)
    lum = f @ np.array([0.299, 0.587, 0.114], np.float32)
    sat = cv2.GaussianBlur(sat, (0, 0), 7)
    neutral = np.clip(1.0 - sat * 2.6, 0, 1)[..., None]
    # bright neutrals -> lavender; dark neutrals -> deep violet
    lav = np.array([0.70, 0.73, 0.97], np.float32)[None, None, :]
    f = f * (1 - neutral * (lum[..., None] ** 1.2) * (1 - lav))
    f += neutral * ((1 - lum[..., None]) ** 1.6) * np.array([0.13, 0.08, 0.26], np.float32)
    # saturate and warm up the coloured areas (skin -> orange-red)
    g = f @ np.array([0.299, 0.587, 0.114], np.float32)
    s = 1.0 + 0.55 * (1 - neutral)
    f = g[..., None] + (f - g[..., None]) * s
    warm = (1 - neutral) * np.array([0.07, -0.015, -0.07], np.float32)[None, None, :]
    f += warm
    # lifted blacks
    f = 0.07 + f * 0.92
    return np.clip(f, 0, 1)


def halation(f):
    bright = np.clip((f - 0.62) / 0.38, 0, 1)
    bl = cv2.GaussianBlur(bright, (0, 0), 16)
    return np.clip(f + bl * np.array([0.10, 0.05, 0.11], np.float32), 0, 1)


def warp(mask, rs, amp=9, sig=26):
    h, w = mask.shape
    dx = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), sig); dy = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), sig)
    dx = (dx - dx.mean()) / (dx.std() + 1e-6) * amp; dy = (dy - dy.mean()) / (dy.std() + 1e-6) * amp
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(mask, xx + dx, yy + dy, cv2.INTER_LINEAR, borderValue=0)


def ref_size(target_w=1100):
    f1 = ImageFont.truetype(FONT, 400)
    l, t, r, b = f1.getbbox("GRANDMA")
    return int(400 * target_w / (r - l))


def title_mask(text, rs, size):
    font = ImageFont.truetype(FONT, size)
    # draw letter by letter with a little rotation and vertical jitter, like the poster
    adv, parts = 0, []
    for ch in text:
        l, t, r, b = font.getbbox(ch)
        gi = Image.new("L", (r - l + 160, b - t + 160), 0)
        ImageDraw.Draw(gi).text((80 - l, 80 - t), ch, font=font, fill=255)
        gi = gi.rotate(rs.uniform(-4, 4), resample=Image.BICUBIC, expand=True)
        parts.append((adv, gi)); adv += int((r - l) * 1.04)
    total = adv + 100
    hh = max(p[1].height for p in parts) + 120
    canvas = Image.new("L", (total + 160, hh), 0)
    for ox, gi in parts:
        canvas.paste(Image.new("L", gi.size, 255), (ox + 40, int(30 + rs.uniform(-14, 14))), gi)
    bb = canvas.getbbox(); canvas = canvas.crop(bb)
    return np.asarray(canvas).astype(np.float32) / 255.0


def style_title(base, mask_small, rs, cy):
    """paste a chrome-bubble title (blue, glossy, yellow-green outline) into base (float RGB, H x W x 3)"""
    mh, mw = mask_small.shape
    A = np.zeros((H, W), np.float32)
    ox, oy = (W - mw) // 2, int(cy - mh / 2)
    A[oy:oy + mh, ox:ox + mw] = mask_small
    A = warp(A, rs, 3.5, 24)
    A = cv2.GaussianBlur(A, (0, 0), 3.0); A = np.clip((A - 0.5) * 6 + 0.5, 0, 1)      # smooth, liquid edges
    hgt = cv2.GaussianBlur(A, (0, 0), 14)
    gx = cv2.Sobel(hgt, cv2.CV_32F, 1, 0, ksize=3) * 9.0; gy = cv2.Sobel(hgt, cv2.CV_32F, 0, 1, ksize=3) * 9.0
    n = np.dstack([-gx, -gy, np.ones_like(gx)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    L = np.array([-0.45, -0.65, 0.62], np.float32); L /= np.linalg.norm(L)
    diff = np.clip(n @ L, 0, 1)
    Hv = L + np.array([0, 0, 1], np.float32); Hv /= np.linalg.norm(Hv)
    spec = np.clip(n @ Hv, 0, 1) ** 38
    t = np.clip(0.5 - n[..., 1] * 3.2, 0, 1)                                          # chrome environment: sky above, dark below
    sky, mid, ground = np.array([0.80, 0.92, 1.00]), np.array([0.28, 0.58, 0.90]), np.array([0.10, 0.30, 0.62])
    env = np.where(t[..., None] < 0.5, ground + (mid - ground) * (t[..., None] * 2), mid + (sky - mid) * ((t[..., None] - 0.5) * 2))
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    fill = np.array([0.50, 0.76, 0.95], np.float32) * (1 - yy * 0.0)
    col = (fill * 0.45 + env * 0.55) * (0.70 + 0.50 * diff[..., None]) + spec[..., None] * 0.85
    inner = A * (1 - cv2.GaussianBlur(A, (0, 0), 7))
    col *= (1 - 0.40 * np.clip(inner * 2.6, 0, 1))[..., None]
    col = np.clip(col, 0, 1)
    dist = cv2.distanceTransform((A < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    ring1 = np.clip(1 - np.abs(dist - 6) / 3.5, 0, 1)                                 # yellow-green line
    ring2 = np.clip(1 - np.abs(dist - 17) / 9.5, 0, 1) * 0.85                         # grey-lavender bevel
    sh = np.zeros_like(A); sh[16:, 10:] = A[:-16, :-10]; sh = cv2.GaussianBlur(sh, (0, 0), 14)
    out = base.copy()
    out = out * (1 - sh[..., None] * 0.38) + np.array([0.16, 0.10, 0.34])[None, None, :] * (sh[..., None] * 0.38)
    out = out * (1 - ring2[..., None]) + np.array([0.52, 0.60, 0.80])[None, None, :] * ring2[..., None]
    out = out * (1 - ring1[..., None]) + np.array([0.84, 0.91, 0.38])[None, None, :] * ring1[..., None]
    out = out * (1 - A[..., None]) + col * A[..., None]
    return out


import importlib.util as _iu
_cs = _iu.spec_from_file_location("chrome", D + "chrome.py"); chrome = _iu.module_from_spec(_cs); _cs.loader.exec_module(chrome)
_SPR = {}
PLACE = [("star", 440, (1010, 1580), -14), ("flower", 250, (770, 1645), 15), ("star", 170, (1165, 1335), 28),
         ("flower", 130, (1175, 1205), -8), ("star", 95, (615, 1575), 40)]


def add_chrome(f):
    for kind, size, (cx, cy), rot in PLACE:
        if kind not in _SPR: _SPR[kind] = chrome.sprite(kind, 640)
        sp = _SPR[kind]
        M = cv2.getRotationMatrix2D((320, 320), rot, size / 640.0)
        n = int(math.ceil(size * 1.5))
        M[0, 2] += n / 2 - 320; M[1, 2] += n / 2 - 320
        w = cv2.warpAffine(sp, M, (n, n), flags=cv2.INTER_AREA if size < 640 else cv2.INTER_LINEAR, borderValue=0)
        x0, y0 = int(cx + BL - n / 2), int(cy + BL - n / 2)
        xs, ys = max(0, x0), max(0, y0); xe, ye = min(W, x0 + n), min(H, y0 + n)
        if xe <= xs or ye <= ys: continue
        part = w[ys - y0:ye - y0, xs - x0:xe - x0]
        a = part[..., 3:4]
        f[ys:ye, xs:xe] = f[ys:ye, xs:xe] * (1 - a) + part[..., :3]
    return f


def creases(f, rs, seed):
    """poster fold lines: pale worn crease + dark edge, broken up with noise; plus scuffs"""
    rr = random.Random(seed)
    lay = np.zeros((H, W), np.float32); dk = np.zeros((H, W), np.float32)
    xv = BL + TW * 0.50 + rr.uniform(-6, 6); yh = BL + TH * 0.51 + rr.uniform(-6, 6)
    for x0 in (xv,):
        col = (np.arange(W) - x0)
        lay += np.exp(-(col ** 2) / (2 * 1.6 ** 2))[None, :]
        dk += np.exp(-((col - 4) ** 2) / (2 * 3.5 ** 2))[None, :]
    row = (np.arange(H) - yh)
    lay += np.exp(-(row ** 2) / (2 * 1.6 ** 2))[:, None]
    dk += np.exp(-((row - 4) ** 2) / (2 * 3.5 ** 2))[:, None]
    brk = cv2.GaussianBlur(rs.rand(H, W).astype(np.float32), (0, 0), 3); brk = (brk - brk.mean()) / (brk.std() + 1e-6)
    lay = np.clip(lay * np.clip(0.80 + brk * 0.35, 0, 1.2), 0, 1)
    wear = np.clip(lay + dk * 0.0, 0, 1)
    f = f + (1 - f) * (wear[..., None] * 0.80)                                         # light crease
    f = f * (1 - np.clip(dk * 0.12, 0, 0.2)[..., None])                               # soft dark side
    # scuffs: pale specks, denser near the crease and the borders
    sp = rs.rand(H, W) < 0.0022
    sp = cv2.dilate(sp.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(np.float32)
    near = np.clip(cv2.GaussianBlur(lay, (0, 0), 25) * 6, 0, 1) + 0.25
    f = f + (1 - f) * (sp * np.clip(near, 0, 1) * 0.55)[..., None]
    return np.clip(f, 0, 1)


def grain_dust(f, rs):
    g = rs.normal(0, 1, (H, W)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 0.9) * 2.0
    luma = f @ np.array([0.299, 0.587, 0.114], np.float32)
    amt = 0.058 * (0.55 + 0.9 * (1 - np.abs(luma - 0.5) * 1.2))
    f = f + (g * amt)[..., None]
    c = cv2.GaussianBlur(rs.normal(0, 1, (H, W, 3)).astype(np.float32), (0, 0), 1.1) * 0.012
    f = f + c
    low = cv2.GaussianBlur(rs.rand(H, W).astype(np.float32), (0, 0), 55); low = (low - low.mean()) / (low.std() + 1e-6)
    f = f * (1 + low[..., None] * 0.018)
    img = Image.fromarray((np.clip(f, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(lay)
    rr = random.Random(int(rs.randint(0, 10 ** 6)))
    for _ in range(170):
        x, y, r = rr.uniform(0, W), rr.uniform(0, H), abs(rr.gauss(0, 1.8)) + 0.6
        dr.ellipse([x - r, y - r, x + r, y + r], fill=(255, 250, 245, rr.randint(70, 170)) if rr.random() < 0.7 else (40, 25, 50, rr.randint(60, 130)))
    img.alpha_composite(lay.filter(ImageFilter.GaussianBlur(0.6)))
    return np.asarray(img.convert("RGB")).astype(np.float32) / 255.0


def build(name, spec, with_title, photo):
    rs = np.random.RandomState(spec["seed"])
    f = halation(grade(photo))
    if with_title:
        m = title_mask(spec["title"], rs, ref_size())
        f = style_title(f, m, rs, BL + 250)
    f = add_chrome(f)
    f = creases(f, rs, spec["seed"])
    f = grain_dust(f, rs)
    return Image.fromarray((np.clip(f, 0, 1) * 255).astype(np.uint8))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, spec in PEOPLE.items():
        if ONLY and name not in ONLY:
            continue
        photo = crop_photo(spec)
        for tag, wt in (("avec-texte", True), ("sans-texte", False)):
            im = build(name, spec, wt, photo)
            im.save(OUT + f"{name}-y2k-{tag}-fond-perdu.png")
            im.crop((BL, BL, BL + TW, BL + TH)).save(OUT + f"{name}-y2k-{tag}.png")
        print("ok", name)
