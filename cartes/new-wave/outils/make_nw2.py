import sys, os, math, random
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

D = "/tmp/claude-0/s/317799179840/scratchpad/nw/"
IMG = "/tmp/claude-0/-home-user-Portfolio-L-a/04820583-2ba6-58bc-a9f1-66c0a2eca17b/images/"
OUT = sys.argv[1] if len(sys.argv) > 1 else D + "out/"
ONLY = sys.argv[2:] if len(sys.argv) > 2 else None
LANDSCAPE = os.environ.get("NW_LANDSCAPE") == "1"

TW, TH, BL = (1760, 1260, 60) if LANDSCAPE else (1260, 1760, 60)       # 20 px per mm, 3 mm bleed (BL px)
BAR = 0
FONT = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"

# two palettes (photo tint dark/light, stain colour)
PAL = {
    "teal-orange":   dict(dark=(6, 38, 52), light=(176, 226, 226), stain=(255, 106, 28)),
    "violet-jaune":  dict(dark=(24, 10, 62), light=(214, 196, 250), stain=(236, 255, 40)),
}

# photo files, face boxes (x, y, w, h) from the detector, and title
PEOPLE = {
    "grand-mere": dict(f="93.webp", face=(248, 69, 177, 177), title="GRANDMA", sr=False),
    "mere":       dict(f="92.jpg",  face=(425, 145, 345, 345), title="MOM", sr=False),
    "pere":       dict(f="94.webp", face=(40, 40, 144, 144),  title="DAD", sr=True),
}


def load(f):
    return np.array(Image.open(IMG + f).convert("RGB"))[..., ::-1].copy()


def upscale_sr(im):
    try:
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(D + "../sr/EDSR_x4.pb"); sr.setModel("edsr", 4)
        return sr.upsample(im)
    except Exception as e:
        print("sr failed", e)
        return cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_LANCZOS4)


def crop_around_face(im, face, cw, ch, face_frac=0.52, up=0.50):
    """crop of aspect cw:ch around the face, kept inside the photo (face a bit larger if the photo is small)"""
    x, y, w, h = face
    ih, iw = im.shape[:2]
    W = w / face_frac
    W = min(W, iw, ih * cw / ch)
    H = W * ch / cw
    cx = x + w / 2; cy = y + h * up + H * 0.06
    x0 = int(round(min(max(cx - W / 2, 0), iw - W))); y0 = int(round(min(max(cy - H / 2, 0), ih - H)))
    x1, y1 = int(round(x0 + W)), int(round(y0 + H))
    sub = im[y0:y1, x0:x1]
    s = cw / sub.shape[1]
    sub = cv2.resize(sub, (cw, ch), interpolation=cv2.INTER_LANCZOS4)
    return sub, ((x - x0) * s, (y - y0) * s, w * s, h * s)


def duotone(bgr, dark, light):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g).astype(np.float32) / 255.0
    g = np.clip((g - 0.04) / 0.92, 0, 1) ** 0.95
    d = np.array(dark, np.float32)[None, None, :]; l = np.array(light, np.float32)[None, None, :]
    rgb = d + (l - d) * g[..., None]
    return rgb, g


def ell(mask, cx, cy, rx, ry, val, ang=0):
    cv2.ellipse(mask, (int(cx), int(cy)), (max(1, int(rx)), max(1, int(ry))), ang, 0, 360, val, -1, cv2.LINE_AA)


def stain_mask(shape, face, seed):
    """organic paint-like stain: smooth body, fine ragged edge, holes for eyes / nose / mouth, a few specks"""
    h, w = shape
    fx, fy, fw, fh = face
    rs = np.random.RandomState(seed)
    m = np.zeros((h, w), np.uint8)
    ell(m, fx + fw * 0.50, fy + fh * 0.55, fw * 0.45, fh * 0.52, 255)
    for ex in (0.31, 0.69):
        ell(m, fx + fw * ex, fy + fh * 0.405, fw * 0.185, fh * 0.115, 0)
    ell(m, fx + fw * 0.50, fy + fh * 0.62, fw * 0.14, fh * 0.17, 0)
    ell(m, fx + fw * 0.50, fy + fh * 0.80, fw * 0.215, fh * 0.085, 0)
    m[: int(fy + fh * 0.14), :] = 0
    f = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), fw * 0.03)

    def noise(sig):
        n = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), sig)
        return (n - n.mean()) / (n.std() + 1e-6)
    near = np.clip(cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), fw * 0.10) * 3.2, 0, 1)
    f2 = f + near * (noise(fw * 0.050) * 0.17 + noise(fw * 0.016) * 0.15 + noise(fw * 0.006) * 0.10)
    mk = (f2 > 0.5).astype(np.float32)
    mk = (cv2.GaussianBlur(mk, (0, 0), max(1.0, fw * 0.004)) > 0.5)
    # small holes inside the stain and splashes just outside its edge
    fine = noise(fw * 0.005)
    mk &= ~((f > 0.80) & (fine > 1.9))
    mk |= (f > 0.20) & (f < 0.48) & (fine > 1.75) & (near > 0.6)
    return (mk * 255).astype(np.uint8)


def title_strip(text, width, height, bar_pad_x=34, top_pad=0):
    """white title on black; every A is a V flipped upside down (no crossbar)"""
    ch0 = 220
    font = ImageFont.truetype(FONT, int(ch0 * 1.38))
    glyphs = []
    for c in text:
        src = "V" if c == "A" else c
        l, t, r, b = font.getbbox(src)
        gi = Image.new("L", (r - l + 8, b - t + 8), 0)
        ImageDraw.Draw(gi).text((4 - l, 4 - t), src, font=font, fill=255)
        gi = gi.crop(gi.getbbox())
        if c == "A": gi = gi.transpose(Image.FLIP_TOP_BOTTOM)
        glyphs.append(gi.resize((gi.width, ch0), Image.LANCZOS))
    sx = 1.12
    gap0 = 10
    nat0 = (sum(g.width for g in glyphs) + gap0 * (len(glyphs) - 1)) * sx
    avail = width - 2 * bar_pad_x
    ch_max = (height - top_pad) * 0.70
    ch = int(min(ch_max, avail * ch0 / nat0))
    k = ch / ch0
    ws = [int(round(g.width * k * sx)) for g in glyphs]
    total = sum(ws)
    gaps = len(glyphs) - 1
    gap = int(min(ch * 0.30, (avail - total) / gaps)) if gaps else 0
    gap = max(gap, int(gap0 * k))
    x = (width - (total + gap * gaps)) // 2
    y = top_pad + (height - top_pad - ch) // 2
    strip = Image.new("L", (width, height), 0)
    for g, gw in zip(glyphs, ws):
        strip.paste(g.resize((gw, ch), Image.LANCZOS), (x, y))
        x += gw + gap
    return np.asarray(strip)


def card(name, spec, pal, seed):
    CW, CH = TW + 2 * BL, TH + 2 * BL
    ph = CH
    im = load(spec["f"])
    face = spec["face"]
    if spec["sr"]:
        im = upscale_sr(im); face = tuple(v * 4 for v in face)
    crop, face_c = crop_around_face(im, face, CW, ph)
    rgb, g = duotone(crop, pal["dark"], pal["light"])
    m = stain_mask(g.shape, face_c, seed)
    sm = (m.astype(np.float32) / 255.0)[..., None]
    stain = np.array(pal["stain"], np.float32)[None, None, :] * (0.74 + 0.26 * g[..., None])
    rgb = rgb * (1 - sm) + stain * sm
    # light film grain
    rgb += np.random.RandomState(seed + 9).normal(0, 3.0, rgb.shape).astype(np.float32)
    photo = np.clip(rgb, 0, 255).astype(np.uint8)
    canvas = photo
    return Image.fromarray(canvas)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for pname, pal in {"teal-orange": PAL["teal-orange"]}.items():
        for i, (name, spec) in enumerate(PEOPLE.items()):
            if ONLY and name not in ONLY and pname not in ONLY:
                continue
            c = card(name, spec, pal, 11 + i)
            c.save(OUT + f"{name}-newwave-sans-texte-fond-perdu.png")
            c.crop((BL, BL, BL + TW, BL + TH)).save(OUT + f"{name}-newwave-sans-texte.png")
            print("ok", pname, name)
