import numpy as np, cv2, math, sys
from PIL import Image, ImageDraw
sys.argv = ["x"]
import importlib.util
sp = importlib.util.spec_from_file_location("mp", "/tmp/claude-0/s/317799179840/scratchpad/pop/make_pop.py")
mp = importlib.util.module_from_spec(sp); sp.loader.exec_module(mp)

ref = cv2.cvtColor(np.array(Image.open("/tmp/claude-0/-home-user-Portfolio-L-a/04820583-2ba6-58bc-a9f1-66c0a2eca17b/images/128.png").convert("RGB")), cv2.COLOR_RGB2BGR)
sr = cv2.dnn_superres.DnnSuperResImpl_create()
sr.readModel("/tmp/claude-0/s/317799179840/scratchpad/sr/EDSR_x4.pb"); sr.setModel("edsr", 4)
up = sr.upsample(ref)                                                    # 1600 x 2084
cv2.imwrite("ref_up.png", up)
print(up.shape)
rgb = cv2.cvtColor(up, cv2.COLOR_BGR2RGB)
hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
H_, S_, V_ = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
h, w = H_.shape
# stripe colours of the reference: white, pale pink, lilac, mauve (low or medium saturation, light)
cand = (((S_ < 55) & (V_ > 175)) | (((H_ >= 118) | (H_ <= 6)) & (S_ >= 25) & (S_ < 135) & (V_ > 150))).astype(np.uint8)
# central figure only
roi = np.zeros_like(cand)
roi[570:1300, 440:1385] = 1
roi[1300:, 290:1385] = 1
cand &= roi
cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(cand)
keep = np.zeros_like(cand)
for k in range(1, n):
    if st[k, cv2.CC_STAT_AREA] > 4000: keep[lab == k] = 1
np.save("stripe_mask.npy", keep)
v = rgb.copy(); v[keep > 0] = (255, 0, 255)
Image.fromarray(v).resize((800, 1042)).save("stripe_prev.png")
print(int(keep.sum()))

# ---------- second pass: clean the left sliver, then paint the flags ----------
n, lab, st, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8))
keep2 = np.zeros_like(keep)
for k in range(1, n):
    if st[k, cv2.CC_STAT_AREA] > 8000: keep2[lab == k] = 1
keep = keep2
keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
alpha = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.3)
alpha = np.clip((alpha - 0.35) * 2.2, 0, 1)

def flag_ref(code, hh, ww, SH=90):
    lay = np.zeros((hh, ww, 3), np.float32)
    if code == "en":
        lay[:] = 255
        b = 140; cx = 880
        lay[:, cx - b // 2: cx + b // 2] = (206, 17, 38)
        lay[1290 - b // 2: 1290 + b // 2, :] = (206, 17, 38)
        return lay
    idx = np.floor((np.arange(hh)[:, None] - 330) / SH).astype(int)
    lay[:] = np.where((idx % 2 == 0)[..., None], np.array([200, 30, 45], np.float32), np.array([255, 255, 255], np.float32))
    Hc, Wc = 7 * SH, int(0.76 * 13 * SH)
    cx0, cy0 = 300, 1350
    im = Image.fromarray(lay.astype(np.uint8)); d = ImageDraw.Draw(im)
    d.rectangle([cx0, cy0, cx0 + Wc, cy0 + Hc], fill=(35, 55, 150))
    for r in range(9):
        cols = 6 if r % 2 == 0 else 5
        for c in range(cols):
            sx = cx0 + Wc * ((c + (0.5 if r % 2 == 0 else 1.0)) / 6.0); sy = cy0 + Hc * ((r + 0.7) / 9.4)
            d.polygon(mp.star_pts(sx, sy, SH * 0.30), fill=(255, 255, 255))
    return np.asarray(im).astype(np.float32)

# keep the paper shading of the stripes a little (lightness), so it does not look pasted
base_l = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
import os
os.makedirs("ref_out", exist_ok=True)
for code, name in (("en", "angleterre"), ("us", "etats-unis")):
    fl = flag_ref(code, up.shape[0], up.shape[1])
    fl = fl * (0.93 + 0.07 * (base_l[..., None]))
    out = rgb.astype(np.float32) * (1 - alpha[..., None]) + fl * alpha[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    card = cv2.resize(out, (1443, 1880), interpolation=cv2.INTER_AREA)
    x0 = (1443 - 1380) // 2
    card = card[:, x0:x0 + 1380]
    Image.fromarray(card).save(f"ref_out/ref-drapeau-{name}-fond-perdu.png")
    Image.fromarray(card[60:60 + 1760, 60:60 + 1260]).save(f"ref_out/ref-drapeau-{name}.png")
    print("ok", name)
a = Image.open("ref_out/ref-drapeau-angleterre.png").resize((630, 880)); b = Image.open("ref_out/ref-drapeau-etats-unis.png").resize((630, 880))
s = Image.new("RGB", (1300, 900), "white"); s.paste(a, (10, 10)); s.paste(b, (660, 10)); s.save("ref_out/sheet.png")
