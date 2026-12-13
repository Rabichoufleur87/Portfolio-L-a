import math, random, os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw

W, H, BL = 1380, 1880, 60
SS = 2

PAL = {
  "proche-ref": dict(base=(216, 78, 42), ring=[(240, 232, 214), (150, 196, 70), (112, 202, 190), (244, 168, 52), (172, 44, 44)],
                     big=[(244, 168, 52), (172, 44, 44), (112, 202, 190)], sq=[(244, 168, 52), (112, 202, 190), (172, 44, 44), (216, 78, 42)],
                     sqstar=[(172, 44, 44), (60, 60, 140), (200, 60, 50), (255, 255, 255)], panel=(172, 44, 44), stripes=[(240, 230, 230), (214, 120, 170)],
                     extra=[(112, 202, 190), (244, 168, 52), (122, 70, 170), (240, 232, 214)]),
  "autres-couleurs": dict(base=(40, 150, 200), ring=[(255, 255, 255), (255, 214, 30), (238, 90, 150), (122, 70, 170), (230, 60, 60)],
                     big=[(255, 214, 30), (238, 90, 150), (122, 70, 170)], sq=[(255, 214, 30), (238, 90, 150), (122, 70, 170), (255, 138, 30)],
                     sqstar=[(230, 60, 60), (40, 110, 190), (255, 255, 255), (30, 150, 120)], panel=(122, 70, 170), stripes=[(255, 255, 255), (255, 214, 30)],
                     extra=[(255, 138, 30), (230, 60, 60), (255, 255, 255), (238, 90, 150)]),
}


def star(cx, cy, r, rot=-90, k=0.40):
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * k
        a = math.radians(rot + 36 * i); pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def build(p, seed):
    rr = random.Random(seed)
    im = Image.new("RGB", (W * SS, H * SS), p["base"]); d = ImageDraw.Draw(im)
    S = lambda pts: [(x * SS, y * SS) for x, y in pts]
    def stacked(cx, cy, R, rot):
        sc = 1.0
        for i, col in enumerate(p["ring"]):
            d.polygon(S(star(cx, cy, R * sc, rot)), fill=col); sc -= 0.115
    # big stacked stars (left, centre-right, lower right)
    stacked(250, 520, 640, -78)
    stacked(930, 980, 800, -100)
    stacked(1150, 1680, 520, -85)
    # a few flat stars on top
    for (cx, cy, r, c, rot) in [(1130, 470, 280, p["big"][0], -110), (480, 1330, 300, p["big"][1], -75), (640, 1640, 250, p["big"][2], -95)]:
        d.polygon(S(star(cx, cy, r, rot)), fill=c)
    # row of four small squares with a star each (top, right side)
    x0, sw = 560, 205
    for i in range(4):
        d.rectangle([(x0 + i * sw) * SS, 0, (x0 + (i + 1) * sw) * SS, 215 * SS], fill=p["sq"][i])
        d.polygon(S(star(x0 + i * sw + sw / 2, 108, 78, -90 + rr.uniform(-6, 6))), fill=p["sqstar"][i])
    # lower-left panel with white stars
    d.rectangle([0, 1300 * SS, 330 * SS, H * SS], fill=p["panel"])
    for (cx, cy, r) in [(110, 1420, 70), (170, 1580, 100), (210, 1760, 120), (60, 1700, 60)]:
        d.polygon(S(star(cx, cy, r, -90 + rr.uniform(-8, 8))), fill=(250, 246, 240))
    # lower-right striped band
    sh = 80
    for i in range(0, 8):
        y = 1280 + i * sh
        d.rectangle([1170 * SS, y * SS, W * SS, (y + sh) * SS], fill=p["stripes"][i % 2])
    # scattered stars, overlapping
    for _ in range(6):
        cx, cy = rr.uniform(0, W), rr.uniform(0, H); r = rr.choice([70, 100, 140, 190])
        d.polygon(S(star(cx, cy, r, rr.uniform(-110, -70))), fill=rr.choice(p["extra"]))
    a = np.asarray(im.resize((W, H), Image.LANCZOS)).astype(np.float32)
    rs = np.random.RandomState(seed)
    n = cv2.GaussianBlur(rs.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.0) * 5.0
    low = cv2.GaussianBlur(rs.rand(H, W).astype(np.float32), (0, 0), 50); low = (low - low.mean()) / (low.std() + 1e-6) * 3.5
    a = a + n[..., None] + low[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for name, seed in (("proche-ref", 3), ("autres-couleurs", 5)):
        im = build(PAL[name], seed)
        im.save(out + f"fond-pop-{name}-fond-perdu.png"); im.crop((BL, BL, BL + 1260, BL + 1760)).save(out + f"fond-pop-{name}.png")
    a = Image.open(out + "fond-pop-proche-ref.png").resize((630, 880)); b = Image.open(out + "fond-pop-autres-couleurs.png").resize((630, 880))
    s = Image.new("RGB", (1300, 900), "white"); s.paste(a, (10, 10)); s.paste(b, (660, 10)); s.save(out + "sheet.png"); print("ok")
