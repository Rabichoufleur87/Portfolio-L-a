import numpy as np, cv2, math, os
from PIL import Image, ImageDraw
import importlib.util, sys
sys.argv = ["x"]
sp = importlib.util.spec_from_file_location("mp", "/tmp/claude-0/s/317799179840/scratchpad/pop/make_pop.py")
mp = importlib.util.module_from_spec(sp); sp.loader.exec_module(mp)
up = cv2.imread("ref_up.png"); rgb = cv2.cvtColor(up, cv2.COLOR_BGR2RGB)
h, w = rgb.shape[:2]
fig = np.load("fig_mask.npy").astype(np.uint8)
fig[1050:1230, 940:1240] = 1                                          # fingers
fig = cv2.morphologyEx(fig, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
hole = cv2.dilate(fig, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

# (b) completed version: flat pop stars in the reference palette, then Poisson-blended into the surroundings
img = Image.new("RGB", (w, h), (216, 78, 42)); d = ImageDraw.Draw(img)
def star(cx, cy, r, col, rot=-90): d.polygon(mp.star_pts(cx, cy, r, rot), fill=col)
star(820, 1050, 1000, (244, 168, 52), -84)
star(560, 640, 560, (216, 78, 42), -90)
star(1100, 640, 470, (172, 44, 44), -112)
star(1080, 1500, 620, (112, 202, 190), -100)
star(560, 1500, 520, (172, 44, 44), -70)
star(820, 1850, 480, (240, 232, 214), -90)
star(520, 1050, 330, (112, 202, 190), -95)
star(1150, 1100, 300, (244, 168, 52), -80)
fill = np.asarray(img)
bg = rgb.copy()
ys, xs = np.where(hole > 0)
cx, cy = int((xs.min() + xs.max()) / 2), int((ys.min() + ys.max()) / 2)
m = (hole * 255).astype(np.uint8)
al = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3.0)[..., None]
comp = np.clip(rgb.astype(np.float32) * (1 - al) + fill.astype(np.float32) * al, 0, 255).astype(np.uint8)

def to_card(arr):
    c = cv2.resize(arr, (1443, 1880), interpolation=cv2.INTER_AREA)
    x0 = (1443 - 1380) // 2
    return c[:, x0:x0 + 1380]

os.makedirs("bg_out", exist_ok=True)
# (a) hole version, transparent
a = cv2.GaussianBlur((1 - hole).astype(np.float32), (0, 0), 1.2)
rgba = np.dstack([rgb, (a * 255).astype(np.uint8)])
Image.fromarray(to_card(rgba), "RGBA").save("bg_out/fond-ref-trou-transparent-fond-perdu.png")
Image.fromarray(to_card(rgba)[60:60 + 1760, 60:60 + 1260], "RGBA").save("bg_out/fond-ref-trou-transparent.png")
Image.fromarray(to_card(comp)).save("bg_out/fond-ref-complete-fond-perdu.png")
Image.fromarray(to_card(comp)[60:60 + 1760, 60:60 + 1260]).save("bg_out/fond-ref-complete.png")
# preview
chk = Image.new("RGB", (630, 880), (150, 150, 150))
t = Image.fromarray(to_card(rgba), "RGBA").resize((630, 880)); chk.paste(t, (0, 0), t)
c = Image.fromarray(to_card(comp)).resize((630, 880))
s = Image.new("RGB", (1300, 900), "white"); s.paste(chk, (10, 10)); s.paste(c, (660, 10)); s.save("bg_out/sheet.png")
print("ok")
