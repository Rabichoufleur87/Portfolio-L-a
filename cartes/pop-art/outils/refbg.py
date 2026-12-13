import numpy as np, cv2, math, sys
from PIL import Image, ImageDraw
up = cv2.imread("ref_up.png"); rgb = cv2.cvtColor(up, cv2.COLOR_BGR2RGB)
h, w = up.shape[:2]
hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV); V = hsv[..., 2].astype(int); S = hsv[..., 1].astype(int)
stripe = np.load("stripe_mask.npy").astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(stripe)
k2 = np.zeros_like(stripe)
for k in range(1, n):
    if st[k, cv2.CC_STAT_AREA] > 8000: k2[lab == k] = 1
dark = ((V < 75)).astype(np.uint8)
roi = np.zeros_like(dark); roi[180:, 380:1600] = 1
roi[1300:, 280:1600] = 1
dark &= roi
u = (dark | k2).astype(np.uint8)
u = cv2.morphologyEx(u, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
n, lab, st, _ = cv2.connectedComponentsWithStats(u)
c = lab[1100, 800]                                                   # a pixel on the figure (chest/arm)
fig = (lab == c).astype(np.uint8)
# fill holes
pad = cv2.copyMakeBorder(fig, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
inv = (1 - pad).astype(np.uint8); ff = np.zeros((inv.shape[0] + 2, inv.shape[1] + 2), np.uint8)
cv2.floodFill(inv, ff, (0, 0), 2)
fig = ((inv[2:-2, 2:-2] != 2)).astype(np.uint8)
fig = cv2.dilate(fig, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
np.save("fig_mask.npy", fig)
v = rgb.copy(); v[fig > 0] = (255, 0, 255)
Image.fromarray(v).resize((800, 1042)).save("fig_prev.png")
print(int(fig.sum()))
