import cv2, numpy as np
D = "/tmp/claude-0/s/317799179840/scratchpad/punk/"
IMG = "/tmp/claude-0/-home-user-Portfolio-L-a/04820583-2ba6-58bc-a9f1-66c0a2eca17b/images/"
# new, un-cropped crop of the girl photo (full hair, no top cut)
im = cv2.imread(IMG + "81.jpg")
print(im.shape)
x0, x1 = 100, 660
c = im[0:981, x0:x1].copy()
sc = 630 / c.shape[1]
c = cv2.resize(c, (630, int(c.shape[0] * sc)), interpolation=cv2.INTER_LANCZOS4)
cv2.imwrite(D + "girl3_crop.png", c)
hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
blue = ((H >= 98) & (H <= 122) & (S > 165) & (V > 40)).astype(np.uint8) * 255
blue[360:] = 0
blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(blue)
keep = np.zeros_like(blue)
for k in range(1, n):
    if st[k, cv2.CC_STAT_AREA] > 120: keep[lab == k] = 255
hair = keep
cv2.imwrite(D + "girl3_hair.png", hair)
# body from the previous mask (same geometry? re-run grabcut on the new crop instead)
mask = np.zeros(c.shape[:2], np.uint8) + cv2.GC_PR_BGD
mask[hair > 0] = cv2.GC_FGD
cv2.rectangle(mask, (40, 120), (500, c.shape[0] - 2), cv2.GC_PR_FGD, -1)
cv2.ellipse(mask, (290, 330), (60, 80), 0, 0, 360, cv2.GC_FGD, -1)
cv2.ellipse(mask, (300, 640), (110, 150), 0, 0, 360, cv2.GC_FGD, -1)
mask[:, :45] = cv2.GC_BGD; mask[:, 570:] = cv2.GC_BGD
bg = np.zeros((1, 65)); fg = np.zeros((1, 65))
cv2.grabCut(c, mask, None, bg, fg, 6, cv2.GC_INIT_WITH_MASK)
out = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
out = cv2.bitwise_or(out, hair)
out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(out)
k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); out = np.where(lab == k, 255, 0).astype(np.uint8)
out = cv2.GaussianBlur(out, (0, 0), 1.8); out = np.where(out > 127, 255, 0).astype(np.uint8)
cv2.imwrite(D + "girl3_mask.png", out)
prev = c.copy(); prev[out == 0] = (prev[out == 0] * 0.2 + np.array([255, 0, 255]) * 0.8).astype(np.uint8)
cv2.imwrite(D + "girl3_prev.png", cv2.resize(prev, None, fx=0.75, fy=0.75))
print(c.shape)

# ---- cleaner composition: hair (blue only) + face ellipse above y=345, grabcut body below
hair_d = cv2.dilate(hair, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
hair_d = cv2.morphologyEx(hair_d, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
top = hair_d.copy()
cv2.ellipse(top, (276, 262), (68, 118), 0, 0, 360, 255, -1)       # forehead + face + chin
cv2.ellipse(top, (330, 300), (30, 60), 0, 0, 360, 255, -1)        # ear / earring side
fin = np.zeros_like(out)
fin[345:] = out[345:]
fin[:345] = top[:345]
# restrict body x-range
fin[:, :55] = 0; fin[:, 535:] = 0
fin = cv2.morphologyEx(fin, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(fin)
k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); fin = np.where(lab == k, 255, 0).astype(np.uint8)
pad = cv2.copyMakeBorder(fin, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
inv = (255 - pad).copy(); ff = np.zeros((inv.shape[0] + 2, inv.shape[1] + 2), np.uint8)
cv2.floodFill(inv, ff, (0, 0), 0)          # outside (connected through the padding) removed; inv = holes only
fin = cv2.bitwise_or(fin, inv[2:-2, 2:-2])
fin = cv2.GaussianBlur(fin, (0, 0), 1.6); fin = np.where(fin > 127, 255, 0).astype(np.uint8)
cv2.imwrite(D + "girl3_mask.png", fin)
prev = c.copy(); prev[fin == 0] = (prev[fin == 0] * 0.15 + np.array([255, 0, 255]) * 0.85).astype(np.uint8)
cv2.imwrite(D + "girl3_prev.png", cv2.resize(prev, None, fx=0.75, fy=0.75))
