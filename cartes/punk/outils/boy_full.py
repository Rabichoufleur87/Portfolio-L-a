import cv2, numpy as np
D = "/tmp/claude-0/s/317799179840/scratchpad/punk/"
IMG = "/tmp/claude-0/-home-user-Portfolio-L-a/04820583-2ba6-58bc-a9f1-66c0a2eca17b/images/79.jpg"
im = cv2.imread(IMG); H0, W0 = im.shape[:2]
X0, X1 = 20, 700
c = im[0:H0, X0:X1].copy()
sc = 630 / c.shape[1]
c = cv2.resize(c, (630, int(c.shape[0] * sc)), interpolation=cv2.INTER_LANCZOS4)
h, w = c.shape[:2]
cv2.imwrite(D + "boy3_crop.png", c)
# old person mask (crop of x 130..650, y 20..746, scale 630/520) -> new coordinates
old = cv2.imread(D + "boy_mask.png", 0)
so = 630 / 520
M = np.float32([[sc / so, 0, (130 - X0) * sc], [0, sc / so, 20 * sc]])
oldw = cv2.warpAffine(old, M, (w, h), flags=cv2.INTER_LINEAR)
gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
gc[oldw > 127] = cv2.GC_PR_FGD
# lower body: pants and legs, probable foreground in a central band
low0 = int(746 * sc)
gc[low0:, 90:470] = cv2.GC_PR_FGD
# sure foreground: eroded old mask
er = cv2.erode((oldw > 127).astype(np.uint8), np.ones((31, 31), np.uint8))
gc[er > 0] = cv2.GC_FGD
cv2.ellipse(gc, (300, low0 + 120), (70, 90), 0, 0, 360, cv2.GC_FGD, -1)
gc[:, 560:] = cv2.GC_BGD
gc[:, :25] = cv2.GC_BGD
bgd = np.zeros((1, 65)); fgd = np.zeros((1, 65))
cv2.grabCut(c, gc, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
out = np.where((gc == 1) | (gc == 3), 255, 0).astype(np.uint8)
out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(out)
k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); out = np.where(lab == k, 255, 0).astype(np.uint8)
pad = cv2.copyMakeBorder(out, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
inv = (255 - pad).copy(); ff = np.zeros((inv.shape[0] + 2, inv.shape[1] + 2), np.uint8)
cv2.floodFill(inv, ff, (0, 0), 0)
out = cv2.bitwise_or(out, inv[2:-2, 2:-2])
out = cv2.GaussianBlur(out, (0, 0), 2.0); out = np.where(out > 127, 255, 0).astype(np.uint8)
cv2.imwrite(D + "boy3_mask.png", out)
prev = c.copy(); prev[out == 0] = (prev[out == 0] * 0.15 + np.array([255, 0, 255]) * 0.85).astype(np.uint8)
cv2.imwrite(D + "boy3_prev.png", cv2.resize(prev, None, fx=0.6, fy=0.6))
print(c.shape, sc)
