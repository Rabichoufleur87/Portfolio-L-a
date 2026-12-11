import cv2, numpy as np
D = "/tmp/claude-0/s/317799179840/scratchpad/punk/"
im = cv2.imread(D + "grandma_crop.png")
orig = im.copy()
h, w = im.shape[:2]

# 1) smoke -> dark hair-like fill (before touching the cigarette)
smoke = np.zeros((h, w), np.uint8)
cv2.fillPoly(smoke, [np.array([[403, 205], [472, 205], [474, 338], [403, 338]])], 255)
smoke_soft = cv2.GaussianBlur(smoke, (0, 0), 5).astype(np.float32)[..., None] / 255.0
rs = np.random.RandomState(4)
noise = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), 2.0)[..., None]
dark = np.array([26, 22, 24], np.float32)[None, None, :] + (noise - 0.5) * 38
im = (im * (1 - smoke_soft) + dark * smoke_soft).astype(np.uint8)

# 2) cigarette tube: tight mask, small inpainting radius
cig = np.zeros((h, w), np.uint8)
cv2.fillPoly(cig, [np.array([[347, 275], [398, 283], [410, 294], [405, 304], [384, 303], [347, 291]])], 255)
cig = cv2.dilate(cig, np.ones((3, 3), np.uint8))
im = cv2.inpaint(im, cig, 4, cv2.INPAINT_TELEA)

# 3) close the mouth: continue the real lip colour, tapered, plus a soft mouth line
reg = orig[280:292, 318:352].reshape(-1, 3).astype(np.float32)
red = reg[(reg[:, 2] > reg[:, 1] + 28)]
lipc = red.mean(0) if len(red) else np.array([60, 60, 150], np.float32)
lay = np.zeros((h, w, 3), np.float32); amask = np.zeros((h, w), np.float32)
pts = [(352, 285.5, 3.2), (360, 286.5, 3.0), (368, 288, 2.2), (375, 290, 1.2)]
for (x, y, r) in pts:
    cv2.circle(amask, (int(x), int(y)), int(round(r)), 1.0, -1, cv2.LINE_AA)
amask = cv2.GaussianBlur(amask, (0, 0), 0.9)
line = np.zeros((h, w), np.float32)
cv2.polylines(line, [np.array([[349, 290], [360, 291.5], [372, 293.5]], np.float32).astype(np.int32)], False, 1.0, 2, cv2.LINE_AA)
line = cv2.GaussianBlur(line, (0, 0), 0.9) * 0.55
imf = im.astype(np.float32)
imf = imf * (1 - amask[..., None]) + (lipc * 0.9)[None, None, :] * amask[..., None]
imf = imf * (1 - line[..., None]) + np.array([40, 38, 52], np.float32)[None, None, :] * line[..., None]
im = np.clip(imf, 0, 255).astype(np.uint8)
cv2.imwrite(D + "grandma_crop_clean.png", im)

a = orig[200:360, 230:470]; b = im[200:360, 230:470]
cv2.imwrite(D + "mouth_cmp2.png", cv2.resize(np.hstack([a, b]), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
