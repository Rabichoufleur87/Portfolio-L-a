import cv2, numpy as np, sys
IM = "/tmp/claude-0/-home-user-Portfolio-L-a/04820583-2ba6-58bc-a9f1-66c0a2eca17b/images/"
specs = {
  "grandma": ("77.jpg", (0, 40, 512, 755), (60, 12, 390, 740)),   # crop box, grabcut rect inside crop
  "girl":    ("78.jpg", (100, 0, 660, 782), (60, 8, 480, 770)),
  "boy":     ("79.jpg", (130, 20, 650, 746), (50, 6, 440, 700)),
}
for name, (f, box, rect) in specs.items():
    im = cv2.imread(IM + f)
    x0, y0, x1, y1 = box
    c = im[y0:y1, x0:x1].copy()
    c = cv2.resize(c, (630, int(630 * c.shape[0] / c.shape[1])), interpolation=cv2.INTER_LANCZOS4)
    sx = 630 / (x1 - x0)
    rx0, ry0, rx1, ry1 = [int(v * sx) for v in rect]
    mask = np.zeros(c.shape[:2], np.uint8)
    bgd = np.zeros((1, 65), np.float64); fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(c, mask, (rx0, ry0, rx1 - rx0, ry1 - ry0), bgd, fgd, 8, cv2.GC_INIT_WITH_RECT)
    m = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
    cv2.imwrite(f"{name}_crop.png", c); cv2.imwrite(f"{name}_mask_raw.png", m)
    prev = c.copy(); prev[m == 0] = (prev[m == 0] * 0.25 + np.array([255, 0, 255]) * 0.75).astype(np.uint8)
    cv2.imwrite(f"{name}_prev.png", prev)
    print(name, c.shape, int(m.mean()/255*100), "% fg")
