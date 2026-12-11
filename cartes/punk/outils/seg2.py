import cv2, numpy as np
D = "/tmp/claude-0/s/317799179840/scratchpad/punk/"
# definite foreground ellipses (cx, cy, ax, ay) and probable-fg boxes, in the 630px-wide crops
hints = {
  "grandma": dict(fg=[(300,250,55,75),(300,560,110,170)], pfg=[(170,20,470,200)], bg=[(0,600,68,879),(520,600,630,879),(455,160,630,430)]),
  "girl":    dict(fg=[(270,300,50,70),(300,640,110,150)], pfg=[(140,40,470,300)], bg=[(0,0,90,330),(560,0,630,330)]),
  "boy":     dict(fg=[(400,200,35,55),(430,105,35,25),(505,140,30,22),(260,520,120,170),(165,150,35,60),(395,720,40,120)], pfg=[(340,30,585,260),(80,50,340,220)], bg=[(0,230,55,879),(525,300,630,879),(0,0,60,60),(100,0,330,60)]),
}
for name, h in hints.items():
    c = cv2.imread(D + f"{name}_crop.png"); raw = cv2.imread(D + f"{name}_mask_raw.png", 0)
    m = np.where(raw > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    for (x0,y0,x1,y1) in h["pfg"]: m[y0:y1, x0:x1] = np.where(m[y0:y1, x0:x1] == cv2.GC_PR_BGD, cv2.GC_PR_FGD, m[y0:y1, x0:x1])
    for (cx,cy,ax,ay) in h["fg"]: cv2.ellipse(m, (cx,cy), (ax,ay), 0, 0, 360, cv2.GC_FGD, -1)
    for (x0,y0,x1,y1) in h["bg"]: m[y0:y1, x0:x1] = cv2.GC_BGD
    bgd = np.zeros((1,65)); fgd = np.zeros((1,65))
    cv2.grabCut(c, m, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
    out = np.where((m == 1) | (m == 3), 255, 0).astype(np.uint8)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((9,9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out)
    if n > 1:
        k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]); out = np.where(lab == k, 255, 0).astype(np.uint8)
    out = cv2.GaussianBlur(out, (0,0), 2.2); out = np.where(out > 127, 255, 0).astype(np.uint8)
    cv2.imwrite(D + f"{name}_mask.png", out)
    prev = c.copy(); prev[out == 0] = (prev[out == 0] * 0.2 + np.array([255,0,255]) * 0.8).astype(np.uint8)
    cv2.imwrite(D + f"{name}_prev2.png", prev)
ims = [cv2.imread(D + f"{n}_prev2.png") for n in ("grandma","girl","boy")]
cv2.imwrite(D + "prev_all2.png", np.hstack(ims))
