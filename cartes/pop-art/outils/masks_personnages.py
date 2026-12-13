import numpy as np, cv2
def poly(shape, pts):
    m = np.zeros(shape[:2], np.uint8); cv2.fillPoly(m, [np.array(pts, np.int32)], 255); return m
def smooth(m, k=9):
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.GaussianBlur(m, (0, 0), 2.5); return np.where(m > 127, 255, 0).astype(np.uint8)
def mask_mere(rgb):
    hair = poly(rgb.shape, [(130,95),(160,55),(215,28),(270,32),(320,70),(340,120),(332,190),(310,243),(275,252),(185,242),(150,222),(122,165),(115,120)])
    body = poly(rgb.shape, [(172,222),(125,248),(85,272),(66,305),(64,380),(78,470),(74,527),(68,627),(382,627),(380,590),(338,560),(345,530),(352,500),(335,480),(350,445),(372,420),(384,375),(376,320),(358,285),(322,258),(275,232)])
    return smooth(hair | body)
def mask_gp(rgb):
    h, w = rgb.shape[:2]
    c = np.array([130, 75, 28], np.float32); d = np.linalg.norm(rgb.astype(np.float32) - c, axis=2)
    gc = np.where(d > 75, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    gc[d < 35] = cv2.GC_BGD
    gc[:6] = cv2.GC_BGD; gc[:, :6] = cv2.GC_BGD; gc[:, -6:] = cv2.GC_BGD
    cv2.ellipse(gc, (330, 200), (80, 110), 0, 0, 360, cv2.GC_FGD, -1)        # face
    cv2.ellipse(gc, (320, 120), (95, 60), 0, 0, 360, cv2.GC_FGD, -1)         # hair
    gc[390:, 130:560] = cv2.GC_FGD                                              # suit
    bg = np.zeros((1, 65)); fg = np.zeros((1, 65))
    cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gc, None, bg, fg, 8, cv2.GC_INIT_WITH_MASK)
    m = np.where((gc == 1) | (gc == 3), 255, 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); m = np.where(lab == k, 255, 0).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); f = np.zeros_like(m); cv2.drawContours(f, cs, -1, 255, -1)
    return smooth(f, 15)
