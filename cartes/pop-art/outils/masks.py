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

def chaikin(pts, it=4):
    p = np.array(pts, np.float32)
    for _ in range(it):
        q = np.roll(p, -1, 0); p = np.empty((len(q) * 2, 2), np.float32)
        p[0::2] = 0.75 * np.roll(q, 1, 0) + 0.25 * q if False else 0
        break
    p = np.array(pts, np.float32)
    for _ in range(it):
        n = np.roll(p, -1, 0); new = np.empty((len(p) * 2, 2), np.float32)
        new[0::2] = 0.75 * p + 0.25 * n; new[1::2] = 0.25 * p + 0.75 * n; p = new
    return p

HAIR = [(130,95),(160,55),(215,28),(270,32),(320,70),(340,120),(332,190),(310,243),(275,252),(185,242),(150,222),(122,165),(115,120)]

def mask_mere2(rgb):
    s = 3
    big = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    hp = chaikin(HAIR, 4) * s
    hair = np.zeros(big.shape[:2], np.uint8); cv2.fillPoly(hair, [hp.astype(np.int32)], 255)
    gc = np.full(big.shape[:2], cv2.GC_BGD, np.uint8)
    band = cv2.dilate(hair, np.ones((2 * 14 * s // 3 * 2 + 1,) * 2, np.uint8)) > 0
    core = cv2.erode(hair, np.ones((2 * 10 * s // 3 * 2 + 1,) * 2, np.uint8)) > 0
    gc[band] = cv2.GC_PR_BGD; gc[(hair > 0)] = cv2.GC_PR_FGD; gc[core] = cv2.GC_FGD
    # keep below-chin region out of the hair problem (body handled separately)
    gc[int(236 * s):] = cv2.GC_BGD
    bg = np.zeros((1, 65)); fg = np.zeros((1, 65))
    cv2.grabCut(cv2.cvtColor(big, cv2.COLOR_RGB2BGR), gc, None, bg, fg, 6, cv2.GC_INIT_WITH_MASK)
    gm = np.where((gc == 1) | (gc == 3), 255, 0).astype(np.uint8)
    gm = cv2.morphologyEx(gm, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); gm = cv2.GaussianBlur(gm, (0, 0), 3); gm = np.where(gm > 127, 255, 0).astype(np.uint8)
    # blend: never exceed the smooth polygon band, and always keep the core
    h2 = np.where((gm > 0) & band, 255, 0).astype(np.uint8) | (core.astype(np.uint8) * 255)
    h2 = cv2.resize(h2, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA); h2 = np.where(h2 > 127, 255, 0).astype(np.uint8)
    body = poly(rgb.shape, [(172,222),(125,248),(85,272),(66,305),(64,380),(78,470),(74,527),(68,627),(382,627),(380,590),(338,560),(345,530),(352,500),(335,480),(350,445),(372,420),(384,375),(376,320),(358,285),(322,258),(275,232)])
    global LAST
    LAST = (h2 > 0, body > 0)
    m = smooth(h2 | body, 7)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    return np.where(lab == k, 255, 0).astype(np.uint8)

def mask_gm2(rgb):
    global LAST
    HP = [(128,48),(160,26),(205,16),(250,24),(285,48),(305,90),(318,140),(328,190),(336,235),(322,258),(290,262),(250,258),(228,268),(205,270),(170,268),(140,270),(112,266),(92,250),(70,215),(64,180),(70,140),(88,100),(108,68)]
    BODY = [(0,300),(45,284),(105,276),(150,284),(235,276),(300,262),(345,250),(387,250),(387,516),(0,516)]
    s = 3
    big = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    hp = chaikin(HP, 4) * s
    hair = np.zeros(big.shape[:2], np.uint8); cv2.fillPoly(hair, [hp.astype(np.int32)], 255)
    band = cv2.dilate(hair, np.ones((29, 29), np.uint8)) > 0; core = cv2.erode(hair, np.ones((21, 21), np.uint8)) > 0
    gc = np.full(big.shape[:2], cv2.GC_BGD, np.uint8)
    gc[band] = cv2.GC_PR_BGD; gc[hair > 0] = cv2.GC_PR_FGD; gc[core] = cv2.GC_FGD
    bg = np.zeros((1, 65)); fg = np.zeros((1, 65))
    cv2.grabCut(cv2.cvtColor(big, cv2.COLOR_RGB2BGR), gc, None, bg, fg, 6, cv2.GC_INIT_WITH_MASK)
    gm = np.where((gc == 1) | (gc == 3), 255, 0).astype(np.uint8)
    gm = cv2.morphologyEx(gm, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); gm = cv2.GaussianBlur(gm, (0, 0), 3); gm = np.where(gm > 127, 255, 0).astype(np.uint8)
    h2 = np.where((gm > 0) & band, 255, 0).astype(np.uint8) | (core.astype(np.uint8) * 255)
    h2 = cv2.resize(h2, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA); h2 = np.where(h2 > 127, 255, 0).astype(np.uint8)
    body = poly(rgb.shape, BODY)
    LAST = (h2 > 0, body > 0)
    extra = poly(rgb.shape, [(112,215),(125,245),(150,270),(180,284),(215,284),(240,268),(255,240),(235,270),(232,276),(148,278)]) | poly(rgb.shape, [(148,270),(236,266),(226,312),(205,352),(185,388),(165,352),(150,312)])
    m = smooth(h2 | body | extra, 7)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    return np.where(lab == k, 255, 0).astype(np.uint8)
