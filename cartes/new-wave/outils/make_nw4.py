import sys, os, math, importlib.util
import cv2
import numpy as np

D = "/tmp/claude-0/s/317799179840/scratchpad/nw/"
OUT = sys.argv[1] if len(sys.argv) > 1 else D + "out4/"
_argv = sys.argv; sys.argv = ["x"]
_sp = importlib.util.spec_from_file_location("n3", D + "make_nw3.py")
n3 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(n3)
sys.argv = _argv
ell = n3.ell

# per-person settings: size of the stain, how high it goes, size of the openings
P = {
    "mere":       dict(rough=1.0, edges=(330, 1085), wsc=0.88, top=0.74, eye=(0.255, 0.115), nose=(0.125, 0.165), mouth=(0.27, 0.115)),
    "pere":       dict(rough=0.8, edges=(345, 1065), wsc=0.95, top=0.80, eye=(0.235, 0.105), nose=(0.115, 0.16), mouth=(0.27, 0.11)),
    "grand-mere": dict(rough=0.62, edges=(480, 1030), wsc=1.00, top=0.84, eye=(0.235, 0.105), nose=(0.115, 0.15), mouth=(0.26, 0.11)),
}


def stain_mask(shape, lm, seed, name=None):
    p = P[name]
    h, w = shape
    rs = np.random.RandomState(seed)
    eL, eR = lm["eyeL"], lm["eyeR"]
    d = math.hypot(eR[0] - eL[0], eR[1] - eL[1])
    ey = (eL[1] + eR[1]) / 2
    left, right = p["edges"]
    W = right - left
    cx = (left + right) / 2
    cx_up = 0.5 * cx + 0.5 * lm["nose"][0]                  # follow a slightly turned head
    top = ey - p["top"] * d
    bot = lm["chin"][1] + 0.05 * d
    my = lm["mouth"][1]
    body = np.zeros((h, w), np.uint8)
    ell(body, (cx_up, (top + my) / 2 + 0.02 * d), W / 2 * p["wsc"] * 1.06, (my - top) / 2 + 0.10 * d, 255)
    ell(body, (lm["chin"][0], (my + bot) / 2 - 0.10 * d), W / 2 * p["wsc"] * 0.82, (bot - my) / 2 + 0.20 * d, 255)
    f = cv2.GaussianBlur(body.astype(np.float32) / 255.0, (0, 0), d * 0.05)

    def noise(sig):
        n = cv2.GaussianBlur(rs.rand(h, w).astype(np.float32), (0, 0), sig)
        return (n - n.mean()) / (n.std() + 1e-6)
    near = np.clip(cv2.GaussianBlur(body.astype(np.float32) / 255.0, (0, 0), d * 0.30) * 3.2, 0, 1)
    r_ = p["rough"]
    f2 = f + near * r_ * (noise(d * 0.16) * 0.20 + noise(d * 0.055) * 0.24 + noise(d * 0.020) * 0.17 + noise(d * 0.008) * 0.07)
    mk = cv2.GaussianBlur((f2 > 0.5).astype(np.float32), (0, 0), max(1.0, d * 0.008)) > 0.5
    fine = noise(d * 0.016)
    mk |= (f > 0.16) & (f < 0.46) & (fine > 1.9) & (near > 0.6)
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8))
    big_ = 1 + np.argmax(st_[1:, cv2.CC_STAT_AREA])
    for k_ in range(1, n_):
        if k_ != big_ and st_[k_, cv2.CC_STAT_AREA] > d * d * 0.012:
            mk[lab_ == k_] = False                              # no medium fragments, only fine splashes
    # clean openings, carved AFTER the stain, with only a light rough edge
    ang = math.degrees(math.atan2(eR[1] - eL[1], eR[0] - eL[0]))
    holes = np.zeros((h, w), np.uint8)
    for e in (eL, eR):
        ell(holes, e, p["eye"][0] * d, p["eye"][1] * d, 255, ang)
    nz = lm["nose"]
    ell(holes, (nz[0], nz[1] - 0.04 * d), p["nose"][0] * d, p["nose"][1] * d, 255)
    ell(holes, lm["mouth"], p["mouth"][0] * d, p["mouth"][1] * d, 255)
    hf = cv2.GaussianBlur(holes.astype(np.float32) / 255.0, (0, 0), d * 0.025) + noise(d * 0.03) * 0.07
    mk &= ~(hf > 0.5)
    return (mk * 255).astype(np.uint8)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    n3.LM["mere"]["edges"] = P["mere"]["edges"]
    for i, (name, spec) in enumerate(n3.nw.PEOPLE.items()):
        if name not in P:
            continue
        n3.stain_mask = (lambda nm: (lambda shape, lm, seed: stain_mask(shape, lm, seed, nm)))(name)
        c = n3.build(name, spec, 11 + i)
        c.save(OUT + f"{name}-newwave-vintage-v2-fond-perdu.png")
        c.crop((n3.BL, n3.BL, n3.BL + n3.TW, n3.BL + n3.TH)).save(OUT + f"{name}-newwave-vintage-v2.png")
        print("ok", name)
