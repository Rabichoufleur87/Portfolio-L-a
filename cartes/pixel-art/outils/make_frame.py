import sys, os
import numpy as np
from PIL import Image

OUT = sys.argv[1] if len(sys.argv) > 1 else "out/"
TW, TH, BL = 1260, 1760, 60
DARK, GOLD, GOLD2, LIGHT = (160, 120, 8), (255, 194, 14), (255, 210, 74), (255, 224, 130)


def make(cols, thick, seed):
    rows = round(TH / (TW / cols))
    rs = np.random.RandomState(seed)
    g = np.zeros((rows, cols, 4), np.uint8)
    # one random pattern per edge, mirrored so the frame is symmetric like the reference
    def pat(n): 
        h = rs.rand((n + 1) // 2)
        return np.concatenate([h, h[::-1]])[:n]
    def widen(a):
        b = a.copy(); b[1:] |= a[:-1]; return b
    top_gap = widen(pat(cols) < 0.20)    # notches in the dark outer ring (2 cells wide)
    side_gap = widen(pat(rows) < 0.20)
    top_nub = pat(cols) < 0.22          # dark nubs poking into the gold
    side_nub = pat(rows) < 0.22
    top_tile = pat(cols) < 0.38         # lighter tiles in the gold body
    side_tile = pat(rows) < 0.38
    for y in range(rows):
        for x in range(cols):
            d = min(x, y, cols - 1 - x, rows - 1 - y)
            if d >= thick:
                continue
            horiz = min(y, rows - 1 - y) < min(x, cols - 1 - x)
            gap = top_gap[x] if horiz else side_gap[y]
            tile = top_tile[x] if horiz else side_tile[y]
            nub = top_nub[x] if horiz else side_nub[y]
            if d == 0:
                col = None if gap and min(x, cols - 1 - x) > 2 and min(y, rows - 1 - y) > 2 else DARK
            elif d == thick - 1:
                col = LIGHT
            elif d == 1:
                col = DARK if nub and min(x, cols - 1 - x) > 3 and min(y, rows - 1 - y) > 3 else GOLD
            else:
                col = GOLD2 if tile else GOLD
            if col is not None:
                g[y, x] = (*col, 255)
    # ornate corners: 3x3 blocks
    for cy, sy in ((0, 1), (rows - 1, -1)):
        for cx, sx in ((0, 1), (cols - 1, -1)):
            for dy in range(3):
                for dx in range(3):
                    x, y = cx + sx * dx, cy + sy * dy
                    g[y, x] = (*DARK, 255) if (dx + dy) % 2 == 0 else (*GOLD, 255)
            g[cy + sy * 1, cx + sx * 1] = (*GOLD2, 255)
            g[cy + sy * 3, cx + sx * 1] = (*DARK, 255)
            g[cy + sy * 1, cx + sx * 3] = (*DARK, 255)
            g[cy + sy * 3, cx] = (0, 0, 0, 0)
            g[cy, cx + sx * 3] = (0, 0, 0, 0)
    # dark cells at the inner corners
    for (y, x) in ((thick - 1, thick - 1), (thick - 1, cols - thick), (rows - thick, thick - 1), (rows - thick, cols - thick)):
        g[y, x] = (*DARK, 255)
    return g, rows


os.makedirs(OUT, exist_ok=True)
for cols, thick in ((28, 4), (36, 5)):
    g, rows = make(cols, thick, 3)
    Image.fromarray(g, "RGBA").save(OUT + f"cadre-pixel-{cols}-sprite.png")
    trim = Image.fromarray(g, "RGBA").resize((TW, TH), Image.NEAREST)
    trim.save(OUT + f"cadre-pixel-{cols}.png")
    bleed = Image.new("RGBA", (TW + 2 * BL, TH + 2 * BL), (0, 0, 0, 0))
    bleed.alpha_composite(trim, (BL, BL))
    bleed.save(OUT + f"cadre-pixel-{cols}-fond-perdu.png")
    print("ok", cols, rows)
