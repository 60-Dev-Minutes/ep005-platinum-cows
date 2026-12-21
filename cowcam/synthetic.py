"""A drawn, licence-free pen with invented behaviours. Exercises the real pipeline; can never earn a score."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from .common import COWS, segment_ranges, local, STEP

W, H = 1120, 700
rng_col = np.random.default_rng(5)
HUES = [(int(180 * k / 16), 255 if k % 2 else 170, 235 if k % 3 else 170) for k in range(16)]
ZONE = {1: None, 2: None, 3: (150, 200), 4: (150, 200), 5: (1000, 600), 6: (1000, 160), 7: (560, 560)}


def blobs(frames):
    rows = []
    for p in frames:
        hsv = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2HSV); m = ((hsv[..., 1] > 90) & (hsv[..., 2] > 60)).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
        rows += [(int(Path(p).name[:10]), x, y, x + w, y + h, .9) for x, y, w, h, a in st[1:] if a > 1500]
    return pd.DataFrame(rows, columns=["t", "x1", "y1", "x2", "y2", "conf"]).astype(dict(x1=float, y1=float, x2=float, y2=float))


def draw(state, t):
    im = np.full((H, W, 3), 92, np.uint8); im[:110] = 70; cv2.rectangle(im, (0, 420), (W, 428), (120, 120, 120), -1)
    boxes = {}
    for c, (x, y, b) in state.items():
        w, h = (92, 40) if b == 7 else (74, 56); x, y = int(x), int(y)
        col = tuple(int(v) for v in cv2.cvtColor(np.uint8([[HUES[c - 1]]]), cv2.COLOR_HSV2BGR)[0, 0])
        cv2.ellipse(im, (x, y), (w // 2, h // 2), 0, 0, 360, col, -1)
        if b in (4, 6): cv2.circle(im, (x + w // 2 - 6, y + h // 2 - 8), 9, col, -1)
        elif b != 7: cv2.circle(im, (x + w // 2 - 6, y - h // 2 + 8), 9, col, -1)
        if b == 1: cv2.line(im, (x - 20, y + 20), (x - 34, y + 38), col, 7); cv2.line(im, (x + 20, y + 20), (x + 34, y + 38), col, 7)
        cv2.putText(im, str(c), (x - 11, y + 6), 0, .55, (250, 250, 250), 2)
        boxes[c] = (x - w // 2 - 2, y - h // 2 - 2, x + w // 2 + 6, y + h // 2 + (18 if b == 1 else 2))
    return im, boxes


def make(home, frames=36, seed=0):
    home = Path(home); r = np.random.default_rng(seed); raw = home / "data/raw"; (home).mkdir(parents=True, exist_ok=True); (home / "SYNTHETIC").write_text("synthetic\n")
    img, lab = raw / "visual_data/images/0725/cam_1", raw / "visual_data/labels/combined/0725/cam_1"
    beh = raw / "visual_data/behavior_labels/individual"; [d.mkdir(parents=True, exist_ok=True) for d in (img, lab, beh)]
    rows, sens = {c: [] for c in COWS}, {c: [] for c in COWS[:10]}
    slot = {c: np.array([120 + 118 * ((c - 1) % 8), 180 + 260 * ((c - 1) // 8)], float) for c in COWS}
    for (g, k), (a, b) in segment_ranges().items():
        pos = {c: slot[c] + r.normal(0, 8, 2) for c in COWS}; cur = {c: int(r.integers(1, 8)) for c in COWS}; t = a + (-(a - 1690271846)) % STEP
        for n in range(frames):
            st = {}
            for c in COWS:
                if r.random() < .22: cur[c] = int(r.choice([1, 2, 3, 4, 5, 6, 7], p=[.12, .2, .15, .15, .08, .08, .22]))
                pos[c] = slot[c] + (r.uniform([-26, -30], [26, 30]) if cur[c] == 1 else (pos[c] - slot[c]) * .98)
                hid = cur[c] == 7 and (n // 6 + c) % 4 == 0
                rows[c].append((t, "", cur[c]))
                if c <= 10: sens[c].append((t, *pos[c], 60 if cur[c] == 7 else 110, *(np.array([cur[c] * 20, cur[c] * 9, 0]) + r.normal(0, 14, 3))))
                if not hid: st[c] = (*pos[c], cur[c])
            im, bx = draw(st, t); f = f"{t}_{local(t).replace(':', '-')}"
            cv2.imwrite(str(img / (f + ".jpg")), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (lab / (f + ".txt")).write_text("".join(f"{c} {(x1+x2)/2/W} {(y1+y2)/2/H} {(x2-x1)/W} {(y2-y1)/H}\n" for c, (x1, y1, x2, y2) in bx.items())); t += STEP
    for c in COWS: pd.DataFrame(rows[c], columns=["timestamp", "datetime", "behavior"]).to_csv(beh / f"C{c:02d}_0725.csv", index=False)
    for c, v in sens.items():
        d = pd.DataFrame(v, columns=["timestamp", "coord_x_cm", "coord_y_cm", "coord_z_cm", "roll", "pitch", "yaw"])
        for sub, cols in (("main_data/uwb", ["coord_x_cm", "coord_y_cm", "coord_z_cm"]), ("sub_data/head_direction", ["roll", "pitch", "yaw"])):
            q = raw / f"sensor_data/{sub}/T{c:02d}"; q.mkdir(parents=True, exist_ok=True); d[["timestamp", *cols]].to_csv(q / f"T{c:02d}_0725.csv", index=False)
    return home
