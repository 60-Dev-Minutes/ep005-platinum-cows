"""v2 training data: every labelled second we hold, not one in fifteen.

People labelled the annotated day once a second, but drew boxes only every 15 s, and v1 learned from the boxed instants alone.
The frames 1, 2 and 4 s before each instant are already on disk (cowcam/burst.py). Each human box is carried back to them by finding
the cow's own coat pattern in the earlier frame, and takes that second's own human label. No detector or network is involved, so a
row carries information from its own segment only and any fold entitled to the segment may use it.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import pandas as pd
from .common import COWS, DATA
from .burst import LAGS, OUT

C = ["x1", "y1", "x2", "y2"]
FILE = DATA / "crops/seconds.parquet"
EDGE = 120          # extra seconds this close to either end of a segment are dropped: a neighbour segment may be somebody's test


def labels():
    """Human behaviour label of every cow at every second of the annotated day. Rows: unix second; columns: cow."""
    from .truth import BEHAV
    return pd.DataFrame({k: pd.read_csv(BEHAV / f"C{k:02d}_0725.csv").set_index("timestamp").behavior for k in COWS})


def _carry(a):
    """Follow each box backwards by matching its torso, half resolution. Returns (shift x, shift y, match quality) per earlier frame."""
    t, boxes, lags = a; cv2.setNumThreads(1); g = {}
    for l in lags:
        f = OUT / f"{t - l}.jpg"
        if f.exists(): g[l] = cv2.imread(str(f), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    R = np.full((len(boxes), len(lags) - 1, 3), np.nan, np.float32)
    if lags[0] not in g: return R
    H, W = g[lags[0]].shape
    for i, b in enumerate(boxes / 2):
        w, h = b[2] - b[0], b[3] - b[1]; tw, th = int(max(8, .6 * w)), int(max(8, .55 * h)); x, y = b[0] + .2 * w, b[1] + .05 * h; x0, y0 = x, y; prev = lags[0]
        def patch(im, x, y): x, y = int(np.clip(round(x), 0, W - tw)), int(np.clip(round(y), 0, H - th)); return im[y:y + th, x:x + tw], x, y
        T, x, y = patch(g[prev], x, y); x0, y0 = x, y
        for k, l in enumerate(lags[1:]):
            if l not in g: continue
            r = int(.7 * max(w, h) * (l - prev) + 4); X, Y = max(0, x - r), max(0, y - r); S = g[l][Y:min(H, y + th + r), X:min(W, x + tw + r)]; m = cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED)
            yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]; far = np.hypot(xx + X - x, yy + Y - y) / max(w, h); j = np.unravel_index(np.argmax(m - .12 * far), m.shape); q = float(m[j]); x, y = j[1] + X, j[0] + Y; prev = l
            R[i, k] = 2 * (x - x0), 2 * (y - y0), q
            if q > .6: T = patch(g[l], x, y)[0]
    return R


def carry(V, lags=LAGS, workers=9):
    B = V[C].to_numpy(float); G = V.groupby("t").indices; R = np.full((len(V), len(lags) - 1, 3), np.nan, np.float32)
    with ProcessPoolExecutor(workers) as ex:
        for ix, r in zip(G.values(), ex.map(_carry, [(t, B[ix], lags) for t, ix in G.items()], chunksize=8)): R[ix] = r
    return R


def build(log=print):
    """One row per (second, visible cow): the boxed instants as they are, plus the carried-back seconds."""
    if FILE.exists(): return pd.read_parquet(FILE)
    from .common import segment_ranges
    from .crops import label_boxes
    from .truth import grid
    V = label_boxes(grid(), "budget1080")[["t", "cow", "y", "group", "chunk", *C]]; Y = labels(); D = carry(V); R = segment_ranges(); size = np.sqrt((V.x2 - V.x1) * (V.y2 - V.y1)).to_numpy(); have = {int(p.stem) for p in OUT.glob("*.jpg")}; rows = []
    a = np.array([R[g, c][0] for g, c in zip(V.group, V.chunk)]); b = np.array([R[g, c][1] for g, c in zip(V.group, V.chunk)])
    for k, l in enumerate(LAGS):
        v = V.copy(); v["base"], v["lag"] = v.t, l
        if l:
            d = D[:, k - 1]; v[C] = v[C].to_numpy() + d[:, [0, 1, 0, 1]]; v["t"] = v.base - l; v["moved"] = np.hypot(d[:, 0], d[:, 1]) / size; v["match"] = d[:, 2]; v["y"] = Y.reindex(v.t).to_numpy()[np.arange(len(v)), v.cow - 1]
            v = v[np.isfinite(d).all(1) & (v.t - a >= EDGE) & (b - v.t > EDGE) & (v.moved < l) & v.y.notna()]
        else: v["moved"], v["match"] = 0.0, 1.0
        rows.append(v[v.t.isin(have)])
    S = pd.concat(rows, ignore_index=True); S = S[S.y > 0]; S["y"] = S.y.astype(int); S = S.sort_values(["t", "cow"], ignore_index=True); FILE.parent.mkdir(exist_ok=True); S.to_parquet(FILE)
    log(pd.crosstab(S.y, S.lag, margins=True).to_string()); return S


if __name__ == "__main__": build()
