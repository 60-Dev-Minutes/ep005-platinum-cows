"""Square context windows around cow boxes, cut from already-degraded frames."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from .common import DATA
from .degrade import frame_dir, PROFILES, placement

WIN, SIDE = 1.5, 256       # window side = WIN x longest box edge; stored at SIDE px
NATIVE_WH = (4480, 2800)


def label_boxes(G, profile="budget1080"):
    """Human boxes (normalised to the source frame) -> pixel boxes in the profile's canvas."""
    v = G[G.visible].copy()
    if profile == "native":
        w, h, ox, oy = *NATIVE_WH, 0, 0
    else:
        _, w, h, ox, oy = placement(NATIVE_WH, PROFILES[profile]["size"])
    v["x1"] = ox + (v.x - v.w / 2) * w; v["x2"] = ox + (v.x + v.w / 2) * w
    v["y1"] = oy + (v.y_ - v.h / 2) * h; v["y2"] = oy + (v.y_ + v.h / 2) * h
    return v.reset_index(drop=True)


def cut(img, box):
    x1, y1, x2, y2 = box; s = WIN * max(x2 - x1, y2 - y1, 8); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    k = SIDE / s; M = np.float32([[k, 0, SIDE / 2 - k * cx], [0, k, SIDE / 2 - k * cy]])
    if k < 0.6:            # anti-aliased downsample for large windows
        X1, Y1 = int(np.floor(cx - s / 2)), int(np.floor(cy - s / 2)); n = int(np.ceil(s))
        a, b = max(0, -X1), max(0, -Y1); H, W = img.shape[:2]
        p = np.zeros((n, n, 3), np.uint8); q = img[max(0, Y1):min(H, Y1 + n), max(0, X1):min(W, X1 + n)]
        p[b:b + q.shape[0], a:a + q.shape[1]] = q
        return cv2.resize(p, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    return cv2.warpAffine(img, M, (SIDE, SIDE), flags=cv2.INTER_LINEAR)


def _job(a):
    path, idx, boxes, out, n = a
    cv2.setNumThreads(1); im = cv2.imread(path)
    c = np.stack([cut(im, b) for b in boxes])
    if out is None:
        return idx, c
    np.lib.format.open_memmap(out, mode="r+")[idx] = c
    return idx, None


def _paths(d):
    return {int(p.name[:10]): str(p) for p in Path(d).glob("*.jpg")}


def store(G, profile="budget1080", workers=8):
    """Writes data/crops/<profile>.npy + .parquet for every visible human box (training only)."""
    d = DATA / "crops"; d.mkdir(exist_ok=True); f, q = d / f"{profile}.npy", d / f"{profile}.parquet"
    if q.exists():
        return f, q
    v = label_boxes(G, profile); P = _paths(frame_dir(profile))
    np.lib.format.open_memmap(f, mode="w+", dtype=np.uint8, shape=(len(v), SIDE, SIDE, 3)).flush()
    jobs = [(P[t], g.index.to_numpy(), g[["x1", "y1", "x2", "y2"]].to_numpy(), str(f), len(v)) for t, g in v.groupby("t")]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_job, jobs, chunksize=16))
    v.to_parquet(q)
    return f, q


def stream(det, frames, workers=4, batch=512):
    """Yield (row_index, uint8 crops) for detections; frames = {t: path}."""
    det = det.reset_index(drop=True)
    jobs = [(str(frames[t]), g.index.to_numpy(), g[["x1", "y1", "x2", "y2"]].to_numpy(), None, 0) for t, g in det.groupby("t")]
    I, C, n = [], [], 0
    with ProcessPoolExecutor(workers) as ex:
        for i, c in ex.map(_job, jobs, chunksize=8):
            I.append(i); C.append(c); n += len(i)
            if n >= batch:
                yield np.concatenate(I), np.concatenate(C); I, C, n = [], [], 0
    if n:
        yield np.concatenate(I), np.concatenate(C)
