"""Human labels. Only `train` (train/val segments) and `evaluate` may import this module."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .common import RAW, DATA, CAM, COWS, segment_of, folds

LABELS = RAW / "visual_data/labels/combined/0725"
BEHAV = RAW / "visual_data/behavior_labels/individual"


def build_index():
    """data/truth_grid.parquet: one row per annotated frame x cow, label 0 = unknown/out of pen."""
    ts = sorted(int(p.name[:10]) for p in (LABELS / f"cam_{CAM}").glob("*.txt"))
    g, c = segment_of(ts)
    lab = {k: pd.read_csv(BEHAV / f"C{k:02d}_0725.csv").set_index("timestamp").behavior for k in COWS}
    rows = [pd.DataFrame(dict(t=ts, group=g, chunk=c, cow=k, y=lab[k].reindex(ts).to_numpy())) for k in COWS]
    G = pd.concat(rows, ignore_index=True)
    if G.y.isna().any():
        raise ValueError("frame time without a one-second label")
    G["y"] = G.y.astype(int)
    boxes = []
    for p in sorted((LABELS / f"cam_{CAM}").glob("*.txt")):
        for l in p.read_text().splitlines():
            v = l.split()
            if v:
                boxes.append((int(p.name[:10]), int(float(v[0])), *map(float, v[1:5])))
    B = pd.DataFrame(boxes, columns=["t", "cow", "x", "y_", "w", "h"])
    G = G.merge(B, on=["t", "cow"], how="left").sort_values(["t", "cow"], ignore_index=True)
    G["visible"] = G.x.notna()
    G.to_parquet(DATA / "truth_grid.parquet")
    return G


def grid():
    p = DATA / "truth_grid.parquet"
    return pd.read_parquet(p) if p.exists() else build_index()


def chunks(ids):
    """Rows for the given segment ids. Callers must name the segments they are entitled to."""
    G = grid(); return G[G.chunk.isin(list(ids))].reset_index(drop=True)


def dev(fold, role):
    if role not in ("train", "val"):
        raise PermissionError("training code may only read train/val labels")
    return chunks(folds()[fold][role])
