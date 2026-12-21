"""Dense pilot (exploratory, after the verdict): does 1 s history from the same camera help at the same decision instants?

Only fold 4 can be used: the dense hour-block (12:00-15:00) overlaps segment 4 (fold 4 training) and segment 3
(fold 4 test). Both arms use the same frozen fold-4 vision outputs, rows, labels and learner; the dense arm adds
pixel-change features from the preceding 1-8 s of budget-degraded 1 Hz frames inside each detection box.
"""
from __future__ import annotations
import json
import cv2
import numpy as np
import pandas as pd
from .common import DATA, REPORTS, RUNS, folds
from . import behave, final, temporal

LAGS = (1, 2, 4, 8)
DENSE = DATA / "frames/pilot_budget1080"


def motion(det, ts):
    """Causal: frames t-8..t only. Mean absolute grey-level change inside each box, per lag."""
    P = {int(p.name[:10]): p for p in DENSE.glob("*.jpg")}; out = np.full((len(det), len(LAGS)), np.nan, np.float32); cache = {}
    g = lambda t: cache.setdefault(t, cv2.cvtColor(cv2.imread(str(P[t])), cv2.COLOR_BGR2GRAY).astype(np.float32) if t in P else None)
    for t, ix in det.groupby("t").indices.items():
        if t not in P: continue
        a = g(t)
        for j, L in enumerate(LAGS):
            b = g(t - L)
            if b is None: continue
            d = np.abs(a - b)
            for i in ix:
                x1, y1, x2, y2 = det.iloc[i][["x1", "y1", "x2", "y2"]].astype(int).clip(lower=0)
                out[i, j] = d[y1:y2, x1:x2].mean() if x2 > x1 and y2 > y1 else np.nan
        for k in [k for k in cache if k < t - 10]: cache.pop(k)
    return out


def arms(fold=4):
    from .truth import grid
    G = grid(); S = json.loads((RUNS / f"final/fold_{fold}/selection.json").read_text()); a = S["assoc"]; r = folds()[fold]
    o = final.outputs(fold); span = (1690304400 + 8, 1690315200)
    def tab(c, det, I, B):
        ts, seg = final.clock("budget1080", c); keep = [(t >= span[0]) and (t <= span[1]) for t in ts]
        k, X, cols = behave.table(det, I, B, ts, seg, (1920, 1080), a); A = associate_dense(det, k, X, cols); m = np.repeat(keep, 16); return k[m].reset_index(drop=True), X[m], A[m], cols
    tr = [c for c in r["train"] if c in (3, 4)]; te = r["test"][0]; assert tr == [4] and te == 3
    kt, Xt, Dt, cols = tab(4, *o[4][:3])
    z = np.load(RUNS / f"oof/budget1080/vision_{fold}.npz"); det = pd.read_parquet(RUNS / f"oof/budget1080/det_{fold}.parquet"); kv, Xv, Dv, _ = tab(3, det, z["I"], z["B"])
    lab = lambda k: k[["t", "cow"]].merge(G[["t", "cow", "y"]], on=["t", "cow"], how="left").y.fillna(0).astype(int).to_numpy(); yt, yv = lab(kt), lab(kv); res = {}
    for name, A, B_ in (("15 s inputs", Xt, Xv), ("plus 1 s history", np.hstack([Xt, Dt]), np.hstack([Xv, Dv]))):
        e = yt > 0; m = behave.Booster(power=.5, seeds=(0, 1, 2)).fit(A[e], yt[e], (kt.t.to_numpy()[e] // 1800), cols + [f"dense_{l}" for l in LAGS] * (A.shape[1] > Xt.shape[1]))
        p = behave.decide(kv, m.proba(B_), S["chosen"]["timeout"]).p.to_numpy(); f = yv > 0
        from .score import summarise
        s = summarise(yv[f], p[f]); res[name] = dict(macro_f1=s["macro_f1"], f1=s["f1"], support=s["support"])
    w = G[(G.chunk == 3) & (G.t.between(*span))].sort_values(["cow", "t"]); bouts = int(((w.y == 1) & (w.groupby("cow").y.shift() != 1)).sum())
    res["walking_bouts_in_test_window"] = bouts; res["rows"] = dict(train=int((yt > 0).sum()), test=int((yv > 0).sum())); res["note"] = "Exploratory. One fold, about 1.2 h of test footage; not eligible for any tier."
    (REPORTS / "pilot.json").write_text(json.dumps(res, indent=1)); return res


def associate_dense(det, k, X, cols):
    """Dense features for each cow-time, taken from the detection assigned to that cow (NaN when none)."""
    M = motion(det.reset_index(drop=True), None); d = k.det.to_numpy(); A = np.full((len(k), len(LAGS)), np.nan, np.float32); A[d >= 0] = M[d[d >= 0]]; return A


if __name__ == "__main__":
    print(json.dumps(arms(), indent=1))
