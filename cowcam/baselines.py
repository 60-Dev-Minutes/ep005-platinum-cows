"""Reference points for the headline score: how far do trivial answers and single frames get on the same roster?

Written after the verdict for context. Nothing is selected from these numbers and no GPU is needed.

  always lying   the commonest behaviour for every cow at every time
  place only     the likeliest behaviour for where the *predicted* cow stands (training segments only); lying when unseen
  single frame   the crop network's answer for the current frame, no history; lying while a cow is not identified
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .common import CLASSES, REPORTS, RUNS, folds
from .score import summarise

GRID = (24, 14)


def _cell(X, cols):
    cx, by = X[:, cols.index("cx")], X[:, cols.index("by")]; ok = ~np.isnan(cx)
    gx = np.clip((np.nan_to_num(cx) * GRID[0]).astype(int), 0, GRID[0] - 1); gy = np.clip((np.nan_to_num(by) * GRID[1]).astype(int), 0, GRID[1] - 1)
    return gx, gy, ok


def place_table(X, cols, y, smooth=1.0, k=1.0):
    """log-free table [7, gy, gx] of P(behaviour | place) from training rows only."""
    from scipy.ndimage import gaussian_filter
    gx, gy, ok = _cell(X, cols); m = ok & (y > 0); H = np.zeros((7, GRID[1], GRID[0])); np.add.at(H, (y[m] - 1, gy[m], gx[m]), 1)
    prior = H.sum((1, 2)) / H.sum(); H = np.stack([gaussian_filter(h, smooth) for h in H]); return H + k * prior[:, None, None]


def run(log=print):
    from . import behave, final
    from .truth import dev, grid
    import joblib
    G = grid(); res = {n: {} for n in ("always_lying", "place_only", "single_frame")}
    for f, r in folds().items():
        M = joblib.load(RUNS / f"final/fold_{f}/model.joblib"); S = json.loads((RUNS / f"final/fold_{f}/selection.json").read_text()); prof = M["profile"]
        o = final.outputs(f); kt, Xt, cols = final.build(o, prof, r["train"], M["assoc"], {c: None for c in r["train"]}); yt, use = final.rows_for_training(kt, dev(f, "train")); H = place_table(Xt[use], cols, yt[use])
        z = np.load(RUNS / f"oof/budget1080/vision_{f}.npz"); det = pd.read_parquet(RUNS / f"oof/budget1080/det_{f}.parquet"); ts, seg = final.clock(prof, r["test"][0])
        k, X, _ = behave.table(det, z["I"], z["B"], ts, seg, final.WH[prof], M["assoc"]); T = G[(G.chunk == r["test"][0]) & (G.y > 0)]
        gx, gy, ok = _cell(X, cols); place = np.where(ok, H[:, gy, gx].argmax(0) + 1, 7)
        P = X[:, [cols.index("p_" + n) for n in final.temporal.BEH]]; fo = max((q for q in S["ranking"] if q["model"] == "frame_only"), key=lambda q: q["macro_f1"])
        one = behave.decide(k, np.where(np.isnan(P), np.eye(7)[6], P), fo["timeout"]).p.to_numpy()
        for n, p in (("always_lying", np.full(len(k), 7)), ("place_only", place), ("single_frame", one)):
            j = T[["t", "cow", "y"]].merge(k[["t", "cow"]].assign(p=p), on=["t", "cow"], how="left"); res[n][f] = summarise(j.y, j.p.fillna(0).astype(int))
    out = {n: dict(macro_f1=float(np.mean([v["macro_f1"] for v in q.values()])), class_f1={c: float(np.mean([v["f1"][c] for v in q.values()])) for c in CLASSES}, folds={k: v["macro_f1"] for k, v in q.items()}) for n, q in res.items()}
    out["note"] = "all 16 cows, test segments, computed after the verdict for context; not used for any choice"
    (REPORTS / "baselines.json").write_text(json.dumps(out, indent=1)); log({n: round(v["macro_f1"], 4) for n, v in out.items() if n != "note"}); return out


def calibration(bins=10):
    """How honest is the confidence shown in the replay? Expected calibration error on observed and inferred answers."""
    T = pd.read_parquet(RUNS / "oof/roster.parquet"); out = {}
    for s in ("observed", "inferred"):
        g = T[T.source == s]; b = np.clip((g.conf * bins).astype(int), 0, bins - 1); hit = (g.cam == g.y)
        t = pd.DataFrame(dict(b=b, c=g.conf, h=hit)).groupby("b").agg(conf=("c", "mean"), accuracy=("h", "mean"), n=("h", "size"))
        out[s] = dict(ece=float((t.n / t.n.sum() * (t.conf - t.accuracy).abs()).sum()), mean_confidence=float(g.conf.mean()), accuracy=float(hit.mean()), bins=t.reset_index(drop=True).round(4).to_dict("records"))
    (REPORTS / "calibration.json").write_text(json.dumps(out, indent=1)); return out


if __name__ == "__main__":
    run(); c = calibration(); print({k: {a: round(v[a], 4) for a in ("ece", "mean_confidence", "accuracy")} for k, v in c.items()})
