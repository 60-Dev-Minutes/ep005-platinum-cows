"""Post-verdict, off the medal board: where do errors come from? Oracle inputs on test segments, so never a result.

  known boxes + known IDs  -> behaviour head only
  detector boxes, IDs copied from the matching human box -> adds detection
  full pipeline, single frame (no temporal model) -> adds identity
Hidden cows count as no answer in all three, so the gap to the headline shows what time-based inference adds.
"""
from __future__ import annotations
import json, sys
import numpy as np
import pandas as pd
from .common import REPORTS, RUNS, folds
from .stages import tag


def run():
    from . import cropnet as N
    from .crops import label_boxes
    from .associate import iou
    from .truth import grid
    from .score import summarise
    from .final import clock
    from .degrade import frame_dir
    G = grid(); P = {int(p.name[:10]): p for p in frame_dir("budget1080").glob("*.jpg")}; rows = []
    for f, r in folds().items():
        c = r["test"][0]; T = G[(G.chunk == c) & (G.y > 0)].copy(); V = label_boxes(T[T.visible], "budget1080").reset_index(drop=True); w = RUNS / f"net/{tag(r['train'])}/model.pt"
        fr = {t: P[t] for t in V.t.unique()}; V["conf"] = 1.0; _, Bk, _ = N.predict(w, V, fr); V["p_known"] = Bk.argmax(1) + 1
        det = pd.read_parquet(RUNS / f"oof/budget1080/det_{f}.parquet"); z = np.load(RUNS / f"oof/budget1080/vision_{f}.npz"); det["p"] = z["B"].argmax(1) + 1; det["idp"] = z["I"].argmax(1) + 1; det = det[det.conf >= .25]
        mt, ft = [], []
        for t, g in V.groupby("t"):
            d = det[det.t == t]
            if not len(d): continue
            M = iou(g[["x1", "y1", "x2", "y2"]].to_numpy(), d[["x1", "y1", "x2", "y2"]].to_numpy()); j = M.argmax(1); ok = M.max(1) > .5
            mt += [(t, cw, p) for cw, p, o in zip(g.cow, d.p.to_numpy()[j], ok) if o]
        fr_ = d0 = det.sort_values("conf", ascending=False).drop_duplicates(["t", "idp"])
        T["fold"] = f; T = T.merge(V[["t", "cow", "p_known"]], on=["t", "cow"], how="left").merge(pd.DataFrame(mt, columns=["t", "cow", "p_matched"]), on=["t", "cow"], how="left")
        T = T.merge(d0[["t", "idp", "p"]].rename(columns={"idp": "cow", "p": "p_frame"}), on=["t", "cow"], how="left"); rows.append(T)
    T = pd.concat(rows).fillna({"p_known": 0, "p_matched": 0, "p_frame": 0}); out = {}
    for n in ("p_known", "p_matched", "p_frame"):
        out[n] = float(np.mean([summarise(g.y, g[n].astype(int))["macro_f1"] for _, g in T.groupby("fold")]))
    out["note"] = "oracle diagnostics on test segments after the verdict; hidden cows count as no answer; not eligible for any tier"
    (REPORTS / "diagnostics.json").write_text(json.dumps(out, indent=1)); print(out)


if __name__ == "__main__":
    run()
