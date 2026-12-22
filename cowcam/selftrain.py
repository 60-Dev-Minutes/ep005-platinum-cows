"""First step of a possible v2: could the camera model label other days for itself?

Nobody labelled the other 14 days, so training on them would rest on labels a fold's own network makes up. This measures how
often those would be right, on validation hours only. Pooling evidence along each box's track (cows stand or lie still for
minutes) was tried and did not help, so the plain single-frame label is the better source. No training has been run on them.
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from .associate import _soft_exclusive, iou

C = ["x1", "y1", "x2", "y2"]
RULE = dict(conf=.25, gap=90, iou=.6, rho=.3, keep=.9)


def tracks(det, gap, min_iou):
    """One id per run of boxes that stay in the same place from frame to frame, matched one to one."""
    from scipy.optimize import linear_sum_assignment
    A = det[C].to_numpy(float); at = det.groupby("t").indices; tr = np.full(len(det), -1); n = 0; prev = None
    for t in sorted(at):
        ix = at[t]
        if prev is not None and t - prev <= gap:
            q = at[prev]; M = iou(A[ix], A[q]); r, c = linear_sum_assignment(-M); ok = M[r, c] >= min_iou; tr[ix[r[ok]]] = tr[q[c[ok]]]
        new = ix[tr[ix] < 0]; tr[new] = np.arange(n, n + len(new)); n += len(new); prev = t
    return tr


def name(det, I, rule=RULE):
    """Cow and confidence for every box: evidence pooled along its track, each cow used once per frame. 0 = not usable."""
    ok = det.conf.to_numpy() >= rule["conf"]; d = det[ok].reset_index(drop=True); L = I[ok]; tr = tracks(d, rule["gap"], rule["iou"]); n = np.bincount(tr)
    pool = lambda Z: np.stack([np.bincount(tr, Z[:, k], len(n)) for k in range(16)], 1) / n[:, None]
    E = pool(L) * (n / (1 + rule["rho"] * (n - 1)))[:, None]; P = np.zeros_like(L, float)      # neighbouring frames are not independent evidence
    for ix in d.groupby("t").indices.values(): P[ix] = _soft_exclusive(E[tr[ix]], 12)
    Q = pool(P)[tr]; cow, conf = Q.argmax(1) + 1, Q.max(1); o = np.lexsort((-conf, d.t)); q = pd.DataFrame(dict(t=d.t.to_numpy()[o], cow=cow[o])); dup = q.duplicated().to_numpy(); cow[o[dup]] = 0
    out = np.zeros(len(det), int); s = np.zeros(len(det)); L_ = np.zeros(len(det), int); w = np.flatnonzero(ok); out[w], s[w], L_[w] = cow, conf, n[tr]; return out, s, L_


def trust(fold=1, every=4):
    """How often are these self-made labels right? Checked on the fold's validation hours, one frame a minute like the extra days."""
    from .crops import label_boxes
    from .stages import detect, infer_net, plan
    from .truth import dev
    _, tr, val, _ = plan(fold); det = detect("budget1080", tr, val); I, B, _ = infer_net("budget1080", tr, tr, val); ts = np.sort(det.t.unique())[::every]; m = det.t.isin(ts).to_numpy(); det, I, B = det[m].reset_index(drop=True), I[m], B[m]
    V = label_boxes(dev(fold, "val"), "budget1080"); V = V[V.t.isin(ts)].reset_index(drop=True); true = np.zeros(len(det), int); beh = np.zeros(len(det), int); g = V.groupby("t").indices
    for t, ix in det.groupby("t").indices.items():
        if t in g:
            M = iou(det[C].to_numpy(float)[ix], V[C].to_numpy(float)[g[t]]); k = M.argmax(1); h = M.max(1) > .5; true[ix[h]] = V.cow.to_numpy()[g[t][k[h]]]; beh[ix[h]] = V.y.to_numpy()[g[t][k[h]]]
    a, s, n = name(det, I); P = np.exp(I); one, c1 = P.argmax(1) + 1, P.max(1); c1 = np.where(det.conf >= RULE["conf"], c1, 0); N = (true > 0).sum(); print(f"fold {fold}: {len(ts)} frames, {N} labelled cows")
    for nm, w, q in (("one frame alone", one, c1), ("pooled along track", a, s)):
        print(f"  {nm:20s}", "  ".join(f">{z}: right {np.mean(w[q > z] == true[q > z]):.3f}, used {((q > z) & (true > 0)).sum() / N:.2f}" for z in (.5, .7, .8, .9, .95)))
    from .devcheck import _save
    f = lambda w, q, z: dict(right=float(np.mean(w[q > z] == true[q > z])), cows_covered=float(((q > z) & (true > 0)).sum() / N)); _save("self_labels", dict(fold=fold, confidence_over=.9, single_frame=f(one, c1, .9), pooled_along_track=f(a, s, .9)))
    new = (s > RULE["keep"]) & (one != a) & (a > 0); print(f"  boxes the single frame got wrong or differently: {new.sum()}, pooled label right on {np.mean(a[new] == true[new]):.3f}"); b = B.argmax(1) + 1; u = (s > RULE["keep"]) & (beh > 0); print(f"  behaviour label on kept boxes right {np.mean(b[u] == beh[u]):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "trust": trust(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
