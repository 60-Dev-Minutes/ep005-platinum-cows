"""v2 development: train a variant for one fold and look at it on that fold's validation hours. No test segment is ever read here.

    python -m cowcam.v2dev train <variant> <fold> ...    PyTorch process, takes the GPU lock
    python -m cowcam.v2dev score                         box by box; numpy only
    python -m cowcam.v2dev end                           end to end; LightGBM process
"""
from __future__ import annotations
import json, sys
import numpy as np
import pandas as pd
from .common import REPORTS, RUNS
from .stages import detect, plan, tag

C = ["x1", "y1", "x2", "y2"]; HOME = RUNS / "v2dev"
VARIANTS = {
    "every_second": dict(cfg={}, init=False, why="all labelled seconds and the motion channels, from general pretrained weights"),
    "every_second_v1": dict(cfg={}, init=True, why="the same, continuing from the fold's own v1 network"),
    "transformer": dict(cfg=dict(backbone="vit_small_patch14_reg4_dinov2.lvd142m", lr=1e-4, layer_decay=.8), init=False, why="a different kind of network (a small vision transformer pretrained without labels) on every labelled second, to average with the others"),
    "with_days": dict(cfg=dict(pseudo=0.5), init=False, days=True, why="every labelled second, and half of all pictures from three unlabelled days labelled by the average of the v1 networks trained on the same segments"),
    "with_days_v1": dict(cfg=dict(pseudo=0.4), init=True, days=True, why="the same, and four in ten pictures from three unlabelled days, labelled by the fold's own v1 network"),
}


def paths(name, chunks): return HOME / name / tag(chunks)


def train(name, fold, log=print):
    from . import seconds, v2net
    from .selftrain import teach
    v = VARIANTS[name]; _, tr, val, _ = plan(fold); d = paths(name, tr); S = v2net.usable(seconds.build(log=lambda *_: None), tr); log(f"[{name}] fold {fold}: {len(S)} labelled rows", flush=True)
    f = v2net.train(S, d, v["cfg"], pseudo=teach(tr) if v.get("days") else None, init=RUNS / f"net/{tag(tr)}/model.pt" if v["init"] else None, log=log); det = detect("budget1080", tr, val)
    for n, m in (("motion", True), ("still", False)):
        if not (d / f"pred_{val}_{n}.npz").exists(): I, B = v2net.predict(f, det, motion=m); np.savez(d / f"pred_{val}_{n}.npz", I=I, B=B)


def looks(name, fold):
    """Does looking again 1, 2 and 4 s earlier help? The same boxes, carried back by coat pattern, read by the same network."""
    from . import v2net
    from .seconds import carry
    _, tr, val, _ = plan(fold); d = paths(name, tr); det = detect("budget1080", tr, val); D = carry(det)
    for k, l in enumerate((1, 2, 4)):
        f = d / f"pred_{val}_back{l}.npz"
        if f.exists(): continue
        ok = np.isfinite(D[:, k]).all(1); q = det.copy(); q[C] = q[C].to_numpy() + np.nan_to_num(D[:, k][:, [0, 1, 0, 1]]); q["t"] -= l; q = q[ok]; I, B = v2net.predict(d / "model.pt", q); A, Z = np.full((len(det), 16), np.nan, np.float32), np.full((len(det), 7), np.nan, np.float32); A[ok], Z[ok] = I, B; np.savez(f, I=A, B=Z, match=D[:, k, 2])


def matched(fold):
    """Validation boxes that sit on a labelled cow: (row in the detector's table, true cow, true behaviour)."""
    from .associate import iou
    from .crops import label_boxes
    from .truth import dev
    _, tr, val, _ = plan(fold); V = label_boxes(dev(fold, "val").query("y>0"), "budget1080"); det = detect("budget1080", tr, val); at = det.groupby("t").indices; J, K = [], []
    for t, ix in V.groupby("t").indices.items():
        if t in at: M = iou(V[C].to_numpy()[ix], det[C].to_numpy()[at[t]]); ok = M.max(1) > .5; K += ix[ok].tolist(); J += at[t][M.argmax(1)[ok]].tolist()
    return np.array(J), V.cow.to_numpy()[K], V.y.to_numpy()[K]


def auc(p, pos):
    r = pd.Series(p).rank().to_numpy(); n = pos.sum(); return float((r[pos].sum() - n * (n + 1) / 2) / (n * (len(p) - n)))


def measure(I, B, cow, y):
    """Box-level. The three AUCs are the confusions that cost v1 most, and move less by chance than F1 on rare classes."""
    from .score import confusion, f1_from_confusion
    P = np.exp(B - B.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); f = f1_from_confusion(confusion(y, B.argmax(1) + 1)); pair = lambda a, b: auc((B[:, a - 1] - B[:, b - 1])[np.isin(y, (a, b))], y[np.isin(y, (a, b))] == a)
    w = np.bincount(y, minlength=8)[y]; nll = float((-np.log(P[np.arange(len(y)), y - 1] + 1e-9) / w).sum() / len(np.unique(y)))
    return dict(cow=float((I.argmax(1) + 1 == cow).mean()), f1=float(f.mean()), balanced_loss=nll, head_up_down=pair(3, 4), walk_stand=pair(1, 2), drink_stand=pair(6, 2), **{c: float(v) for c, v in zip(["walk", "stand", "fup", "fdn", "lick", "drink", "lie"], f)})


def score(folds=range(1, 6)):
    from .stages import infer_net
    R = []
    for f in folds:
        cross, tr, val, _ = plan(f); have = [n for n in VARIANTS if (paths(n, tr) / f"pred_{val}_motion.npz").exists()]
        if not have: continue
        J, cow, y = matched(f); I1, B1, _ = infer_net("budget1080", tr, tr, val); four = [infer_net("budget1080", w, tr, val)[:2] for w in (tr, *cross.values())]; I4, B4 = (np.mean([z[k] for z in four], 0) for k in (0, 1)); add = lambda n, I, B: R.append(dict(fold=f, net=n, **measure(I[J], B[J], cow, y))); add("v1", I1, B1); add("v1 x4", I4, B4)
        for n in have:
            for m in ("motion", "still"): z = np.load(paths(n, tr) / f"pred_{val}_{m}.npz"); add(n if m == "motion" else n + ", motion hidden", z["I"], z["B"])
            z = np.load(paths(n, tr) / f"pred_{val}_motion.npz"); add(n + " + v1 x4", (z["I"] + I4) / 2, (z["B"] + B4) / 2)
    R = pd.DataFrame(R); print(R.round(3).to_string(index=False)); print("\nmean over folds"); print(R.drop(columns="fold").groupby("net", sort=False).mean().round(3).to_string()); (REPORTS / "v2_networks.json").write_text(json.dumps(dict(note="validation hours, boxes on labelled cows, single pictures; decides what to train, never a result", rows=R.to_dict("records")), indent=1)); return R


def end_to_end(folds=range(1, 6)):
    """The measure that counts: all 16 cows, hidden ones included, fixed settings, the same behaviour models for every row. LightGBM process."""
    from . import v2time
    from .stages import infer_net
    R = []
    for f in folds:
        if not (HOME / f"time_{f}.joblib").exists(): continue
        cross, tr, val, _ = plan(f); m = v2time.dev_model(f); four = [infer_net("budget1080", w, tr, val)[:2] for w in (tr, *cross.values())]; mean = lambda Z: tuple(np.mean([z[k] for z in Z], 0) for k in (0, 1)); v4 = mean(four); O = {"v1": four[0], "v1 x4": v4}
        for n in VARIANTS:
            p = paths(n, tr) / f"pred_{val}_motion.npz"
            if p.exists(): z = np.load(p); z = (z["I"], z["B"]); O[n] = z; O[n + " + v1 x4"] = mean([z, v4])
        have = [n for n in VARIANTS if n in O]
        if len(have) > 1: O["all new"] = mean([O[n] for n in have]); O["all new + v1 x4"] = mean([O["all new"], v4])
        for n, (I, B) in O.items(): z = v2time.dev_score(f, I, B, m=m); R.append(dict(fold=f, net=n, f1=float(z.mean()), **{c: float(v) for c, v in zip(["walk", "stand", "fup", "fdn", "lick", "drink", "lie"], z)}))
    R = pd.DataFrame(R); print(R.round(3).to_string(index=False)); g = R.groupby("net", sort=False); print("\nmean over the folds each has"); print(g.mean().drop(columns="fold").assign(folds=g.size()).round(3).to_string()); (REPORTS / "v2_end_to_end.json").write_text(json.dumps(dict(note="validation hours, all 16 cows, fixed settings; decides what to train, never a result", rows=R.to_dict("records")), indent=1)); return R


if __name__ == "__main__":
    if sys.argv[1] == "score": score()
    elif sys.argv[1] == "end": end_to_end()
    else:
        from .jobs import gpu
        with gpu(f"v2dev_{'_'.join(sys.argv[1:])}"): [{"train": train, "looks": looks}[sys.argv[1]](sys.argv[2], int(f)) for f in sys.argv[3:]]
