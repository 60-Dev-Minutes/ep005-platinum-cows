"""End-to-end scorer for the fixed-camera challenge (B) and the paired comparison (C).

The eligibility grid comes from human labels only. A missing answer is a false negative for
the true class; a wrong class is one false positive plus one false negative.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .common import CLASSES, MISSING

THRESHOLDS = {"Bronze": 0.554, "Silver": 0.632, "Gold": 0.737, "Platinum": 0.737}


def align(truth: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    """truth[t,cow,y] is the roster; returns predicted code for each roster row (0 = missing)."""
    if truth.duplicated(["t", "cow"]).any():
        raise ValueError("duplicate roster keys")
    if len(pred) and pred.duplicated(["t", "cow"]).any():
        raise ValueError("more than one answer for a cow at one decision time")
    if not truth.y.between(1, 7).all():
        raise ValueError("roster contains unknown labels")
    m = truth[["t", "cow"]].merge(pred[["t", "cow", "p"]], on=["t", "cow"], how="left", validate="one_to_one")
    p = m.p.fillna(MISSING).astype(int).to_numpy()
    if not ((p >= 0) & (p <= 7)).all():
        raise ValueError("invalid class code")
    return p


def confusion(y, p):
    """7 x 8 matrix, rows = truth 1..7, columns = missing,1..7"""
    y, p = np.asarray(y, int), np.asarray(p, int)
    return np.bincount((y - 1) * 8 + p, minlength=56).reshape(7, 8)


def f1_from_confusion(C):
    C = np.asarray(C, float)
    tp = np.stack([C[..., k, k + 1] for k in range(7)], -1)
    sup = C.sum(-1)
    predn = C[..., :, 1:].sum(-2)
    d = sup + predn                       # 2TP+FP+FN
    return np.divide(2 * tp, d, out=np.zeros_like(tp), where=d > 0)


def summarise(y, p):
    C = confusion(y, p); f = f1_from_confusion(C)
    return dict(macro_f1=float(f.mean()), f1=dict(zip(CLASSES, map(float, f))),
                support=dict(zip(CLASSES, map(int, C.sum(1)))),
                absent=[c for c, s in zip(CLASSES, C.sum(1)) if s == 0],
                coverage=float((np.asarray(p) > 0).mean()) if len(p) else 0.0,
                accuracy=float((np.asarray(p) == np.asarray(y)).mean()) if len(p) else 0.0,
                n=int(len(y)), confusion=C.tolist())


def fold_mean(per_fold: dict):
    if sorted(per_fold) != [1, 2, 3, 4, 5]:
        raise ValueError("five complete folds are required")
    return float(np.mean([per_fold[k]["macro_f1"] for k in sorted(per_fold)]))


def paired_bootstrap(df, block_min=30, reps=4000, seed=0):
    """df: fold,t,y,a,b. Resample contiguous blocks within (fold, segment); all cows move together."""
    df = df.copy(); df["blk"] = df.groupby("seg").t.transform(lambda s: (s - s.min()) // (block_min * 60))
    rng = np.random.default_rng(seed); da = np.zeros(reps); db = np.zeros(reps); nf = df.fold.nunique()
    for _, g in df.groupby("fold"):
        CA = np.zeros((reps, 7, 8)); CB = np.zeros((reps, 7, 8))
        for _, s in g.groupby("seg"):
            blocks = [b for _, b in s.groupby("blk")]
            A = np.stack([confusion(b.y, b.a) for b in blocks]); B = np.stack([confusion(b.y, b.b) for b in blocks])
            w = rng.multinomial(len(blocks), np.ones(len(blocks)) / len(blocks), size=reps)
            CA += np.tensordot(w, A, 1); CB += np.tensordot(w, B, 1)
        da += f1_from_confusion(CA).mean(-1) / nf; db += f1_from_confusion(CB).mean(-1) / nf
    d = da - db; q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return dict(block_min=block_min, reps=reps, delta_ci=q(d), a_ci=q(da), b_ci=q(db), p_gt0=float((d > 0).mean()))


def verdict(B=None, C=None, sensor=None, *, folds_complete=False, comparator_verified=False, frozen=False,
            leakage_ok=False, alignment_ok=False, synthetic=False, oracle=False, pilot=False, delta_ci=None):
    """Medal logic. Strict inequalities on unrounded scores; any failed precondition blocks the award."""
    blockers = []
    if synthetic: blockers.append("synthetic data")
    if oracle: blockers.append("oracle inputs")
    if pilot: blockers.append("pilot subset")
    if not folds_complete: blockers.append("missing folds")
    if not frozen: blockers.append("configuration not frozen")
    if not leakage_ok: blockers.append("leakage tests not passed")
    if not alignment_ok: blockers.append("alignment not audited")
    if B is None: blockers.append("no camera score")
    tier = "None"
    if not blockers:
        for name in ("Bronze", "Silver", "Gold"):
            if B > THRESHOLDS[name]: tier = name
    pblock = list(blockers)
    if not comparator_verified: pblock.append("comparator unverified")
    if C is None or sensor is None: pblock.append("no paired comparison")
    num = B is not None and B > THRESHOLDS["Platinum"]
    cnum = C is not None and C > THRESHOLDS["Platinum"]
    win = C is not None and sensor is not None and C > sensor
    plat = not pblock and num and cnum and win
    status = "awarded" if plat else ("unverified" if pblock else "not met")
    return dict(tier="Platinum" if plat else tier, platinum=status, blockers=pblock,
                threshold_cleared_B=bool(num), threshold_cleared_C=bool(cnum), paired_win=bool(win),
                uncertainty=None if delta_ci is None else ("conclusive" if delta_ci[0] > 0 or delta_ci[1] < 0 else "inconclusive"))
