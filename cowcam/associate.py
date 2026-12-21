"""Strictly causal identity filter.

Each detection carries a posterior over the 16 enrolled cows. Posteriors flow forward along
boxes that overlap between consecutive frames, are multiplied by appearance evidence and a
motion term, softly normalised so each cow is used at most once (Sinkhorn), then resolved
one-to-one with the Hungarian algorithm. State is cleared at every segment start and gap.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PARAMS = dict(conf=0.25, alpha=0.6, eps=0.03, iou=0.45, lam=0.5, tau=0.30, max_gap=60, sink=8)


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    A = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); B = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (A[:, None] + B[None] - i + 1e-9)


def _soft_exclusive(L, n):
    """Row-stochastic posterior with column sums pushed below one."""
    P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    for _ in range(n):
        P /= np.maximum(P.sum(0, keepdims=True), 1); P /= P.sum(1, keepdims=True)
    return P


def run(det, I, times, seg, **kw):
    """det: t,x1..y2,conf; I: log p(id). Returns det row index, cow, posterior, margin, tracklet stats."""
    p = {**PARAMS, **kw}; out = []
    box = det[["x1", "y1", "x2", "y2"]].to_numpy(float); keep = det.conf.to_numpy() >= p["conf"]
    by = {t: ix[keep[ix]] for t, ix in det.groupby("t").indices.items()}
    state = None; last_t = last_s = None
    for t, s in zip(times, seg):
        if state is None or s != last_s or t - last_t > p["max_gap"]:
            pb, pP = np.zeros((0, 4)), np.zeros((0, 16)); cb, ct = np.full((16, 4), np.nan), np.full(16, -1.0); state = True
        last_t, last_s = t, s; ix = by.get(t, np.zeros(0, int))
        if len(ix) == 0:
            pb, pP = np.zeros((0, 4)), np.zeros((0, 16)); continue
        b = box[ix]; prior = np.full((len(ix), 16), 1 / 16); link = np.zeros(len(ix)); near = np.full(len(ix), 9.0)
        sz = np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])); c = (b[:, :2] + b[:, 2:]) / 2
        if len(pb):
            M = iou(b, pb); r, q = linear_sum_assignment(-M)
            for i, j in zip(r, q):
                if M[i, j] > p["iou"]:
                    e = min(1, p["eps"] / max(M[i, j], .05) ** 2); prior[i] = (1 - e) * pP[j] + e / 16; link[i] = M[i, j]
            pc = (pb[:, :2] + pb[:, 2:]) / 2
            near = np.linalg.norm(c[:, None] - pc[None], axis=2).min(1) / sz
        L = p["alpha"] * I[ix] + np.log(prior + 1e-6)
        seen = ct >= 0
        if seen.any() and p["lam"] > 0:
            cc = (cb[:, :2] + cb[:, 2:]) / 2; d = np.linalg.norm(c[:, None] - np.nan_to_num(cc)[None], axis=2) / sz[:, None]
            allow = 1 + np.maximum(t - ct, 15) / 15
            L = L - np.where(seen[None], p["lam"] * np.minimum(d / allow, 4), p["lam"])
        P = _soft_exclusive(L, p["sink"])
        C = -np.log(P + 1e-9); D = np.full((len(ix), len(ix)), -np.log(p["tau"]))
        r, q = linear_sum_assignment(np.hstack([C, D]))
        srt = np.sort(P, 1); mg = srt[:, -1] - srt[:, -2]
        for i, j in zip(r, q):
            if j < 16:
                out.append((t, j + 1, ix[i], P[i, j], mg[i], link[i], near[i])); cb[j], ct[j] = b[i], t
        pb, pP = b, P
    return pd.DataFrame(out, columns=["t", "cow", "det", "post", "margin", "link", "near"])
