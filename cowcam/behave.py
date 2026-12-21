"""Behaviour decision: candidate family, class weighting, bias calibration and the extrapolation timeout."""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import associate, temporal
from .score import confusion, f1_from_confusion

PURGE = 120          # seconds dropped at both ends of every training segment (longest lag window is 60 s + gap)
TIMEOUTS = [0, 60, 300, 900, 1800, 3600, 5400, 9000]
LGB = dict(objective="multiclass", num_class=7, learning_rate=0.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=0.5,
           bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, max_bin=127, verbose=-1, deterministic=True, force_row_wise=True, num_threads=6)


def table(det, I, B, times, seg, WH, assoc=None, prior=None):
    """Label-free at inference: detections + network outputs (+ a place prior fitted on training labels) -> causal features."""
    a = associate.run(det, I, times, seg, prior=prior, WH=WH, **(assoc or {}))
    return temporal.features(temporal.tensorise(det, B, a, times, seg, WH))


def macro(y, p):
    return f1_from_confusion(confusion(y, p)).mean()


def fit_bias(P, y, groups, sweeps=3):
    """Additive log-bias per class by coordinate ascent on group-averaged macro F1 (out-of-fold probabilities only)."""
    L = np.log(P + 1e-9); b = np.zeros(7); grid = np.linspace(-1.5, 1.5, 13); us = [groups == g for g in np.unique(groups)]
    def f(b): p = (L + b).argmax(1) + 1; return np.mean([macro(y[u], p[u]) for u in us] + [macro(y, p)]) - 0.002 * np.abs(b).mean()
    best = f(b)
    for _ in range(sweeps):
        for k in range(7):
            for g in grid:
                c = b.copy(); c[k] = g; s = f(c)
                if s > best + 1e-6: best, b = s, c
    return b - b.mean(), best


class Booster:
    def __init__(self, power=0.5, rounds=250, seeds=(0, 1, 2), drop=(), params=None):
        self.power, self.rounds, self.seeds, self.drop, self.params = power, rounds, seeds, tuple(drop), params or {}

    def _w(self, y):
        n = np.bincount(y, minlength=8)[y]; w = n ** -self.power; return w / w.mean()

    def _fit(self, X, y, seeds):
        import lightgbm as lgb
        d = lgb.Dataset(X, y - 1, weight=self._w(y), free_raw_data=False)
        return [lgb.train({**LGB, **self.params, "seed": s}, d, self.rounds) for s in seeds]

    def fit(self, X, y, groups, cols):
        self.keep = [i for i, c in enumerate(cols) if not any(c.startswith(d) for d in self.drop)]; X = X[:, self.keep]
        oof = np.zeros((len(y), 7))
        for g in np.unique(groups):
            m = groups == g; oof[m] = np.mean([b.predict(X[m]) for b in self._fit(X[~m], y[~m], self.seeds[:1])], 0)
        self.bias, self.oof_score = fit_bias(oof, y, groups); self.oof = oof
        self.models = self._fit(X, y, self.seeds); return self

    def proba(self, X):
        P = np.mean([b.predict(X[:, self.keep]) for b in self.models], 0); L = np.log(P + 1e-9) + self.bias
        Q = np.exp(L - L.max(1, keepdims=True)); return Q / Q.sum(1, keepdims=True)


def decide(key, P, timeout):
    """One row per cow-time. source: observed / inferred / unknown. Inference expires after `timeout` seconds."""
    k = key[["t", "cow", "seg", "visible", "age", "never", "post"]].copy(); k["p"] = P.argmax(1) + 1; k["conf"] = P.max(1)
    k["source"] = np.where(k.visible, "observed", np.where(k.age <= timeout, "inferred", "unknown"))
    k.loc[k.source == "unknown", ["p", "conf"]] = 0; return k
