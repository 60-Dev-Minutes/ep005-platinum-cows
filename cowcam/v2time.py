"""v2 behaviour-over-time model: v1's causal features plus a few seconds of motion, read by the average of one fixed family of boosted trees.

v1 picked one member of the family per fold on a single validation segment. Averaging all five with one shared set of class biases
does as well as the best pick without any picking, so nothing here is chosen per fold. LightGBM process; never import PyTorch here.
"""
from __future__ import annotations
import sys
from concurrent.futures import ProcessPoolExecutor
import joblib
import numpy as np
import pandas as pd
from . import behave, final
from .burst import motion_file, flow, flow_table, pixels
from .common import RUNS
from .stages import WH, plan, tag

ASSOC = dict(alpha=.8, lam=.5, tau=.35, conf=.4, eps=.03, beta=0.); TIMEOUT = 5400          # what most v1 folds chose
FAMILY = final.MODELS


def motion(det, src=None, chunk=None, file=None):
    """Optical flow and pixel change for each box, frames up to 4 s back. Cached under the detector that drew the boxes, or in the file given."""
    f = file or (motion_file(src, chunk) if src else None)
    if f is not None and f.exists():
        z = np.load(f); assert len(z["F"]) == len(det); return z["F"], [str(n) for n in z["names"]]
    R, V = flow(det); T, names = flow_table(R, pixels(det))
    if f is not None: f.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(f, F=T, V=V, names=np.array(names))
    return T, names


def rows(profile, chunk, det, I, B, F, names, assoc=ASSOC):
    """One row per cow and decision time: v1's features, then the motion of the box she was given (missing if she was not seen)."""
    ts, seg = final.clock(profile, chunk); k, X, cols = behave.table(det, I, B, ts, seg, WH[profile], assoc); d = k.det.to_numpy(); E = np.full((len(k), F.shape[1]), np.nan, np.float32); E[d >= 0] = F[d[d >= 0]]; k["chunk"] = chunk; return k, np.hstack([X, E]), cols + names


def _fit(a):
    """One LightGBM fit on one thread. Side by side this is several times faster than one fit on many threads, and gives the same trees."""
    name, seed, X, y, Xh = a; behave.LGB["num_threads"] = 1; b = behave.Booster(**{**FAMILY[name], "seeds": (seed,)}); m = b._fit(X, y, (seed,))[0]; return m.model_to_string() if Xh is None else m.predict(Xh, num_threads=1)


class Family:
    def fit(self, X, y, groups, cols, seeds=(0,), names=tuple(FAMILY), workers=4):
        self.cols, self.names = cols, names; self.keep = {n: [i for i, c in enumerate(cols) if not any(c.startswith(d) for d in FAMILY[n].get("drop", ()))] for n in names}; us = np.unique(groups); J = [(n, g) for n in names for g in us] + [(n, None) for n in names for _ in seeds]
        arg = lambda n, g, s: (n, s, X[:, self.keep[n]], y, None) if g is None else (n, s, X[groups != g][:, self.keep[n]], y[groups != g], X[groups == g][:, self.keep[n]]); S = [seeds[0]] * (len(names) * len(us)) + [s for _ in names for s in seeds]
        with ProcessPoolExecutor(workers) as ex: R = [h.result() for h in [ex.submit(_fit, arg(n, g, s)) for (n, g), s in zip(J, S)]]
        oof = np.zeros((len(y), 7))
        for (n, g), r in zip(J, R):
            if g is not None: oof[groups == g] += r / len(names)
        self.oof = oof; self.bias, self.oof_score = behave.fit_bias(oof, y, groups); self.text = [(n, r) for (n, g), r in zip(J, R) if g is None]; return self

    def raw(self, X):
        """Average of the family before any threshold."""
        import lightgbm as lgb
        if not hasattr(self, "_m"): self._m = [(n, lgb.Booster(model_str=t)) for n, t in self.text]
        return np.mean([m.predict(X[:, self.keep[n]], num_threads=3) for n, m in self._m], 0)

    def proba(self, X):
        P = self.raw(X); L = np.log(P + 1e-9) + self.bias; Q = np.exp(L - L.max(1, keepdims=True)); return Q / Q.sum(1, keepdims=True)

    def __getstate__(self): return {k: v for k, v in self.__dict__.items() if k != "_m"}


# --- development: train once per fold on v1's cross-fitted training rows, then score any network's validation outputs in seconds ---
def dev_model(fold, log=print):
    from .truth import dev
    f = RUNS / f"v2dev/time_{fold}.joblib"
    if f.exists(): return joblib.load(f)
    cross, tr, val, _ = plan(fold); o = final.outputs(fold); Y = pd.concat([dev(fold, "train"), dev(fold, "val")]); K = [rows("budget1080", c, *o[c], *motion(o[c][0], tag(cross[c]), c)) for c in tr]; k = pd.concat([q[0] for q in K], ignore_index=True); y, u = final.rows_for_training(k, Y); X = np.concatenate([q[1] for q in K])[u]
    m = Family().fit(X, y[u], k.chunk.to_numpy()[u], K[0][2]); joblib.dump(m, f, compress=3); log(f"fold {fold}: out-of-fold {m.oof_score:.3f}", flush=True); return m


def dev_score(fold, I, B, assoc=ASSOC, m=None):
    """Seven F1 scores on the fold's validation hours, all 16 cows, hidden ones included."""
    from .score import confusion, f1_from_confusion
    from .stages import detect
    from .truth import dev
    _, tr, val, _ = plan(fold); det = detect("budget1080", tr, val); m = m or dev_model(fold); k, X, cols = rows("budget1080", val, det, I, B, *motion(det, tag(tr), val), assoc); assert cols == m.cols
    y, _ = final.rows_for_training(k, dev(fold, "val")); e = y > 0; return f1_from_confusion(confusion(y[e], behave.decide(k, m.proba(X), TIMEOUT).p.to_numpy()[e]))


if __name__ == "__main__":
    from cowcam.v2time import dev_model as run          # so saved models name this module, not __main__
    run(int(sys.argv[1]))
