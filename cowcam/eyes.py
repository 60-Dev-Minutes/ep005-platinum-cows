"""Labels made by eye at the mineral corner, on days nobody labelled. Licking is the rarest behaviour and the camera's weakest.

A large vision model (Claude Opus 5.6) looked at five moments of each cow, 5 s before to 5 s after, at full resolution, and wrote down what she was
doing. It worked from the dataset's published rules and pen map and saw no label made by people. It was tested blind first (docs/EXPERIMENTS.md).

Three rules keep the folds apart. A training set uses only labels for boxes its own networks were unsure about, and every such box was labelled, so
which labels exist says nothing about other segments. How far a label is trusted is measured on people's labels from inside the set's own segments.
And no picture from the labelled day is ever used as an extra example. Labels and pictures stay local; nothing here runs at prediction time.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .associate import iou
from .common import DATA
from .selftrain import DAY

HOME = DATA / "eyes"; C = ["x1", "y1", "x2", "y2"]; B = [f"b{j}" for j in range(1, 8)]; LICK = 5; NOT_A_COW = 0          # the detector sometimes boxes a person
CORNER = (742, 122, 788, 152)          # far end of the pen, in budget pixels; a box that touches it is a cow beside the mineral block or the last headlocks
UNSURE = (.1, .9)                       # the set's own first-round networks: probability of licking
SAME = .6                               # overlap at which two detectors drew the same cow
LEVELS = ("licking", "perhaps licking", "perhaps not", "not licking"); PRIOR = dict(zip(LEVELS, (1.5, .5, -.5, -1.5))); WEIGHT = 6.0          # log odds before any check, and how many checks they count for
PUSH = .75          # labels and networks stumble over the same cows, so a label counts for a little less than it would on its own (chosen on 99 people-labelled cows)


def level(a, sure): return np.where(np.asarray(a) == LICK, np.where(np.asarray(sure) >= 2, LEVELS[0], LEVELS[1]), np.where(np.asarray(sure) >= 2, LEVELS[3], LEVELS[2]))


def asks(first, dark=()):
    """Which boxes of a set's first-round lessons it wants looked at."""
    b = first[C].to_numpy(float); r = CORNER; p = first[f"b{LICK}"].to_numpy(); return (b[:, 0] < r[2]) & (b[:, 2] > r[0]) & (b[:, 1] < r[3]) & (b[:, 3] > r[1]) & (first.conf >= .25).to_numpy() & (p > UNSURE[0]) & (p < UNSURE[1]) & ~first.t.isin(list(dark)).to_numpy()


def trust(checks, segments):
    """Log odds that a cow was licking, for each kind of answer, from cows that people labelled inside these segments."""
    k = checks[checks.seg.isin(list(map(int, segments)))]; l, y = level(k.a, k.sure), (k.y == LICK).to_numpy(); T = {}
    e = {n: np.exp(PRIOR[n] / 2) for n in LEVELS}; up, dn = sum(e.values()), sum(1 / v for v in e.values())
    for n in LEVELS: T[n] = float(np.log(((l[y] == n).sum() + WEIGHT * e[n] / up) / (y.sum() + WEIGHT)) - np.log(((l[~y] == n).sum() + WEIGHT / e[n] / dn) / ((~y).sum() + WEIGHT)))
    return T


def _match(d, L, ask):
    """For each asked box, the row of the label that belongs to the same cow, else -1."""
    g = L.groupby("t").indices; V = L[C].to_numpy(float); b = d[C].to_numpy(float); t = d.t.to_numpy(); out = np.full(len(d), -1)
    for i in np.flatnonzero(ask):
        if t[i] in g:
            m = iou(b[[i]], V[g[t[i]]])[0]
            if m.max() >= SAME: out[i] = g[t[i]][m.argmax()]
    return out


def merge(d, L, T, ask, boost=2.0):
    """Lessons with the labels worked in: what the networks thought, moved by the label's log odds. Rows without a label stay exactly as they were."""
    assert not ((L.t >= DAY[0]) & (L.t < DAY[1])).any(), "the labelled day must not be here"
    d = d.copy(); m = _match(d, L, ask); w = np.flatnonzero(m >= 0); q = L.iloc[m[w]]; b = d[B].to_numpy(float, copy=True); share = b.mean(0) ** .6; was = (b / share).sum(1); o = np.arange(7) != LICK - 1
    for i, n, a, s in zip(w, level(q.a, q.sure), q.a, q.sure):
        if a == NOT_A_COW: continue
        p = np.clip(b[i, LICK - 1], .02, .98); p = np.clip(1 / (1 + np.exp(-(np.log(p / (1 - p)) + PUSH * T[n]))), .02, .98); r = b[i].copy()
        if a != LICK: r[int(a) - 1] += .25 * s          # what she did instead, as seen
        b[i, o] = (1 - p) * (r[o] + 1e-4) / (r[o] + 1e-4).sum(); b[i, LICK - 1] = p
    d[B] = b; k = np.ones(len(d)); k[w] = boost; d["draw"] = d["draw"] * (b / share).sum(1) / was * k; no = w[(q.a == NOT_A_COW).to_numpy()]
    if len(no): d.loc[d.index[no], [c for c in ("wi", "wb", "draw") if c in d]] = 0.0          # a person, say: nothing to learn here
    return d, w


def load(name): return pd.read_parquet(HOME / f"{name}.parquet")


def apply(segments, first, lessons, log=print):
    """first: the set's first-round lessons, which decide what it asked for. lessons: what it is about to learn from."""
    dark = set(load("dark").t); ask = asks(first, dark); L = load("mineral"); T = trust(load("checks"), segments); d, w = merge(lessons, L, T, ask); missing = int(ask.sum() - len(w))
    if missing > .02 * ask.sum(): raise SystemExit(f"{missing} of the {int(ask.sum())} boxes this set asked for carry no label yet")
    log(f"[eyes {''.join(map(str, segments))}] {len(w)} labels used, trust {({k: round(v, 1) for k, v in T.items()})}; licking share of those boxes {lessons[f'b{LICK}'].to_numpy()[w].mean():.2f} before, {d[f'b{LICK}'].to_numpy()[w].mean():.2f} now", flush=True); return d
