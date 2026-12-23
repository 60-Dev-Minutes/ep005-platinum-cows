"""Labels the camera model makes for itself on days nobody labelled.

`trust` measures how often they would be right, on validation hours only. Pooling evidence along each box's track was tried and did
not help. Using each cow at most once per picture did: names over 0.8 are right 98% of the time and cover 70% of cows.
`teach` writes the labels. The teacher is the average of v1 networks trained on nothing but the segments the student may see, so
nothing about validation or test hours can reach a student through it.
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from .associate import _soft_exclusive, iou
from .jobs import whole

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


def inside(chunks, kind="net", suffix="model.pt"):
    """v1 networks (or detectors) whose training segments all lie within these, largest first."""
    from .common import RUNS
    return sorted((p.parent.name for p in (RUNS / kind).glob(f"*/{suffix}") if set(p.parent.name) <= set(map(str, chunks))), key=lambda n: (-len(n), n))


DAY = (1690261200, 1690347600)          # 25 July 2023, Chicago: the labelled day


def _lesson(d, I, b, name_over):
    """Turns log-probabilities of names and probabilities of behaviours into training targets. Each cow is used at most once per picture; unsure names teach nothing."""
    N = np.zeros_like(I, float)
    for ix in d.groupby("t").indices.values(): N[ix] = _soft_exclusive(I[ix], 12)
    cow, sure = N.argmax(1), N.max(1); q = np.full((len(d), 16), .05 / 16); q[np.arange(len(d)), cow] += .95
    d[[f"i{j}" for j in range(1, 17)]] = q; d[[f"b{j}" for j in range(1, 8)]] = b; d["wi"] = (sure > name_over).astype(float); d["wb"] = 1.0
    share = b.mean(0); d["draw"] = (b / share ** .6).sum(1) * np.bincount(cow, minlength=16)[cow] ** -.3; return d


def _prob(B): b = np.exp(B - B.max(1, keepdims=True)); return b / b.sum(1, keepdims=True)


def _first_round(d, nets):
    from . import v2net
    from .common import RUNS
    from .moredays import OUT
    Z = [v2net.predict(RUNS / f"net/{n}/model.pt", d, OUT) for n in nets]; return [np.mean([z[k] for z in Z], 0) for k in (0, 1)]


def teach(chunks, name_over=.8, every=60, most=None, log=print):
    """Boxes, names and soft behaviour labels on the unlabelled days, for a network trained on exactly these segments. PyTorch process.

    every: seconds between the frames used. most: at most this many teachers, those trained on most footage first. The labelled day is never read."""
    from . import detect as D
    from .common import RUNS
    from .moredays import OUT
    from .stages import tag
    w = tag(chunks); f = RUNS / f"selftrain/labels_{w}{'' if every == 60 else f'_every{every}'}.parquet"
    if f.exists(): return pd.read_parquet(f)
    f.parent.mkdir(exist_ok=True); P = {int(p.stem): p for p in sorted(OUT.glob("*.jpg")) if int(p.stem) % every == 0}; assert P and not any(DAY[0] <= t < DAY[1] for t in P), "the labelled day must not be here"; det, nets = inside(chunks, "det", "best.pt")[0], inside(chunks)[:most]; d = D.predict(RUNS / f"det/{det}/best.pt", list(P.values())); d = d[d.conf >= RULE["conf"]].sort_values(["t", "x1"], ignore_index=True)
    I, B = _first_round(d, nets); d = _lesson(d, I, _prob(B), name_over)
    whole(f.with_suffix(".names.npy"), lambda h: np.save(h, I.astype(np.float16))); whole(f, d.to_parquet); log(f"[teach {w}] detector {det}, networks {nets}: {len(P)} frames, {len(d)} boxes, named {d.wi.mean():.2f}; behaviour shares {np.round(_prob(B).mean(0), 3)}", flush=True); return d


def teach_again(chunks, reader, name_over=.8, every=180, most=None, log=print):
    """A second round: the same boxes, read by a network that has already learned from the first round and from the same segments, no others.
    Names and behaviours are the average of both rounds. On held-out segment 4 the names are right 88.8% of the time, against 86.3% for the first round
    and 87.3% for the new network alone. reader: (boxes, folder) -> log-probabilities of names and behaviours."""
    from .common import RUNS
    from .moredays import OUT
    from .stages import tag
    w = tag(chunks); g = RUNS / f"selftrain/labels_{w}_every{every}.parquet"; f = g.with_name(g.stem + "_again.parquet"); raw = g.with_suffix(".names.npy")
    if f.exists(): return pd.read_parquet(f)
    d = pd.read_parquet(g); assert not ((d.t >= DAY[0]) & (d.t < DAY[1])).any(); was = d.wi.mean(); b = d[[f"b{j}" for j in range(1, 8)]].to_numpy()
    if not raw.exists(): A = _first_round(d, inside(chunks)[:most])[0].astype(np.float16); whole(raw, lambda h: np.save(h, A))
    A = np.load(raw).astype(np.float32); assert len(A) == len(d); I, B = reader(d, OUT); d = _lesson(d, (A + I) / 2, (b + _prob(B)) / 2, name_over); whole(f, d.to_parquet)
    log(f"[teach again {w}] {len(d)} boxes, named {was:.2f} before, {d.wi.mean():.2f} now; both rounds agree on {np.mean(A.argmax(1) == I.argmax(1)):.2f} of names; behaviour shares {np.round(d[[f'b{j}' for j in range(1, 8)]].mean().to_numpy(), 3)}", flush=True); return d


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
