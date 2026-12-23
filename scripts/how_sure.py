"""How sure are the differences between mixes of networks? Fold 1's four practice segments, each read by networks that never saw it. No test hour is involved.

Every mix is judged with three naming settings and three seeds of the behaviour model; a paired bootstrap over 30-minute blocks then says how far each
difference could be luck. "plain" is the new ConvNeXt trained without the unlabelled days, "eyes" the one whose licking labels were checked by eye.
Writes reports/v2_how_sure.json. LightGBM process.
"""
from __future__ import annotations
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from cowcam import behave, v2, v2time
from cowcam.common import CLASSES, REPORTS, RUNS
from cowcam.score import confusion, f1_from_confusion

MIXES = ["first", "first+vit", "first+days", "first+plain", "first+eyes", "first+days+eyes", "first+days+vit"]; NAMING = (v2.START, "conf 0.15, tau 0.2", "conf 0.15, tau 0.35"); SEEDS = (0, 1, 2); OUT = RUNS / "v2/how_sure"
PAIRS = [("first+days", "first"), ("first+vit", "first"), ("first+plain", "first"), ("first+eyes", "first+days"), ("first+plain", "first+days"), ("first+days+eyes", "first+days"), ("first+days+vit", "first+days")]


def answers(a):
    """One mix and naming setting: an answer for every cow and time, averaged over the seeds, each segment judged by a model fitted on the other three."""
    m, n = a; f = OUT / f"{m}_{NAMING.index(n)}.parquet"
    if f.exists(): return pd.read_parquet(f)
    D = v2.table(1, tuple(m.split("+")), {**v2time.ASSOC, **v2.NAMING[n]}); k, y, u = D["k"], D["y"], D["u"]; ch = k.chunk.to_numpy(); P, p = np.zeros((len(ch), 7)), np.zeros(len(ch), int)
    for s in SEEDS:
        for g in np.unique(ch): o = u & (ch != g); P[ch == g] += v2time._fit(("lgbm_p3", s, D["X"][o], D["y"][o], D["X"][ch == g])) / len(SEEDS)
    for g in np.unique(ch): o = u & (ch != g); b, _ = behave.fit_bias(P[o], y[o], ch[o]); p[ch == g] = (np.log(P[ch == g] + 1e-9) + b).argmax(1) + 1
    p[~k.visible.to_numpy() & (k.age.to_numpy() > v2time.TIMEOUT)] = 0; R = k[["t", "cow", "chunk"]].assign(y=y, p=p); R = R[R.y > 0].reset_index(drop=True); f.parent.mkdir(parents=True, exist_ok=True); R.to_parquet(f); return R


def pictures(kind):
    """The same networks on single pictures: cows named right, and behaviour F1."""
    from cowcam.associate import iou
    from cowcam.crops import label_boxes
    from cowcam.truth import chunks
    C = v2.C; N, Y, P = [], [], []
    for x in v2.four(1)[0]:
        w = [q for q in v2.four(1)[0] if q != x]; V = label_boxes(chunks([x]).query("y>0"), v2.P); det = v2.boxes(w, x); at = det.groupby("t").indices; I, B = v2.blend(w, x, tuple(kind.split("+")))
        for t, ix in V.groupby("t").indices.items():
            if t in at: M = iou(V[C].to_numpy()[ix], det[C].to_numpy()[at[t]]); ok = M.max(1) > .5; j = at[t][M.argmax(1)[ok]]; N += (I[j].argmax(1) == V.cow.to_numpy()[ix[ok]] - 1).tolist(); Y += V.y.to_numpy()[ix[ok]].tolist(); P += (B[j].argmax(1) + 1).tolist()
    return dict(named=float(np.mean(N)), behaviour_f1=float(f1_from_confusion(confusion(np.array(Y), np.array(P))).mean()))


def main(workers=4, reps=2000):
    J = [(m, n) for m in MIXES for n in NAMING]
    with ProcessPoolExecutor(workers) as ex: R = dict(zip(J, ex.map(answers, J))); S = dict(zip(MIXES, ex.map(pictures, MIXES)))
    K = {j: {(int(c), int(b)): confusion(q.y.to_numpy(), q.p.to_numpy()) for (c, b), q in r.groupby(["chunk", r.t // 1800])} for j, r in R.items()}; key = sorted(K[J[0]]); by = {c: [q for q in key if q[0] == c] for c in sorted({c for c, _ in key})}; f1 = lambda j, d: np.mean([f1_from_confusion(sum(K[j][q] for q in d[c])) for c in by], 0)
    now = {m: np.mean([f1((m, n), by) for n in NAMING], 0) for m in MIXES}; r = np.random.default_rng(0); D = [{c: [q[i] for i in r.integers(0, len(q), len(q))] for c, q in by.items()} for _ in range(reps)]; V = {m: np.array([np.mean([f1((m, n), d).mean() for n in NAMING]) for d in D]) for m in MIXES}
    out = dict(note="fold 1's practice hours; explains the design, never a result", mixes={m: dict(f1=float(v.mean()), by_behaviour=dict(zip(CLASSES, map(float, v))), single_pictures=S[m]) for m, v in now.items()}, differences=[dict(what=a, against=b, gain=float(now[a].mean() - now[b].mean()), interval=np.percentile(V[a] - V[b], [2.5, 97.5]).tolist(), better_in=float((V[a] > V[b]).mean())) for a, b in PAIRS])
    (REPORTS / "v2_how_sure.json").write_text(json.dumps(out, indent=1) + "\n")
    for m, v in out["mixes"].items(): print(f"{m:18s} {v['f1']:.4f}  licking {v['by_behaviour']['licking']:.3f}  single pictures: named {v['single_pictures']['named']:.3f}, behaviour {v['single_pictures']['behaviour_f1']:.3f}")
    for d in out["differences"]: print(f"{d['what']:18s} against {d['against']:12s} {d['gain']:+.4f} ({d['interval'][0]:+.4f} to {d['interval'][1]:+.4f}), better in {d['better_in']:.0%}")


if __name__ == "__main__": main()
