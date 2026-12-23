"""How much labelled footage does one camera need, and what do more cows cost?

    python scripts/how_much_data.py footage     about 5 minutes: 30 runs on 8.4 or 12.6 hours of labelled footage
    python scripts/how_much_data.py cows        about 1 minute: naming when 2 to 16 cows are enrolled

Both use the first run's networks and ways of working, at its usual settings. Every judged hour is unseen by the networks that read it, by the
behaviour model and by the thresholds. Quick checks for the write-up: they decide nothing. Result: reports/how_much_data.json.
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); OUT = ROOT / "reports/how_much_data.json"; B4 = ["x1", "y1", "x2", "y2"]
EFFORT = dict(source="MmCows paper, checklist item 5c: US$6,991.50 at US$15 an hour for one day, four cameras", hours_total=466, hours_one_camera_estimate=177)
NOTE = "First run's networks and behaviour model, one barn, one day, one camera. Every judged hour was unseen by the models that judged it. Quick checks made for the write-up; they decide nothing and are not official results."


def rows(x, w, nets):
    """Behaviour-over-time rows for segment x, from boxes and networks that learned only inside w. No motion: the first run had none."""
    from cowcam import final, v2, v2time
    from cowcam.truth import chunks
    w = sorted(w); det = v2.boxes(w, x); Z = [v2.reading("first", n, w, x) for n in nets]; I, B = (np.mean([z[k] for z in Z], 0) for k in (0, 1))
    k, X, cols = v2time.rows(v2.P, x, det, I, B, *v2time.motion(det, file=v2.movement(w, x)), v2time.ASSOC); y, u = final.rows_for_training(k, chunks([x])); return k, X[:, [i for i, c in enumerate(cols) if not c.startswith(("f_", "x_"))]].astype(np.float32), y, u


def run(a):
    """Learn from n labelled segments, answer segment x. With two, each is read by a network that had one of them and one other segment, never x."""
    from cowcam import behave, v2, v2time
    from cowcam.score import confusion, f1_from_confusion
    n, x, w = a; rest = [q for q in range(1, 6) if q not in (x, *w)]; T = []
    if n == 2:
        c = rest[(x + sum(w)) % 2]; e = [q for q in rest if q != c][0]; test = rows(x, [*w, c], [v2.tag(list(w))])
        for g in w: b = [q for q in w if q != g][0]; T.append(rows(g, [b, c, e], [v2.tag(sorted([b, c]))]))
    else:
        test = rows(x, w, v2.inside(list(w)))
        for g in w: q = sorted([*[r for r in w if r != g], *rest]); T.append(rows(g, q, v2.inside(q)))
    ch = np.concatenate([np.full(len(t[2]), g) for g, t in zip(w, T)]); X, y, u = (np.concatenate([t[i] for t in T]) for i in (1, 2, 3)); O = np.zeros((len(y), 7))
    for g in w: o = u & (ch != g); O[ch == g] = v2time._fit(("lgbm_p3", 0, X[o], y[o], X[ch == g]))
    b, _ = behave.fit_bias(O[u], y[u], ch[u]); k, Xt, yt, _ = test; p = (np.log(v2time._fit(("lgbm_p3", 0, X[u], y[u], Xt)) + 1e-9) + b).argmax(1) + 1; p[~k.visible.to_numpy() & (k.age.to_numpy() > v2time.TIMEOUT)] = 0
    e = yt > 0; return dict(segments=n, judged=x, pictures=int(sum(t[0].t.nunique() for t in T)), f1=float(f1_from_confusion(confusion(yt[e], p[e])).mean()))


def footage(workers=4):
    J = []
    for x in range(1, 6): a, b, c, d = [q for q in range(1, 6) if q != x]; J += [(2, x, p) for p in ((a, b), (c, d), (a, c), (b, d))] + [(3, x, t) for t in ((a, b, c), (b, c, d))]
    with ProcessPoolExecutor(workers) as ex: d = pd.DataFrame(ex.map(run, J))
    print(d.round(4).to_string()); return {str(n): dict(labelled_hours=round(q.pictures.mean() * 15 / 3600, 1), pictures=int(round(q.pictures.mean())), runs=len(q), mean_score=round(q.f1.mean(), 4), lowest=round(q.f1.min(), 4), highest=round(q.f1.max(), 4), runs_above_silver=int((q.f1 > .632).sum())) for n, q in d.groupby("segments")}


def cows():
    from cowcam import v2
    from cowcam.associate import iou
    from cowcam.crops import label_boxes
    from cowcam.truth import chunks
    r = np.random.default_rng(0); R, one = [], []
    for w in v2.sets()[:10]:
        for x in v2.cross(w):
            V = label_boxes(chunks([x]).query("y>0"), v2.P); det = v2.boxes(w, x); at = det.groupby("t").indices; J, K = [], []
            for t, ix in V.groupby("t").indices.items():
                if t in at: M = iou(V[B4].to_numpy()[ix], det[B4].to_numpy()[at[t]]); ok = M.max(1) > .5; K += ix[ok].tolist(); J += at[t][M.argmax(1)[ok]].tolist()
            cow = V.cow.to_numpy()[K] - 1; I = v2.blend(w, x, ("first",))[0][J]
            for n in v2.inside(w): one.append((len(n), float((v2.reading("first", n, w, x)[0][J].argmax(1) == cow).mean())))
            for k in (2, 4, 8, 12, 16):
                for _ in range(1 if k == 16 else 12): g = np.sort(r.choice(16, k, replace=False)); m = np.isin(cow, g); R.append((k, float((g[I[m][:, g].argmax(1)] == cow[m]).mean())))
    mean = lambda q, c: {str(k): round(v, 4) for k, v in pd.DataFrame(q, columns=[c, "right"]).groupby(c).right.mean().items()}; return mean(R, "cows"), mean(one, "segments")


if __name__ == "__main__":
    what, out = sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else OUT; t0 = time.time(); z = json.loads(OUT.read_text()) if OUT.exists() else {}; z.update(note=NOTE, labelling_effort=EFFORT)
    if what == "footage": z["footage"] = footage()
    elif what == "cows": z["naming_by_number_of_cows"], z["naming_one_network_by_segments_learned"] = cows()
    else: raise SystemExit(__doc__)
    out.write_text(json.dumps(z, indent=1) + "\n"); print(f"written to {out} after {time.time() - t0:.0f} s")
