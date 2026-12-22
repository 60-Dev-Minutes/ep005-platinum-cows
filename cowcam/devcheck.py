"""Development evidence for a second attempt (v2). Training and validation segments only; no test segment is read here."""
from __future__ import annotations
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .common import CLASSES, REPORTS, RUNS
from .score import confusion, f1_from_confusion

F = REPORTS / "v2_development.json"


def _save(key, v):
    d = json.loads(F.read_text()) if F.exists() else dict(note="validation hours only, averaged over five folds; used to decide what to try next, never to change the v1 result"); d[key] = v; F.write_text(json.dumps(d, indent=1) + "\n")


def curve():
    """Does more training footage help? Same validation segment, networks trained on two segments against three. Cached outputs."""
    from .associate import iou
    from .crops import label_boxes
    from .stages import detect, infer_net, plan
    from .truth import dev
    C = ["x1", "y1", "x2", "y2"]; R = {"two segments": [], "three segments": []}
    for f in range(1, 6):
        cross, tr, val, _ = plan(f); V = label_boxes(dev(f, "val").query("y>0"), "budget1080"); d = detect("budget1080", tr, val); at = d.groupby("t").indices; I, J = [], []
        for t, ix in V.groupby("t").indices.items():
            if t in at: M = iou(V[C].to_numpy()[ix], d[C].to_numpy()[at[t]]); ok = M.max(1) > .5; I += ix[ok].tolist(); J += at[t][M.argmax(1)[ok]].tolist()
        y, c = V.y.to_numpy()[I], V.cow.to_numpy()[I]; s = lambda z: [float((z[0][J].argmax(1) + 1 == c).mean()), float(f1_from_confusion(confusion(y, z[1][J].argmax(1) + 1)).mean())]
        R["two segments"].append(np.mean([s(infer_net("budget1080", w, tr, val)) for w in cross.values()], 0).tolist()); R["three segments"].append(s(infer_net("budget1080", tr, tr, val)))
    out = {k: dict(identity=float(np.mean(v, 0)[0]), behaviour_f1=float(np.mean(v, 0)[1]), per_fold=v) for k, v in R.items()}; _save("training_footage", out); print({k: (round(v["identity"], 3), round(v["behaviour_f1"], 3)) for k, v in out.items()})


def _attach(k, X, src):
    from .burst import motion_file
    E = []
    for c, g in k.groupby("chunk", sort=False): z = np.load(motion_file(src[c], c)); d = g.det.to_numpy(); e = np.full((len(g), z["F"].shape[1]), np.nan, np.float32); e[d >= 0] = z["F"][d[d >= 0]]; E.append(e); names = [str(n) for n in z["names"]]
    return np.hstack([X, np.concatenate(E)]), names


def _one(a):
    from . import behave, final
    from .stages import plan, tag
    from .truth import dev
    f, use, seed = a; behave.LGB["num_threads"] = 3; s = json.loads((RUNS / f"final/fold_{f}/selection.json").read_text()); c = s["chosen"]; cross, tr, val, _ = plan(f); Y = pd.concat([dev(f, "train"), dev(f, "val")])
    kt, Xt, cols = final.build(final.outputs(f), "budget1080", tr, s["assoc"], {q: None for q in tr}); kv, Xv, _ = final.build(final.outputs(f, ensemble=c["ensemble"]), "budget1080", [val], s["assoc"], {val: None}); src = {**{q: tag(cross[q]) for q in tr}, val: tag(tr)}
    if use: Xt, n = _attach(kt, Xt, src); Xv, _ = _attach(kv, Xv, src); cols = cols + n
    yt, u = final.rows_for_training(kt, Y); yv, _ = final.rows_for_training(kv, Y); m = behave.Booster(**{**final.MODELS[c["model"]], "seeds": (seed,)}).fit(Xt[u], yt[u], kt.chunk.to_numpy()[u], cols); e = yv > 0
    return f1_from_confusion(confusion(yv[e], behave.decide(kv, m.proba(Xv), c["timeout"]).p.to_numpy()[e])).tolist(), float(m.oof_score)


def motion(seeds=(0, 1)):
    """v1's chosen model per fold, refitted with and without a few seconds of motion before each decision."""
    J = [(f, u, s) for f in range(1, 6) for u in (False, True) for s in seeds]
    with ProcessPoolExecutor(3) as ex: R = dict(zip(J, ex.map(_one, J)))
    get = lambda u: np.array([np.mean([R[f, u, s][0] for s in seeds], 0) for f in range(1, 6)]); a, b = get(False), get(True); oof = [float(np.mean([R[f, u, s][1] for f in range(1, 6) for s in seeds])) for u in (False, True)]
    out = dict(seeds=len(seeds), v1=float(a.mean()), with_motion=float(b.mean()), per_fold=dict(v1=a.mean(1).tolist(), with_motion=b.mean(1).tolist()), class_f1={c: [float(x), float(y)] for c, x, y in zip(CLASSES, a.mean(0), b.mean(0))}, training_segments_out_of_fold=oof); _save("motion", out); print(json.dumps(out))


if __name__ == "__main__": {"curve": curve, "motion": motion}[sys.argv[1]]()
