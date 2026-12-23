"""What the parameter search tried, what each part was worth, and whether the naming grid was wide enough.

    python scripts/parameter_search.py          under a minute, no GPU

Practice (validation) hours only: no test hour is read. Part 1 only collects what `train` saved when each fold chose its settings, before the
test. Part 2 replays cow naming, and single frames with an offset per behaviour, on those same practice hours; it was written after the verdict
and cannot change it.
Result: reports/parameter_search.csv (every behaviour setting in every fold) and reports/parameter_search.json.
"""
from __future__ import annotations
import json, sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from cowcam import associate, behave, final, temporal
from cowcam.common import CLASSES, REPORTS, RUNS, folds

PROFILE, BOX = "budget1080", ["x1", "y1", "x2", "y2"]
USUAL = dict(alpha=0.8, lam=0.5, tau=0.35, conf=0.4, eps=0.03)      # the best single naming setting over all five folds
STEPS = {"each frame alone, likeliest cow per box": None,
         "each frame alone, one box per cow": dict(USUAL, eps=1.0, lam=0.0),
         "and names carried along overlapping boxes": dict(USUAL, lam=0.0),
         "and distance from her last box": USUAL}
WIDER = [dict(alpha=a, lam=l, tau=t, conf=c, eps=0.03) for a, l, t, c in product((0.8, 1.0, 1.3), (0.5, 1.0), (0.35, 0.5, 0.65), (0.4, 0.5, 0.6))]


def likeliest(det, I, conf):
    """No memory and no matching: every box takes its likeliest cow, and the surest box keeps her if several want the same one."""
    d = pd.DataFrame(dict(t=det.t, cow=I.argmax(1) + 1, det=np.arange(len(det)), post=np.exp(I.max(1))))[det.conf.to_numpy() >= conf]
    return d.sort_values("post", ascending=False).drop_duplicates(["t", "cow"]).sort_values(["t", "cow"], ignore_index=True)


def switches(asg, det, truth):
    """How often the name on one real cow changes between sightings at most a minute apart (the rule in evaluate.py)."""
    named = {t: g for t, g in asg.assign(**{b: det[b].to_numpy()[asg.det] for b in BOX}).groupby("t")}; seen = []
    for t, g in truth.groupby("t"):
        if t in named:
            m = associate.iou(g[BOX].to_numpy(), named[t][BOX].to_numpy()); hit = m.max(1) > .5
            seen.append(pd.DataFrame(dict(t=t, seg=g.seg.to_numpy()[hit], cow=g.cow.to_numpy()[hit], name=named[t].cow.to_numpy()[m.argmax(1)[hit]])))
    s = pd.concat(seen).sort_values(["seg", "cow", "t"]); last = s.groupby(["seg", "cow"])[["t", "name"]].shift()
    return int(((s.t - last.t <= 60) & (last.name != s["name"])).sum())


def naming(fold):
    """Identity F1 on one fold's practice hours, for the 32 settings on offer, the steps that lead up to them and a wider grid."""
    from cowcam.crops import label_boxes
    from cowcam.stages import WH, detect, infer_net, plan
    from cowcam.truth import dev
    _, train, val, _ = plan(fold); det, (I, _, _) = detect(PROFILE, train, val), infer_net(PROFILE, train, train, val); times, seg = final.clock(PROFILE, val)
    truth = label_boxes(dev(fold, "val").query("y > 0"), PROFILE)[["t", "cow", *BOX]]; truth["seg"] = truth.t.map(dict(zip(times, seg)))
    run = lambda kw: associate.run(det, I, times, seg, WH=WH[PROFILE], **kw)
    def f1(a): r, p = final.match(a, det, truth); return 2 * r * p / (r + p)
    steps = {n: likeliest(det, I, USUAL["conf"]) if kw is None else run(kw) for n, kw in STEPS.items()}
    return dict(offered=[f1(run(kw)) for kw in final.ASSOC], wider=[f1(run(kw)) for kw in WIDER], steps={n: (f1(a), switches(a, det, truth)) for n, a in steps.items()})


def offsets(fold):
    """What the additive offset per behaviour does: for single frames (plain, with it), and for the fold's chosen model (with it, without)."""
    import joblib
    from cowcam.stages import plan
    from cowcam.truth import dev
    _, train, val, _ = plan(fold); M = joblib.load(RUNS / f"final/fold_{fold}/model.joblib"); m = M["model"]; assoc = json.loads((RUNS / f"final/fold_{fold}/selection.json").read_text())["assoc"]; seen = final.outputs(fold); prior = dict.fromkeys([*train, val]); Y = pd.concat([dev(fold, "train"), dev(fold, "val")])
    kt, Xt, cols = final.build(seen, PROFILE, train, assoc, prior); kv, Xv, _ = final.build(seen, PROFILE, [val], assoc, prior); yt, use = final.rows_for_training(kt, Y); yv, _ = final.rows_for_training(kv, Y)
    at = [cols.index("p_" + n) for n in temporal.BEH]; single = lambda X: np.where(np.isnan(X[:, at]), np.eye(7)[6], X[:, at]); offset, _ = behave.fit_bias(single(Xt)[use], yt[use], kt.chunk.to_numpy()[use])
    score = lambda P, limit=5400: float(behave.macro(yv[yv > 0], behave.decide(kv, P, limit).p.to_numpy()[yv > 0])); out = [score(single(Xv)), score(np.exp(np.log(single(Xv) + 1e-9) + offset))]
    kc, Xc, _ = final.build(final.outputs(fold, ensemble=M["ensemble"]), PROFILE, [val], assoc, prior); assert kc.t.equals(kv.t)      # the chosen model may read four networks
    kv = kc; out.append(score(m.proba(Xc), M["timeout"])); m.bias = np.zeros(7); return *out, score(m.proba(Xc), M["timeout"])


def still_there():
    """Share of cows whose human box overlaps their own box 15 s earlier by less than 0.45, the least the naming filter accepts as the same cow."""
    from cowcam.crops import label_boxes
    from cowcam.truth import grid
    v = label_boxes(grid().query("y > 0"), PROFILE).sort_values(["cow", "t"]); p = v.groupby(["cow", "group", "chunk"])[["t", *BOX]].shift(); v, p = v[v.t - p.t == 15], p[v.t - p.t == 15]
    side = lambda a, b: (np.minimum(v[b], p[b]) - np.maximum(v[a], p[a])).clip(lower=0); area = lambda d: (d.x2 - d.x1) * (d.y2 - d.y1); both = side("x1", "x2") * side("y1", "y2"); lost = both / (area(v) + area(p) - both) < .45
    return dict(all=float(lost.mean()), **{CLASSES[k - 1]: float(x) for k, x in lost.groupby(v.y).mean().items()})


def main():
    saved = {f: json.loads((RUNS / f"final/fold_{f}/selection.json").read_text()) for f in folds()}
    R = pd.concat([pd.DataFrame(s["ranking"]).assign(fold=f) for f, s in saved.items()]); R["guess_minutes"] = R.timeout // 60; R["networks"] = R.ensemble.map({"single": 1, "mean4": 4})
    R[["fold", "model", "networks", "guess_minutes", "macro_f1", "coverage"]].round(6).to_csv(REPORTS / "parameter_search.csv", index=False)
    S = R.set_index(["model", "networks", "guess_minutes", "fold"]).macro_f1.sort_index(); five = lambda *k: dict(mean=float(S.loc[k].mean()), per_fold={int(f): float(v) for f, v in S.loc[k].items()})
    four = {m: five(m, 4, 90)["mean"] - five(m, 1, 90)["mean"] for m in final.MODELS}
    with ProcessPoolExecutor(5) as ex: a, b = ex.map(naming, folds()), ex.map(offsets, folds()); N, O = list(a), dict(zip(folds(), b))
    for f in folds(): assert abs(O[f][0] - S.loc["frame_only", 1, 90, f]) < 1e-9, f"fold {f}: single frames do not match the saved score"
    for f, s in saved.items(): assert abs(O[f][2] - s["chosen"]["macro_f1"]) < 1e-9, f"fold {f}: the chosen model does not match the saved score"
    ladder = {"single frames, silent about cows out of sight": five("frame_only", 1, 0), "plus guesses for up to 90 minutes": five("frame_only", 1, 90),
              "plus an offset per behaviour": dict(mean=float(np.mean([v[1] for v in O.values()])), per_fold={f: v[1] for f, v in O.items()}),
              "boosted trees, no history features": five("lgbm_p3_nolag", 1, 90), "boosted trees, all features": five("lgbm_p3", 1, 90), "plus four networks averaged": five("lgbm_p3", 4, 90)}
    offered, wider = (np.array([n[k] for n in N]) for k in ("offered", "wider")); o, w = offered.mean(0), wider.mean(0)
    for f, row in zip(folds(), offered): assert abs(row.max() - saved[f]["assoc_ranking"][0]["f1"]) < 1e-9, f"fold {f}: the replay does not match the saved choice"
    out = dict(note="practice hours only, averaged over five folds; the ladder uses one fixed setting in every fold; naming replayed after the verdict, which it cannot change",
               tried_per_fold=dict(naming=len(final.ASSOC), behaviour=len(R) // len(saved)), ladder=ladder, chosen_per_fold=dict(mean=float(np.mean([s["chosen"]["macro_f1"] for s in saved.values()])), per_fold={f: s["chosen"]["macro_f1"] for f, s in saved.items()}),
               offsets_in_the_chosen_models=dict(gain=float(np.mean([v[2] - v[3] for v in O.values()])), per_fold={f: v[2] - v[3] for f, v in O.items()}), four_networks_minus_one=four, naming_chosen={f: s["assoc"] for f, s in saved.items()},
               boxes_that_no_longer_overlap_after_15_s=still_there(),
               naming_f1=dict(steps={n: dict(identity_f1=float(np.mean([x["steps"][n][0] for x in N])), name_changes=sum(x["steps"][n][1] for x in N)) for n in STEPS},
                              one_setting_for_all_folds=dict(lowest=float(o.min()), median=float(np.median(o)), highest=float(o.max()), best=final.ASSOC[int(o.argmax())]), best_per_fold=float(offered.max(1).mean()),
                              wider_grid=dict(settings=len(WIDER), highest=float(w.max()), best=WIDER[int(w.argmax())])))
    (REPORTS / "parameter_search.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))


if __name__ == "__main__": main()
