"""What each part of the second attempt was worth on validation hours, and the page that tells its story. LightGBM process; no GPU, no test segment in `steps`."""
from __future__ import annotations
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .common import CLASSES, REPORTS, ROOT, folds
from .v2 import HOME, NAMING, chosen, held_out, pool, table

DESIGN = REPORTS / "v2_design.json"; PAGE = ROOT / "docs/SECOND_ATTEMPT.md"
STEPS = ["The first run's way", "Motion over the last 4 seconds", "Naming cut-offs picked by each fold", "New networks averaged in", "All five tree models averaged", "The recurrent network averaged in"]


def _steps(f):
    """The four held-out segments of one fold, one change at a time. Rows near segment ends are left out throughout."""
    import joblib
    from . import v2time
    mix, naming = chosen(f); usual = v2time.ASSOC; R = []
    def lean(D): u = D["u"]; return dict(k=D["k"][u].reset_index(drop=True), X=D["X"][u], y=D["y"][u], u=np.ones(int(u.sum()), bool), cols=D["cols"])
    def one(D, still=False):
        ch = D["k"].chunk.to_numpy(); X = D["X"][:, [i for i, c in enumerate(D["cols"]) if not (still and c.startswith(("f_", "x_")))]]; P = np.zeros((len(ch), 7))
        for g in np.unique(ch): P[ch == g] = v2time._fit(("lgbm_p3", 0, X[ch != g], D["y"][ch != g], X[ch == g]))
        return P
    A, B, N = lean(table(f, ("first",), usual)), lean(table(f, ("first",), naming)), lean(joblib.load(HOME / f"rows_{f}.joblib")); T = joblib.load(HOME / f"time_{f}.joblib").oof; M = np.load(HOME / f"memory_oof_{f}.npy")
    for n, D, P in zip(STEPS, (A, A, B, N, N, N), (one(A, True), one(A), one(B), one(N), T, pool(T, M))): V = np.mean(list(held_out(D, P).values()), 0); R.append(dict(fold=f, step=n, f1=float(V.mean()), **dict(zip(CLASSES, map(float, V)))))
    return R


def steps(workers=4, log=print):
    with ProcessPoolExecutor(workers) as ex: R = pd.DataFrame(sum(ex.map(_steps, folds()), []))
    g = R.drop(columns="fold").groupby("step", sort=False).mean(); log(g.round(3).to_string()); log(R.pivot(index="step", columns="fold", values="f1").reindex(STEPS).round(3).to_string()); C = {f: json.loads((HOME / f"choice_{f}.json").read_text()) for f in folds()}; tried = pd.DataFrame(sum((z["tried"] for z in C.values()), [])); mixes = tried[tried.naming == "conf 0.25, tau 0.2"].drop_duplicates(["fold", "mix"]).pivot(index="mix", columns="fold", values="f1")
    Q = pictures(workers, log).groupby("networks", sort=False)[["named", "behaviour_f1", "balanced_loss"]].mean()
    DESIGN.write_text(json.dumps(dict(pictures={k: {a: float(b) for a, b in r.items()} for k, r in Q.iterrows()}, note="each fold's four non-test segments, held out in turn; decides nothing after the freeze and is never a result", steps=[dict(step=n, **{k: float(v) for k, v in r.items()}) for n, r in g.iterrows()], by_fold=R[["fold", "step", "f1"]].to_dict("records"), mixes={m: {str(k): float(v) for k, v in r.items()} for m, r in mixes.iterrows()}, chosen={str(f): dict(mix=z["mix"], naming=z["naming"]) for f, z in C.items()}, naming_tried=list(NAMING)), indent=1) + "\n"); return g


def _pictures(a):
    """One segment read by networks that never saw it: share of labelled cows named right and behaviour F1, single pictures, no memory."""
    from .associate import iou
    from .crops import label_boxes
    from .truth import chunks
    from .v2 import KINDS, blend, boxes, tag
    from .v2dev import measure
    w, x = a; V = label_boxes(chunks([x]).query("y>0"), "budget1080"); det = boxes(w, x); at = det.groupby("t").indices; J, K = [], []; B4 = ["x1", "y1", "x2", "y2"]
    for t, ix in V.groupby("t").indices.items():
        if t in at: M = iou(V[B4].to_numpy()[ix], det[B4].to_numpy()[at[t]]); ok = M.max(1) > .5; K += ix[ok].tolist(); J += at[t][M.argmax(1)[ok]].tolist()
    cow, y = V.cow.to_numpy()[K], V.y.to_numpy()[K]; R = []
    for m in [*((k,) for k in KINDS), KINDS]:
        try: I, Bh = blend(w, x, m)
        except FileNotFoundError: continue
        q = measure(I[J], Bh[J], cow, y); R.append(dict(networks=" + ".join(m), learned_from=tag(w), segment=x, named=q["cow"], behaviour_f1=q["f1"], balanced_loss=q["balanced_loss"]))
    return R


def pictures(workers=4, log=print):
    from .v2 import cross, sets
    with ProcessPoolExecutor(workers) as ex: R = pd.DataFrame(sum(ex.map(_pictures, [(w, x) for w in sets()[:10] for x in cross(w)]), []))
    log(R.groupby("networks")[["named", "behaviour_f1", "balanced_loss"]].agg(["mean", "count"]).round(3).to_string()); return R


def _gain(d): return f"{d:+.3f}"
def _ci(q): return f"{q[0]:+.3f} to {q[1]:+.3f}"


def hours():
    """GPU hours of the second attempt: choosing the design, then the networks and readings that were used."""
    from .common import RUNS
    from datetime import datetime
    J = [json.loads(l) for l in (RUNS / "gpu_ledger.jsonl").open()]; J = [j for j in J if j["job"].startswith("v2")]; dev = sum(j["seconds"] for j in J if j["job"].startswith("v2dev")) / 3600; return dev, sum(j["seconds"] for j in J) / 3600 - dev


def write():
    """docs/SECOND_ATTEMPT.md, from saved results only."""
    from .report import NICE
    R = json.loads((REPORTS / "v2_result.json").read_text()); D = json.loads(DESIGN.read_text()) if DESIGN.exists() else None; B, V, C, W, S, Z = (R[k] for k in ("B", "B_v1", "C_camera", "C_camera_v1", "C_sensor", "C_sensor_modern")); g = R["deltas"]; ci = R["B_vs_v1"]["delta_ci"]; cs = R["C_vs_sensor"]["30"]["delta_ci"]; I = R["identity"]
    sure = "The gain is real: its 95% interval stays above zero." if ci[0] > 0 else "The loss is real: its 95% interval stays below zero." if ci[1] < 0 else "The 95% interval includes zero, so the difference could be chance."
    f3 = lambda x: f"{x['macro_f1']:.3f}"; row = lambda n, *v: "| " + " | ".join([n, *v]) + " |"
    L = ["# Second attempt", "", f"**The official level stays Silver.** This attempt was designed after the first run's test scores were known, so it is exploratory and cannot change the level.", "",
         f"It scores **{f3(B)}** on all 16 cows, against {f3(V)} for the first run: {_gain(g['B_vs_v1'])}, 95% interval {_ci(ci)}. {sure} Gold starts above 0.737." + (f" As a first attempt it would have reached {R['level_if_it_had_been_first']}." if R["level_if_it_had_been_first"] != "Silver" else ""), "",
         "| | First run | Second attempt | Collar |", "|---|---|---|---|", row("All 16 cows", f3(V), f"**{f3(B)}**", "not measurable, ten tags"), row("Same ten cows and moments", f3(W), f"**{f3(C)}**", f"{f3(S)} ({f3(Z)} with newer scikit-learn)"), row("Difference to the collar", f"{W['macro_f1'] - S['macro_f1']:+.3f}", f"{g['C_vs_sensor']:+.3f} ({_ci(cs)})", ""), "",
         "## Behaviour by behaviour", "", "| Behaviour | First run, 16 cows | Second attempt, 16 cows | Second attempt, ten cows | Collar, ten cows |", "|---|---|---|---|---|", *[row(NICE[c], *(f"{q['class_f1'][c]:.3f}" for q in (V, B, C, S))) for c in CLASSES], "",
         "| Fold | First run | Second attempt | Second attempt, ten cows | Collar |", "|---|---|---|---|---|", *[row(str(f), *(f"{q['folds'][f if f in q['folds'] else str(f)]['macro_f1']:.3f}" for q in (V, B, C, S))) for f in map(str, range(1, 6))], "",
         f"It found {I['detection_recall']:.1%} of visible cows and named {I['id_accuracy_given_match']:.1%} of those correctly. {R['sources'].get('inferred', 0):.0%} of answers are guesses for a cow not identified at that moment.", ""]
    if (Z := R.get("minutes_per_cow")):
        O = pd.read_csv(REPORTS / "farmer_minutes.csv"); O = O[O.sensor_min.notna()].groupby("activity").camera_abs_err.mean()
        L += ["## The farmer's question: minutes per cow", "", "Average error per cow over about 20 hours, the ten cows with collars.", "", "| Activity | Human count, min | First run off by | Second attempt off by | Collar off by |", "|---|---|---|---|---|", *[row(a.capitalize(), f"{Z[a]['human']:.0f}", f"{O[a]:.1f}", f"{Z[a]['camera_error']:.1f}", f"{Z[a]['collar_error']:.1f}") for a in ("feeding", "drinking", "lying", "walking")], ""]
    if D:
        q = D["steps"]; L += ["## What each change was worth", "", "Measured on non-test hours: each fold's four non-test segments, held out in turn. These numbers guided the design, so they are slightly flattering.", "", "| Added, one after another | Score | Change |", "|---|---|---|", *[row(z["step"], f"{z['f1']:.3f}", "" if i == 0 else _gain(z["f1"] - q[i - 1]["f1"])) for i, z in enumerate(q)], ""]
    if D:
        N = {"first": "The first run's networks, averaged", "vit": "New transformer", "days": "New ConvNeXt"}; n = lambda k: "All of them averaged" if " + " in k else N[k]
        L += ["## What the networks see in a single picture", "", "Every non-test reading, 20 in all, by networks that never saw the segment. No memory, no other pictures.", "", "| Networks | Cows named right | Behaviour score |", "|---|---|---|", *[row(n(k), f"{q['named']:.1%}", f"{q['behaviour_f1']:.3f}") for k, q in D["pictures"].items()], "",
              "Each fold picked its own mix and naming cut-offs by one rule, on its own non-test hours. (conf: how sure the detector must be before a box may be named; tau: how sure the name must be.) " + "; ".join(f"fold {f} {c['mix'].replace('first', 'first run').replace('vit', 'transformer').replace('days', 'ConvNeXt')}, {c['naming']}" for f, c in D["chosen"].items()).replace("fold 1", "Fold 1", 1) + ".", ""]
    from .v2 import FROZEN
    z = json.loads(FROZEN.read_text()); h = z["rehearsal"][0]; dev, use = hours()
    L += ["## How it was kept honest", "", f"- Rules written down first ([`PROTOCOL.md`](../PROTOCOL.md), amendment 1), then code, choices and every weight file frozen at {z['frozen_at']} (`configs/frozen_v2.json`, {z['hash'][:12]}), then one blind pass.",
          f"- Behind the blindfold only the camera's pictures and that fold's own models can be opened. Proof: {h['blindfold'].split(';')[0]}, none of them unlisted.", f"- The blind pass was rehearsed on a segment the fold may learn from. It read {h['boxes'][0]:,} boxes exactly as the training side had.", "- `python scripts/independent_score.py v2` recomputes the scores from the raw labels without any `cowcam` code.",
          "- **Still optimistic:** the design was judged on hours that are test hours in some other fold, and it was built knowing where the first run lost points. Only newly labelled footage can give a clean number.", "", "## What it used", "", f"{dev + use:.1f} hours of GPU time: {dev:.1f} to choose the design, {use:.1f} for the networks, readings, rehearsal and test. Twelve more days from the same camera. No cloud.", "",
          "## Run it again", "", "```bash", "for s in train outputs tables trees memory thresholds; do .venv/bin/python -m cowcam.v2 $s; done", ".venv/bin/python -m cowcam.v2 rehearse 1 && .venv/bin/python -m cowcam.v2 freeze", ".venv/bin/python -m cowcam.v2 predict && .venv/bin/python -m cowcam.v2 evaluate", "```", "", "Each step runs in its own process, because PyTorch and LightGBM cannot share one. All steps resume where they stopped.", ""]
    PAGE.write_text("\n".join(L) + "\n"); return PAGE


if __name__ == "__main__":
    import sys
    from cowcam import v2report as r
    r.steps() if sys.argv[1:] == ["steps"] else print(r.write())
