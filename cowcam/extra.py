"""Summarises post-verdict analyses into reports/extra.md (appended to VERDICT.md). All exploratory or diagnostic."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .common import REPORTS, RUNS, folds
from .stress import STRESS


def write():
    L = ["## After the verdict (exploratory and diagnostic; none of this can change the tier)", ""]
    j = lambda n: json.loads((REPORTS / n).read_text()) if (REPORTS / n).exists() else None
    if (d := j("diagnostics.json")):
        L += ["**Where errors come from.** Oracle inputs on test segments; single frames; hidden cows count as no answer:",
              f"human boxes and identities {d['p_known']:.3f}; detector boxes with identities copied from humans {d['p_matched']:.3f}; full single-frame pipeline {d['p_frame']:.3f}.", ""]
    if (n := j("native_control.json")):
        a, b = n["budget1080"], n["native"]
        L += [f"**Native control.** Identical test cow-times, human boxes: identity {b['id_accuracy']:.3f} native against {a['id_accuracy']:.3f} budget; behaviour macro F1 {b['behaviour_macro_f1_visible']:.3f} against {a['behaviour_macro_f1_visible']:.3f} (visible cows, classification stage only).", ""]
    rows = []
    from .evaluate import roster, camera, score_frame
    for p in ["budget1080", *STRESS]:
        P = camera(p)
        if len(P) and sorted(P.fold.unique()) == [1, 2, 3, 4, 5]:
            T = roster(P); rows.append((p, score_frame(T, "cam")["macro_f1"], float((T.cam > 0).mean())))
    if len(rows) > 1:
        L += ["**Zero-shot stress tests.** Budget-trained models, no retraining, identical test timestamps, all 16 cows:", "", "| Input | Macro F1 | Coverage |", "|---|---|---|", *[f"| {p} | {f:.3f} | {c:.1%} |" for p, f, c in rows], ""]
    if (p := j("pilot.json")):
        a, b = p["15 s inputs"], p["plus 1 s history"]
        L += [f"**Dense pilot.** Fold 4 only, {p['rows']['test']:,} test cow-times between 12:00 and 13:12, {p['walking_bouts_in_test_window']} walking bouts. 15 s inputs: {a['macro_f1']:.3f} (walking {a['f1']['walking']:.3f}); plus 1 s history: {b['macro_f1']:.3f} (walking {b['f1']['walking']:.3f}). Too small to claim more than a direction.", ""]
    g = RUNS / "gpu_ledger.jsonl"
    if g.exists():
        L += [f"**Compute.** {sum(json.loads(l)['seconds'] for l in g.open())/3600:.1f} accelerator-hours logged (Apple M4 Max GPU via MPS), on top of CPU-only stages.", ""]
    (REPORTS / "extra.md").write_text("\n".join(L) + "\n")
