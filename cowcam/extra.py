"""Summarises post-verdict analyses into reports/extra.md (appended to VERDICT.md). All exploratory or diagnostic."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .common import REPORTS, RUNS, folds
from .stress import STRESS

PLAIN = {"budget1080": "Budget camera, 1080p (the official run)", "s720": "720p", "s480": "480p", "s360": "360p", "jpeg30": "Heavier compression (JPEG 30)", "blur": "Soft focus", "noise": "Sensor noise", "lowlight": "Low light, about a third of the brightness", "obstruct": "Dirty lens, 15% covered"}


def gpu_hours():
    """Hours on the GPU ledger, and the part of them when the run was paused with its clock still running (one network was suspended)."""
    g = RUNS / "gpu_ledger.jsonl"; t = sum(json.loads(l)["seconds"] for l in g.open()) if g.exists() else 0; n = [json.loads(p.read_text())["seconds"] for p in (RUNS / "net").glob("*/meta.json")]
    idle = sum(x - np.median(n) for x in n if x > 3 * np.median(n)) if n else 0; return t / 3600, idle / 3600


def write():
    L = ["## After the verdict (exploratory and diagnostic; none of this can change the tier)", ""]
    j = lambda n: json.loads((REPORTS / n).read_text()) if (REPORTS / n).exists() else None
    if (d := j("diagnostics.json")):
        L += ["**Where errors come from.** Oracle inputs on test segments; single frames; hidden cows count as no answer:",
              f"human boxes and identities {d['p_known']:.3f}; detector boxes with identities copied from humans {d['p_matched']:.3f}; full single-frame pipeline {d['p_frame']:.3f}.", ""]
    if (n := j("native_control.json")):
        a, b = n["budget1080"], n["native"]
        L += [f"**Native control.** Identical test cow-times, human boxes: identity {b['id_accuracy']:.3f} native against {a['id_accuracy']:.3f} budget; behaviour macro F1 {b['behaviour_macro_f1_visible']:.3f} against {a['behaviour_macro_f1_visible']:.3f} (visible cows, classification stage only).", ""]
    if (b := j("baselines.json")):
        L += [f"**Simple rivals,** same cow-times, all 16 cows. Always answering lying: {b['always_lying']['macro_f1']:.3f}. Guessing from where the cow stands: {b['place_only']['macro_f1']:.3f}. The network on single frames, no memory: {b['single_frame']['macro_f1']:.3f}.", ""]
    if (c := j("calibration.json")):
        o, i = c["observed"], c["inferred"]; L += [f"**Stated confidence.** When the camera has identified the cow it claims {o['mean_confidence']:.0%} and is right {o['accuracy']:.0%} of the time. When it guesses for a cow out of sight it claims {i['mean_confidence']:.0%} and is right {i['accuracy']:.0%}.", ""]
    if (s := j("shortcut_test.json")):
        n, q, o = s["natural_control"], s["cue_removal"], s["local_occlusion"]
        L += [f"**Does it recognise the cow or her hardware?** Validation hours, {s['n']:,} crops. Cows wearing research sensors are named correctly {n['sensor_cows']:.0%} of the time, cows without them {n['bare_cows']:.0%}. With ear tags painted out: {q['ear tags painted out']:.0%}, against {q['as seen']:.0%} as seen. Without colour: {q['no colour']:.0%}. With fine detail blurred: {q['fine detail blurred']:.0%}. Hiding a sixteenth of the cow at the most damaging place: {o['most_damaging_place']:.0%}.",
              f"So it does not depend on the sensors or the tags. A small hardware cue cannot be ruled out, though: when it is wrong, it picks a cow with the same equipment {s['confusions']['within_same_group']:.0%} of the time, where chance would give {s['confusions']['expected_if_hardware_is_irrelevant']:.0%}.", ""]
    rows = []
    from .evaluate import roster, camera, score_frame
    for p in ["budget1080", *STRESS]:
        P = camera(p)
        if len(P) and sorted(P.fold.unique()) == [1, 2, 3, 4, 5]:
            T = roster(P); rows.append((p, score_frame(T, "cam")["macro_f1"], float((T.cam > 0).mean())))
    (REPORTS / "stress.json").write_text(json.dumps({p: dict(macro_f1=f, coverage=c) for p, f, c in rows}, indent=1) + "\n")
    if len(rows) > 1:
        L += ["**Zero-shot stress tests.** Budget-trained models, no retraining, identical test timestamps, all 16 cows:", "", "| Input | Macro F1 | Coverage |", "|---|---|---|", *[f"| {PLAIN[p]} | {f:.3f} | {c:.1%} |" for p, f, c in rows], ""]
    if (p := j("pilot.json")):
        a, b = p["15 s inputs"], p["plus 1 s history"]
        L += [f"**Dense pilot.** Fold 4 only, {p['rows']['test']:,} test cow-times between 12:00 and 13:12, {p['walking_bouts_in_test_window']} walking bouts. 15 s inputs: {a['macro_f1']:.3f} (walking {a['f1']['walking']:.3f}); plus 1 s history: {b['macro_f1']:.3f} (walking {b['f1']['walking']:.3f}). " + ("No cow licked in that window, so licking counts as zero in both averages. " if not a["support"]["licking"] else "") + "Too small to claim more than a direction.", ""]
    if (v := j("speed.json")):
        L += [f"**Speed.** {v['detect_ms'] + v['name_and_behaviour_ms']:.0f} ms per frame at the median, {v['p95_total_ms']:.0f} ms at the 95th percentile, for about {v['boxes_per_frame']:.0f} boxes, against one frame every 15 seconds. {v['weights_mb']:.0f} MB of weights, {v['gpu_memory_gb']:.1f} GB of GPU memory. Measured on an Apple M4 Max while other jobs ran, not on a farm device.", ""]
    t, idle = gpu_hours()
    if t: L += [f"**Compute.** {t - idle:.1f} accelerator-hours used of a 24-hour budget" + (f" (the ledger shows {t:.1f}; {idle:.1f} h of that is a pause with the clock still running)" if idle > .1 else "") + ". Apple M4 Max GPU, no cloud.", ""]
    (REPORTS / "extra.md").write_text("\n".join(L) + "\n")
