"""Summarises post-verdict analyses into reports/extra.md (appended to VERDICT.md). All exploratory or diagnostic."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .common import REPORTS, RUNS, folds
from .stress import STRESS

PLAIN = {"budget1080": "Budget camera, 1080p (the official run)", "s720": "720p", "s480": "480p", "s360": "360p", "jpeg30": "Heavier compression (JPEG 30)", "blur": "Soft focus", "noise": "Sensor noise", "lowlight": "Low light, about a quarter of the brightness", "obstruct": "Dirty lens, 15% covered"}


def gpu_hours():
    """Hours on the GPU ledger, and the part of them when the run was paused with its clock still running (one network was suspended)."""
    g = RUNS / "gpu_ledger.jsonl"; t = sum(json.loads(l)["seconds"] for l in g.open()) if g.exists() else 0; n = [json.loads(p.read_text())["seconds"] for p in (RUNS / "net").glob("*/meta.json")]
    idle = sum(x - np.median(n) for x in n if x > 3 * np.median(n)) if n else 0; return t / 3600, idle / 3600


def second_hours():
    """The part of the GPU ledger that went into the second attempt."""
    g = RUNS / "gpu_ledger.jsonl"; return sum(r["seconds"] for r in map(json.loads, g.open()) if r["job"].startswith("v2")) / 3600 if g.exists() else 0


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
        q = (j("picture_quality.json") or {}).get("profiles"); more = lambda p: f" {q[p]['cow_px']:.0f} | {q[p]['ssim']:.2f} |" if q else ""
        L += ["**Zero-shot stress tests.** Budget-trained models, no retraining, identical test timestamps, all 16 cows:", "", "| Input | Macro F1 | Coverage |" + (" Cow, pixels | Likeness |" if q else ""), "|---|---|---|" + ("---|---|" if q else ""), *[f"| {PLAIN[p]} | {f:.3f} | {c:.1%} |" + more(p) for p, f, c in rows], ""]
        if q: L += ["Likeness is structural similarity to the clean 1080p picture inside the pen, 1.00 being identical. It does not predict the score well: the dirty lens keeps most of the picture but hides one busy corner. Retraining on worse pictures was not tried.", ""]
    if (p := j("pilot.json")):
        a, b = p["15 s inputs"], p["plus 1 s history"]
        L += [f"**Dense pilot.** Fold 4 only, {p['rows']['test']:,} test cow-times between 12:00 and 13:12, {p['walking_bouts_in_test_window']} walking bouts. " + "; ".join(f"{n} {q['macro_f1']:.3f} (walking {q['f1']['walking']:.3f})" for n, q in p.items() if isinstance(q, dict) and "f1" in q) + ". " + ("No cow licked in that window, so licking counts as zero in every average. " if not a["support"]["licking"] else "") + "Too small to claim more than a direction.", ""]
    if (c := j("comparisons.json")) and all(k in c for k in ("identity", "features", "time")):
        i, f, t, x = c["identity"], c["features"], c["time"]["models"], c["time"]["trees_with_one_setting_for_all_folds"]; g = lambda n: f"{t[n]['macro_f1']:.3f}"
        L += ["**Other designs,** validation hours, five folds, settings fitted on training hours. None beat the one used:", "", "| Choice | Used | Tried instead |", "|---|---|---|",
              f"| Naming a cow in one picture | trained identity head, {i['head']['single_picture']:.1%} right | gallery of example views per cow {i['gallery']['single_picture']:.1%}; both together {i['both']['single_picture']:.1%} |",
              f"| What the pictures are read by | network trained on these cows: names {f['fine_tuned']['identity']:.0%}, behaviour {f['fine_tuned']['behaviour_f1']:.3f} | generic image features with a light classifier: {f['generic']['identity']:.0%}, {f['generic']['behaviour_f1']:.3f} |",
              f"| Memory over time | boosted trees, {x['lowest']:.3f} to {x['highest']:.3f} with one setting for all folds | single frames {g('single frames')}; transition model {g('transition model')}; small recurrent network over 120 s {g('GRU')} |", "",
              f"The trees lead by only 0.01 to 0.02. With settings chosen per fold on these same hours they reach {g('boosted trees (official)')}, which flatters them. Averaging them with the recurrent network gives {g('trees and GRU averaged')}. Only one recurrent design was tried.", ""]
    if c and (r := c.get("rate")):
        L += ["**How often to look before deciding,** validation hours, five folds, two seeds, history from the same camera's 1 Hz archive:", "", "| Frames before each decision | Macro F1 | Walking | Licking |", "|---|---|---|---|", *[f"| {n[0].upper() + n[1:]} | {v['macro_f1']:.3f} | {v['class_f1']['walking']:.2f} | {v['class_f1']['licking']:.2f} |" for n, v in r.items()], ""]
    if (v := j("speed.json")):
        L += [f"**Speed.** {v['detect_ms'] + v['name_and_behaviour_ms']:.0f} ms per frame at the median, {v['p95_total_ms']:.0f} ms at the 95th percentile, for about {v['boxes_per_frame']:.0f} boxes, against one frame every 15 seconds. {v['weights_mb']:.0f} MB of weights, {v['gpu_memory_gb']:.1f} GB of GPU memory. Measured on an Apple M4 Max while other jobs ran, not on a farm device.", ""]
    t, idle = gpu_hours(); s = second_hours()
    if t: L += [f"**Compute.** {t - idle:.1f} accelerator-hours used of a 24-hour budget" + (f": {t - idle - s:.1f} for this result and the checks on it, {s:.1f} for the second attempt" if s else "") + (f" (the ledger shows {t:.1f}; {idle:.1f} h of that is a pause with the clock still running)" if idle > .1 else "") + ". Apple M4 Max GPU, no cloud.", ""]
    (REPORTS / "extra.md").write_text("\n".join(L) + "\n")
