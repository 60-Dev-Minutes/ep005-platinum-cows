"""docs/EXPERIMENTS.md: every idea tried, why, what happened and what was decided. Numbers come from saved results where they exist;
early fold-1 design figures are quoted from RUN_LOG.md, where they were written down at the time."""
from __future__ import annotations
import json
import numpy as np
from .common import CLASSES, REPORTS, ROOT, RUNS, sha

F = ROOT / "docs/EXPERIMENTS.md"


def hours():
    """GPU hours by kind of job, with the pause removed."""
    from .extra import gpu_hours
    g = RUNS / "gpu_ledger.jsonl"
    if not g.exists(): return {}
    kinds = dict(dev_fold="First detector trials", budget_fold="Training the 15 detectors and 15 networks", predict_budget1080="Blind test predictions", native_="Full-resolution control", predict_="Picture stress tests", dev_burst="Motion trial", shortcut="Hardware shortcut test", compare="Design comparisons", bench="Speed"); T = {}
    for l in g.open(): r = json.loads(l); k = next((v for p, v in kinds.items() if r["job"].startswith(p)), "Other"); T[k] = T.get(k, 0) + r["seconds"] / 3600
    T["Training the 15 detectors and 15 networks"] = T.get("Training the 15 detectors and 15 networks", 0) - gpu_hours()[1]; return T


def write():
    j = lambda n: json.loads((REPORTS / n).read_text()) if (REPORTS / n).exists() else None; m, v, c, z, nat, st, pil, sc, cal = (j(n) for n in ("metrics.json", "v2_development.json", "comparisons.json", "../configs/frozen.json", "native_control.json", "stress.json", "pilot.json", "shortcut_test.json", "calibration.json")); d8 = lambda n: f"`{n}` {sha(REPORTS / n)[:8]}"
    A, B = [], []; add = lambda L, *r: L.append("| " + " | ".join(r) + " |")
    log = "`RUN_LOG.md`"
    add(A, "Reproduce the paper first", "A comparison means nothing if the ruler is wrong", "Single view 0.554 and collar 0.737, equal to Table 3. A newer scikit-learn lifts the collar to 0.758", "Kept 0.737 as the comparator and always show 0.758 beside it", "`reproduction.json`" if j("reproduction.json") else log)
    add(A, "Cross-fit the detector", "A detector looks better on hours it was trained on", "Recall 99.3% on its own hours, 90.5% on new ones", "**Kept.** The behaviour model learns from realistic misses", log)
    add(A, "Longer network training, 128k crops", "More training might name cows better", "Too slow for 15 networks", "**Dropped to 80k.** The 128k network was used only for exploration", log)
    add(A, "Guess the cow from her favourite place", "Cows are creatures of habit", "Naming fell from 0.824 to 0.734", "**Rejected.** Weight fixed at zero", log)
    add(A, "Remember recent frames", "One still cannot show walking", "About 0.024 better than single frames on fold 1", "**Kept**", log)
    add(A, "Answer for cows out of sight", "Half of all lying is hidden", "About 0.05 better on fold 1", "**Kept,** marked as inferred, with a time limit", log)
    add(A, "Average four networks", "Independent errors cancel", "0.656 to 0.676 on fold 1", "**Offered** as an option; four of five folds chose it", log)
    if v:
        q, t, h = v.get("motion"), v.get("training_footage"), v.get("self_labels")
        if q: w, k = q["class_f1"]["walking"], q["class_f1"]["licking"]; add(B, "Motion in the 4 seconds before a decision", "Movement separates walking from standing", f"{q['v1']:.3f} to {q['with_motion']:.3f}. Walking {w[0]:.2f} to {w[1]:.2f}, licking {k[0]:.2f} to {k[1]:.2f}", "Real but small. Worth adding to a second version, not enough alone", d8("v2_development.json"))
        if t: add(B, "More training footage", "Three segments instead of two", f"Naming {t['two segments']['identity']:.3f} to {t['three segments']['identity']:.3f}, behaviour {t['two segments']['behaviour_f1']:.3f} to {t['three segments']['behaviour_f1']:.3f}", "**The clearest lead**", d8("v2_development.json"))
        if h: add(B, "Labels the model makes for itself", "Fourteen more days exist, unlabelled", f"Right {h['single_frame']['right']:.0%} of the time on the {h['single_frame']['cows_covered']:.0%} of cows it is surest about; following cows between frames made them worse", "Recommended next experiment. Not trained", d8("v2_development.json"))
    if c:
        s = d8("comparisons.json")
        if (i := c.get("identity")): add(B, "A gallery of example views per cow", "Might handle new poses better than a trained head", f"Sightings named right: head {i['head']['single_picture']:.1%}, gallery {i['gallery']['single_picture']:.1%}, both {i['both']['single_picture']:.1%}", "Head confirmed", s)
        if (i := c.get("features")): add(B, "Generic image features with a light classifier", "Would save all the network training", f"Names {i['generic']['identity']:.0%} of cows against {i['fine_tuned']['identity']:.0%}; behaviour {i['generic']['behaviour_f1']:.3f} against {i['fine_tuned']['behaviour_f1']:.3f}", "Training on these cows is essential", s)
        if (i := c.get("time")): M, x = i["models"], i["trees_with_one_setting_for_all_folds"]; add(B, "Other ways to use time", "A transition model or a small recurrent network over 120 s", f"Single frames {M['single frames']['macro_f1']:.3f}, transition model {M['transition model']['macro_f1']:.3f}, recurrent network {M['GRU']['macro_f1']:.3f}, trees {x['lowest']:.3f} to {x['highest']:.3f} with one setting for all folds", "Trees kept; the lead is only 0.01 to 0.02. One recurrent design was tried, untuned", s)
        if (i := c.get("rate")): b = i["no history between decisions"]["macro_f1"]; hi = [k for k, x in i.items() if x["macro_f1"] - b > .003]; lo = [k for k, x in i.items() if k not in hi and x["macro_f1"] != b]; add(B, "How often to look before deciding", "Fewer frames would be cheaper", "; ".join(f"{k} {x['macro_f1']:.3f}" for k, x in i.items()), f"A small gain at {' and '.join(hi) or 'no rate'}; none at {' or '.join(lo) or 'any other'}", s)
    if pil: p = pil; add(B, "Dense pilot, one hour of fold 4", "Does a steady 1 s feed help?", "; ".join(f"{n} {p[n]['macro_f1']:.3f}" for n in p if isinstance(p[n], dict) and "macro_f1" in p[n]), f"A direction only: {p['walking_bouts_in_test_window']} walking bouts. This one uses a test hour, after the verdict", d8("pilot.json"))
    if nat: add(B, "Full-resolution pictures", "Is the cheap picture the limit?", f"Naming {nat['native']['id_accuracy']:.3f} against {nat['budget1080']['id_accuracy']:.3f}", "No. Budget pictures are enough. Test cow-times, after the verdict", d8("native_control.json"))
    H = hours(); sel = []
    for f in range(1, 6):
        q = RUNS / f"final/fold_{f}/selection.json"
        if q.exists(): r = json.loads(q.read_text()); b = r["chosen"]; sel.append(f"| {f} | {b['model']} | {'four networks' if b['ensemble'] == 'mean4' else 'one network'} | {b['timeout'] // 60} min | {b['macro_f1']:.3f} | {m['B_all16']['folds'][str(f)]['macro_f1']:.3f} | {z['selections'][str(f)][:12]} |")
    L = ["# Experiment ledger", "", "Every idea tried, including the ones that failed. Scores are macro F1 unless stated. Nothing here was tuned on test hours.", "",
         "## Before the freeze (fold 1 only)", "", "| Idea | Why | What happened | Decision | Source |", "|---|---|---|---|---|", *A, "", f"## The frozen run (recipe {z['hash'][:12]})" if z else "", "", "Each fold tried 32 naming settings and 128 behaviour settings on its own validation hours, by one automatic rule. The test hours were then scored once.", "",
         "| Fold | Behaviour model | Pictures read by | Longest guess | Validation | Test | Selection hash |", "|---|---|---|---|---|---|---|", *sel, "", "Validation scores are flattering because the setting was picked on them. The test column is the result.", "",
         "## After the verdict (cannot change it)", "", "Validation hours over five folds unless stated.", "", "| Idea | Why | What happened | Reading | Source and hash |", "|---|---|---|---|---|", *B, "",
         "Picture stress tests, calibration, speed and the hardware shortcut test are in [`reports/VERDICT.md`](../reports/VERDICT.md).", ""]
    if H: L += ["## GPU time", "", "| Work | Hours |", "|---|---|", *[f"| {k} | {x:.1f} |" for k, x in sorted(H.items(), key=lambda q: -q[1]) if x >= .05], f"| **Total** (budget 24) | **{sum(H.values()):.1f}** |", ""]
    F.write_text("\n".join(L)); return F


if __name__ == "__main__": print(write())
