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
    kinds = dict(dev_fold="First detector trials", budget_fold="Training the 15 detectors and 15 networks", predict_budget1080="Blind test predictions", native_="Full-resolution control", predict_="Picture stress tests", dev_burst="Motion trial", shortcut="Hardware shortcut test", compare="Design comparisons", bench="Speed", v2dev="Second attempt: choosing the design", v2_="Second attempt: networks and readings"); T = {}
    for l in g.open(): r = json.loads(l); k = next((v for p, v in kinds.items() if r["job"].startswith(p)), "Other"); T[k] = T.get(k, 0) + r["seconds"] / 3600
    T["Training the 15 detectors and 15 networks"] = T.get("Training the 15 detectors and 15 networks", 0) - gpu_hours()[1]; return T


def second(j, d8):
    """Every idea tried for the second attempt. All on hours that are not the fold's test hours."""
    o, n, e, D, r, stop = (j(k) for k in ("v2_ideas.json", "v2_networks.json", "v2_end_to_end.json", "v2_design.json", "v2_result.json", "v2_stopped.json"))
    if not o: return []
    L = []; add = lambda *q: L.append("| " + " | ".join(q) + " |"); N = {q["net"]: q for q in n["rows"] if q["fold"] == 1}; E = {q["net"]: q["f1"] for q in e["rows"] if q["fold"] == 1}; one = lambda k: f"naming {N[k]['cow']:.3f}, behaviour {N[k]['f1']:.3f}, end to end {E[k]:.3f}"; I = "v2_ideas.json"
    A = o["networks_averaged"]; K = o["two_looks"]; M = {q["mix"]: q for q in o["mixes_single_picture"]}; T = o["tree_changes"]; S = o["recurrent_network_share"]; V = o["recurrent_network_variants"]; W = o["several_looks"]; H = o["threshold_strength"]; P = o["carry_previous_answer"]; X = o["why_cows_go_missing_for_under_a_minute"]; B = o["remember_lost_boxes_when_naming"]; Q = o["what_perfect_answers_would_add"]; look = lambda net, names, beh: next(q for q in K if q["net"] == net and q["names"] == names and q["behaviour"] == beh)
    add("Learn from every labelled second", "People labelled behaviour once a second; the first run used one second in fifteen", f"First run's network: {one('v1')}. Every second: {one('every_second')}", "Better at behaviour, worse at names. Kept together with the next idea", d8("v2_networks.json"))
    add("Learn from unlabelled days too", "Other days bring other light and other poses", f"With three more days: {one('with_days')}", "**Kept,** with twelve days", d8("v2_networks.json"))
    a, b, c, d = look("with_days", "motion, as trained", "as trained"), look("with_days", "still, tight", "bright"), look("transformer", "motion, as trained", "as trained"), look("transformer", "still, tight", "bright")
    add("A small vision transformer", "A different kind of network makes different mistakes", f"Alone: naming {c['cow']:.3f}, behaviour {c['f1']:.3f}. Averaged with the first run's four: behaviour {M['first']['f1']:.3f} to {M['first + vit']['f1']:.3f}", "Tried" if D and "first + vit" not in D["mixes"] else "**Kept** as an option, but it added almost nothing once trained in full (last row)" if stop and not r else "**Offered** to every fold as one of the mixes", d8(I))
    add("Two looks at each box", "Motion and neighbours say nothing about a coat", f"Naming from a tight still crop: {a['cow']:.3f} to {b['cow']:.3f}, transformer {c['cow']:.3f} to {d['cow']:.3f}", "**Kept**", d8(I))
    add("Average several crops of each box", "Small shifts should cancel", f"Five crops: naming {o['crops'][-1]['cow']:.3f}, behaviour {o['crops'][-1]['f1']:.3f}, against {o['crops'][0]['cow']:.3f} and {o['crops'][0]['f1']:.3f}", "Not worth five times the work", d8(I))
    add("Average looks from 1, 2 and 4 s earlier", "One picture can be unlucky", f"Naming {W[0]['cow']:.3f} to {W[3]['cow']:.3f}, behaviour {W[0]['f1']:.3f} to {W[3]['f1']:.3f}", "Dropped", d8(I))
    add("More networks per reading", "Independent errors cancel", f"One network trained on two segments {A['one_pair']:.3f}, three of them {A['three_pairs']:.3f}, one trained on three segments {A['triple']:.3f}, all four {A['all_four']:.3f}", "**All kept**", d8(I))
    add("Give names more freely", f"Of {X['All']:,} cow-times lost for under a minute, {X['box under 0.4 confidence'] / X['All']:.0%} had a box the first run ignored", *(("Nine settings judged in every fold", "**Each fold picks its own** by the same rule") if D else ("Nine settings were ready", "Each fold was to pick its own. Stopped first")), d8("v2_design.json") if D else d8(I))
    add("Remember a box that vanishes for a few frames", "Boxes flicker", f"Naming {B['keep 1 (used)']:.4f} to {B['keep 4']:.4f}", "Dropped", d8(I))
    add("A small recurrent network beside the trees", "It can learn its own memory", f"Held-out {S['0.0']['held out']:.3f} to {S['0.5']['held out']:.3f}, better in all five folds; validation {S['0.0']['all four']:.3f} to {S['0.5']['all four']:.3f}", "**Kept,** equal weight", d8(I))
    U = o["two_models_combined"]["shares"]; add("Average the two models' log-probabilities instead of their probabilities", "Class thresholds work on that scale", f"Held-out, four segments in every fold: trees alone {U['0.0']['geometric']:.3f}, probabilities {U['0.5']['arithmetic']:.3f}, log-probabilities {U['0.5']['geometric']:.3f}; better on {o['two_models_combined']['geometric_half_minus_arithmetic_half']['better_in']}", "**Kept**", d8(I))
    add("Let it look at the other cows", "Cows eat and lie down together", f"Held-out {V['as is']['oof with trees']:.4f} to {V['looks at the herd']['oof with trees']:.4f}", "Dropped", d8(I))
    add("Softer labels near changes; predicting the last 15 s as well", "Labels are uncertain where behaviour changes", f"Held-out {V['as is']['oof with trees']:.4f} to {V['labels within 1 s']['oof with trees']:.4f} and {V['also predicts the last 15 s']['oof with trees']:.4f}", "Dropped", d8(I))
    z = {k: q["oof"] for k, q in T.items()}; add("Nine small changes to the trees", "Smoother, slower, fewer features, other weights", f"Held-out {z['as now']:.4f}; the nine range from {min(v for k, v in z.items() if k != 'as now'):.4f} to {max(z.values()):.4f}", "Dropped. The differences are within noise", d8(I))
    add("Carry the last answer forward", "Behaviour changes slowly", f"Held-out {P['0.00']['held_out']:.4f} to {P['0.10']['held_out']:.4f}", "Dropped", d8(I))
    add("Weaker or stronger class thresholds", "They may overfit", f"{min(q['all_four'] for q in H.values()):.3f} to {max(q['all_four'] for q in H.values()):.3f} over six strengths; {H['1.00']['all_four']:.3f} as is", "Left alone", d8(I))
    add("Where the rest is lost", "To know what to try next", f"Perfect answers for cows in view would lift {Q['now']:.3f} to {Q['seen_perfect']:.3f}; for cows out of view, to {Q['unseen_perfect']:.3f}", "The limit is telling behaviours apart, not hidden cows", d8(I))
    Y = {k: np.mean([q["f1"] for q in o["perfect_names_or_behaviour"]["rows"] if q["what"] == k]) for k in ("as now", "perfect names", "perfect behaviour")}; add("Better names, or better behaviour?", "To know which to work on", f"Folds 1 and 3: {Y['as now']:.3f} now, {Y['perfect names']:.3f} with every found cow named right, {Y['perfect behaviour']:.3f} with every behaviour read right", "Work on behaviour. Much of the rest cannot be seen from this side, such as whether a feeding head is up or down", d8(I))
    G = o["zoom_on_troughs"]["near_trough"]; add("Zoom in on the troughs and lick tubs", "Both happen at fixed spots", f"At the near trough {G['drinking_found']} of {G['drinking']} drinking moments were found, with {G['false_drinking']} false ones. In close-ups, the human label often cannot be told from one picture", "Dropped before any training", d8(I))
    Y = o["labels_by_eye"]; W1, W2 = Y["first_test"]["auc_networks_then_with_label"], Y["second_test"]["places"]; J1 = Y["the_job"]; r_ = lambda q: f"{q['gain']:+.3f}"
    add("Have a large vision model label the unlabelled days", "Drinking and licking are rare, and twelve days carry no labels", f"Claude Opus 5.6 against people's labels, blind. One picture per cow, 303 cows: added nothing (AUC at the troughs {W1['both troughs'][0]:.3f} to {W1['both troughs'][1]:.3f}). Five moments per cow, 168 other cows, pass mark +0.03 set beforehand: near trough {r_(W2['water near'])}, far trough {r_(W2['water far'])}, mineral corner {r_(W2['mineral far'])}. Right on the same cows, against our whole pipeline: {W2['water near']['eye_right_same_cows']:.0%} and {W2['water near']['pipeline_right_same_cows']:.0%}, {W2['water far']['eye_right_same_cows']:.0%} and {W2['water far']['pipeline_right_same_cows']:.0%}, {W2['mineral far']['eye_right_same_cows']:.0%} and {W2['mineral far']['pipeline_right_same_cows']:.0%}. Then 750 unsure cows at the mineral corner were labelled, with {J1['hidden']['cows']:.0f} people-labelled ones hidden among them: {J1['hidden']['found']:.0%} of the licking ones found, {J1['hidden']['false_alarms']:.0%} false alarms", Y.get("outcome", "Mineral corner only. Being tested in training"), d8(I))
    Z = o["single_picture_vote"]["f1"]; add("Let the single-picture reading vote beside the two memory models", "In fold 1 some licking was lost after the networks", f"Held-out {Z['0.0']:.4f} to {Z['0.15']:.4f} at best, five folds", "Dropped, within noise", d8(I))
    if (z := o.get("still_cows_count_less")): add("Let pictures of a cow lying still count less towards her name", "Long mix-ups are nearly all cows lying still", f"Naming {z['as_now']:.4f} to {z['best_of_five_settings']:.4f} at best, five folds", "Dropped, within noise", d8(I))
    where = "Tried on hours that are not the fold's own test hours; fold 1 unless several folds are named."
    if r: head = ["## Second attempt (exploratory, cannot change the level)", "", where + " Story and result: [`docs/SECOND_ATTEMPT.md`](SECOND_ATTEMPT.md)."]
    elif stop:
        q, w = stop["practice"]["scores"], stop["networks_left"]; g = stop["practice"]["new_convnext_added"]; f = {k: v["f1"] for k, v in q.items()}; a = f["first run's networks"]; b = f["with the new ConvNeXt"]
        add("The new networks, trained in full on one fold", "To see whether the design holds before training the rest", f"First run's networks {a:.3f}. With the new ConvNeXt {b:.3f}, higher on all four segments ({g['gain']:+.3f} at one setting, 95% interval {g['interval'][0]:+.3f} to {g['interval'][1]:+.3f}). With the transformer {f['with the transformer']:.3f}. With both {f['all three kinds']:.3f}", "Promising, not a result. **Stopped here**", d8("v2_stopped.json"))
        head = ["## Second attempt (exploratory, stopped before its final test)", "", "Started on 23 December 2026 to see whether more footage would help, and stopped the same day at the project owner's request. None of its models has read its fold's own test hours, so it has no result and the level does not change.", "",
                f"On one fold's practice hours the score rose from {a:.3f} to {b:.3f}. Those hours also guided the design, so new footage would probably show less. It is not known how much of the gain comes from the unlabelled days. The new network also learned from every labelled second, saw motion and looked at each box twice, and the comparison that would separate these was not trained.", "",
                f"Finishing it would take {w['system']} more networks, {w['control_without_unlabelled_days']} more for that comparison, and one blind test. Its rules are in [`PROTOCOL.md`](../PROTOCOL.md), and [`windows/`](../windows/README.md) holds a kit for training on a PC.", "", where]
    else: head = ["## Second attempt (exploratory, cannot change the level)", "", "In development. No test hour has been read by any of it."]
    out = [*head, "", "| Idea | Why | What happened | Decision | Source and hash |", "|---|---|---|---|---|", *L, ""]
    if D: ms = D["mixes"]; out += ["Held-out score of each mix of networks, one tree model, by fold:", "", "| Networks | 1 | 2 | 3 | 4 | 5 |", "|---|---|---|---|---|---|", *[f"| {k} | " + " | ".join(f"{q[str(f)]:.3f}" if str(f) in q else "" for f in range(1, 6)) + " |" for k, q in ms.items()], "", "Chosen: " + "; ".join(f"fold {f} {c['mix']}, {c['naming']}" for f, c in D["chosen"].items()) + ".", ""]
    return out


def write():
    from . import behave, final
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
    if (hm := j("how_much_data.json")):
        F2, F3, n = hm["footage"]["2"], hm["footage"]["3"], hm["naming_by_number_of_cows"]; s = d8("how_much_data.json")
        add(B, "Less labelled footage", "How much labelling does Silver need?", f"{F2['labelled_hours']} hours: {F2['mean_score']:.3f} on average, {F2['runs_above_silver']} of {F2['runs']} runs above Silver. {F3['labelled_hours']} hours: {F3['mean_score']:.3f}, {F3['runs_above_silver']} of {F3['runs']}", "About 12 hours, for this barn and camera. Judged on all five parts of the day, after the verdict", s)
        add(B, "Fewer cows to tell apart", "How does naming hold up as a herd grows?", "Cow-times named right: " + ", ".join(f"{v:.0%} with {k}" for k, v in n.items()) + " cows", "Naming gets harder as cows are added. Sixteen is the most this data allows. Judged on all five parts of the day, after the verdict", s)
    if (ps := j("parameter_search.json")):
        s = d8("parameter_search.json"); D = [v["mean"] for v in ps["ladder"].values()]; one, four = list(ps["ladder"].values())[2:]; N = ps["naming_f1"]; a, b, _, d = N["steps"].values()
        add(B, "What each part was worth", "The early figures came from one fold", f"With one setting in every fold: single frames {D[0]:.3f}, plus guesses for cows out of sight {D[1]:.3f}, plus memory of recent frames {D[2]:.3f}, plus four networks {D[3]:.3f}", f"Guessing and memory held up. **The four-network gain did not:** {four['per_fold']['1'] - one['per_fold']['1']:+.3f} on fold 1, {D[3] - D[2]:+.3f} over five", s)
        add(B, "Cow naming without memory", "Is the naming filter worth its complexity?", f"Naming F1 {a['identity_f1']:.3f} frame by frame, {b['identity_f1']:.3f} with one box per cow, {d['identity_f1']:.3f} with the whole filter. Names that change between sightings up to a minute apart: {a['name_changes']:,}, {b['name_changes']:,} and {d['name_changes']:,}", "It keeps names steady far more than it corrects them", s)
        add(B, "A wider naming grid", "All five folds picked the highest value on offer for three of the settings", f"{N['wider_grid']['settings']} combinations that reach further: {N['wider_grid']['highest']:.3f} at best, against {N['one_setting_for_all_folds']['highest']:.3f}", "The grid was slightly too narrow", s)
    H = hours(); sel = []; tried = (len(final.ASSOC), (len(final.MODELS) + 1) * len(final.ENSEMBLES) * len(behave.TIMEOUTS))      # + 1: single frames, no model
    for f in range(1, 6):
        q = RUNS / f"final/fold_{f}/selection.json"
        if q.exists(): r = json.loads(q.read_text()); b = r["chosen"]; sel.append(f"| {f} | {b['model']} | {'four networks' if b['ensemble'] == 'mean4' else 'one network'} | {b['timeout'] // 60} min | {b['macro_f1']:.3f} | {m['B_all16']['folds'][str(f)]['macro_f1']:.3f} | {z['selections'][str(f)][:12]} |")
    L = ["# Experiment ledger", "", "Every idea tried, including the ones that failed. Scores are macro F1 unless stated. Nothing here was tuned on test hours.", "",
         "## Before the freeze (fold 1 only)", "", "| Idea | Why | What happened | Decision | Source |", "|---|---|---|---|---|", *A, "", f"## The frozen run (recipe {z['hash'][:12]})" if z else "", "", f"Each fold tried {tried[0]} naming settings and {tried[1]} behaviour settings on its own validation hours, by one automatic rule. All the behaviour settings and their scores are in [`reports/parameter_search.csv`](../reports/parameter_search.csv). The test hours were then scored once.", "",
         "| Fold | Behaviour model | Pictures read by | Longest guess | Validation | Test | Selection hash |", "|---|---|---|---|---|---|---|", *sel, "", "Validation scores are flattering because the setting was picked on them. The test column is the result.", "",
         "## After the verdict (cannot change it)", "", "Validation hours over five folds unless stated.", "", "| Idea | Why | What happened | Reading | Source and hash |", "|---|---|---|---|---|", *B, "",
         "Picture stress tests, calibration, speed and the hardware shortcut test are in [`reports/VERDICT.md`](../reports/VERDICT.md).", ""]
    L += second(j, d8)
    if H: L += ["## GPU time", "", "| Work | Hours |", "|---|---|", *[f"| {k} | {x:.1f} |" for k, x in sorted(H.items(), key=lambda q: -q[1]) if x >= .05], f"| **Total** (budget 24) | **{sum(H.values()):.1f}** |", ""]
    F.write_text("\n".join(L)); return F


if __name__ == "__main__": print(write())
