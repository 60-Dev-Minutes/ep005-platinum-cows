"""docs/SUMMARY.md: one page for people, written from the saved results so its numbers cannot drift."""
from __future__ import annotations
import json
import pandas as pd
from .common import CLASSES, REPORTS, ROOT
from .report import NICE

F = ROOT / "docs/SUMMARY.md"


def _lens(st, done, names):
    """Which cheaper or dirtier pictures still score above the Silver line."""
    say = lambda P: "; ".join(names[p][0].lower() + names[p][1:].split(",")[0] for p in P); hi = [p for p in done if st[p]["macro_f1"] > .632]; lo = [p for p in done if p not in hi]
    return [f"  Still above the Silver line of 0.632: {say(hi)}. Below it: {say(lo)}. Keeping the lens clean and in focus matters more than resolution.", ""] if hi and lo and min(st[p]["macro_f1"] for p in ("blur", "obstruct")) < min(st[p]["macro_f1"] for p in ("s720", "s480", "s360")) else []


def write():
    from .extra import PLAIN, gpu_hours
    from .stress import STRESS
    from .common import DATA
    j = lambda n: json.loads((REPORTS / n).read_text()) if (REPORTS / n).exists() else None; m = j("metrics.json"); v, B, C, S, I = m["verdict"], m["B_all16"], m["C_camera"], m["C_sensor"], m["identity"]; b = m["bootstrap"]["30"]["delta_ci"]; M = pd.read_csv(REPORTS / "farmer_minutes.csv"); t = M[M.sensor_min.notna()].groupby("activity")[["camera_abs_err", "sensor_abs_err"]].mean(); one = M.drop_duplicates("cow"); cal, sim, nat, st, sc, sp, dv = (j(n) for n in ("calibration.json", "baselines.json", "native_control.json", "stress.json", "shortcut_test.json", "speed.json", "v2_development.json"))
    L = ["# What was done and what level it reached", "", f"**Level reached: {v['tier']}.** One simulated budget camera scores **{B['macro_f1']:.3f}** across all 16 cows, where 1.00 would match the human labels perfectly. Silver starts above 0.632 and Gold above 0.737. Platinum, the aim, was not met.", "",
         "This is a simulation: research footage from one barn on one day (25 July 2023), cut down to the quality of a cheap 1080p camera. No real NZ$50 camera was tested.", "",
         "## Before and now", "", "| | Before | Now |", "|---|---|---|", f"| Score from one camera view | 0.554 (published) | **{B['macro_f1']:.3f}** |", f"| Score from four camera views | 0.632 (published) | not needed |", f"| Same ten cows, against the collar sensor | {S['macro_f1']:.3f} (collar) | {C['macro_f1']:.3f} (camera, still behind) |", f"| Spotting a walking cow | {S['class_f1']['walking']:.2f} (collar) | **{C['class_f1']['walking']:.2f}** (camera) |", "| Cows covered | the ten that wear a sensor | all 16 |"]
    if cal: L.append(f"| A cow out of sight | no camera answer | a marked guess, right {cal['inferred']['accuracy']:.0%} of the time |")
    L += ["", "The published scores come from the MmCows paper under its own test rules, and its single-view score counts only cows that camera can see. The new score counts every cow at every moment, so the comparison is a guide, not a like-for-like race.", "",
          "## What was done", "", "1. **Data.** 5,040 frames from one camera, one every 15 seconds, with human labels and collar data. The camera was fixed before any modelling.", "2. **Reproduction first.** The paper's single-view and collar results were reproduced to three decimals before anything new was built.",
          "3. **Training.** 15 detectors and 15 recognition networks, arranged so that every hour is judged only by models that never saw it.", "4. **One test.** The recipe was frozen, then run once on the test hours, with the labels and collar data locked away from the program.", "5. **Second opinion.** Separate code, using only the raw labels, gives the same scores (`scripts/independent_score.py`).", "6. **Checks after the result.** Listed below. None of them can change the level.", "", "## What the checks showed", ""]
    if nat: L.append(f"- **Picture quality is not the limit.** On the same cows, full-resolution images name {nat['native']['id_accuracy']:.1%} correctly and budget images {nat['budget1080']['id_accuracy']:.1%}.")
    done = [p for p in STRESS if st and p in st]
    if done: L += ["- **Worse cameras,** with no retraining:", "", "| Picture | Score |", "|---|---|", f"| {PLAIN['budget1080']} | {st['budget1080']['macro_f1']:.3f} |", *[f"| {PLAIN[p]} | {st[p]['macro_f1']:.3f} |" for p in done], ""] + ([f"  Still running: {'; '.join(PLAIN[p][0].lower() + PLAIN[p][1:] for p in STRESS if p not in done)}.", ""] if len(done) < len(STRESS) else _lens(st, done, PLAIN))
    if sc: n, q = sc["natural_control"], sc["cue_removal"]; L.append(f"- **It mostly recognises the cow, not her hardware.** Cows without research sensors are named correctly {n['bare_cows']:.0%} of the time, cows with them {n['sensor_cows']:.0%}. With the ear tags painted out, accuracy is {q['ear tags painted out']:.0%}, against {q['as seen']:.0%} untouched. One caution: when it is wrong, it picks a cow with the same equipment {sc['confusions']['within_same_group']:.0%} of the time, where chance would give {sc['confusions']['expected_if_hardware_is_irrelevant']:.0%}.")
    if cal: L.append(f"- **Its confidence is roughly honest.** For cows it has identified it claims {cal['observed']['mean_confidence']:.0%} and is right {cal['observed']['accuracy']:.0%} of the time.")
    if sim: L.append(f"- **Simple tricks do not get there.** Guessing from where a cow stands scores {sim['place_only']['macro_f1']:.3f}. Single frames with no memory score {sim['single_frame']['macro_f1']:.3f}.")
    if (cp := j("comparisons.json")) and "time" in cp: L.append(f"- **Other designs did no better** on development hours: matching cows to example photos, generic image features, a transition model and a small recurrent network. All are in [`docs/EXPERIMENTS.md`](EXPERIMENTS.md).")
    if sp: L.append(f"- **It is fast enough.** About {sp['detect_ms'] + sp['name_and_behaviour_ms']:.0f} ms per frame on an M4 Max laptop, with a frame due every 15 seconds.")
    a = sorted(CLASSES, key=lambda c: B["class_f1"][c])[:3]; low = lambda c: NICE[c].lower().replace(",", "")
    L += ["", "## Where it falls short", "", f"- Weakest on {low(a[0])} ({B['class_f1'][a[0]]:.2f}), {low(a[1])} ({B['class_f1'][a[1]]:.2f}) and {low(a[2])} ({B['class_f1'][a[2]]:.2f}).", f"- The gap to the collar is real: {m['delta']:+.3f}, with a 95% interval of {b[0]:+.3f} to {b[1]:+.3f}.", f"- Feeding time is off by {t.camera_abs_err['feeding']:.1f} minutes per cow on average over about 20 hours; the collar is off by {t.sensor_abs_err['feeding']:.1f}.", f"- It fails to name the right cow in about one in {1 / (1 - I['id_accuracy_given_match']):.0f} sightings, and a cow can go {one.longest_blind_min.median():.0f} minutes without a direct sighting (worst case {one.longest_blind_min.max():.0f}).", ""]
    if dv:
        L += ["## What could move it up", ""]
        if (q := dv.get("motion")): L.append(f"- **A few seconds of motion** before each decision: {q['v1']:.3f} to {q['with_motion']:.3f} on validation hours. A small gain, mostly in walking. Gold needs about {(.737 - B['macro_f1']) / (q['with_motion'] - q['v1']):.0f} times as much.")
        if (q := dv.get("training_footage")): L.append(f"- **More footage** is the clearest lead. Networks trained on three segments instead of two name {q['three segments']['identity']:.0%} of cows correctly instead of {q['two segments']['identity']:.0%}. The dataset has 14 more days from this camera, all unlabelled" + (f"; labels the model makes for itself are right {dv['self_labels']['single_frame']['right']:.0%} of the time on the {dv['self_labels']['single_frame']['cows_covered']:.0%} of cows it is surest about." if "self_labels" in dv else "."))
        L.append("")
    g, idle = gpu_hours(); f = DATA / "manifests/transfer.json"
    L += ["## What it used", "", f"- {g - idle:.0f} hours of GPU time on one Mac, out of a budget of 24. No cloud and no paid services." if g else "", f"- {json.loads(f.read_text())['bytes'] / 1e9:.0f} GB downloaded, out of a budget of 60." if f.exists() else "", "- Human time: about 20 minutes, as reported by the project owner on 22 December 2026.", "", "Full numbers: [`reports/VERDICT.md`](../reports/VERDICT.md). Everything tried: [`docs/EXPERIMENTS.md`](EXPERIMENTS.md). What the data looks like: [`docs/AUDIT.md`](AUDIT.md). Rules: [`PROTOCOL.md`](../PROTOCOL.md). Log: [`RUN_LOG.md`](../RUN_LOG.md).", ""]
    F.write_text("\n".join(L)); return F
