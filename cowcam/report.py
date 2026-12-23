"""Plots and VERDICT.md from saved outputs only. No GPU, no model."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .common import CLASSES, REPORTS, RUNS

NICE = dict(zip(CLASSES, ["Walking", "Standing", "Feeding, head up", "Feeding, head down", "Licking", "Drinking", "Lying"]))
BLUE, ORANGE, INK, MUTE, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"


def _ax(plt, w, h):
    f, a = plt.subplots(figsize=(w, h), dpi=150); [a.spines[s].set_visible(False) for s in ("top", "right", "left")]; a.spines["bottom"].set_color(GRID); a.tick_params(length=0, colors=MUTE); return f, a


def plots(m):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK}); d = REPORTS / "plots"; d.mkdir(exist_ok=True)
    cam, sen = m["C_camera"]["class_f1"], m["C_sensor"]["class_f1"]; f, a = _ax(plt, 8.6, 4.6); y = np.arange(7)[::-1]
    a.barh(y + .19, [cam[c] for c in CLASSES], .34, color=BLUE, label="Camera (simulated budget)"); a.barh(y - .19, [sen[c] for c in CLASSES], .34, color=ORANGE, label="Collar sensor (UWB + head direction)")
    for i, c in zip(y, CLASSES): a.text(cam[c] + .01, i + .19, f"{cam[c]:.2f}", va="center", fontsize=9.5); a.text(sen[c] + .01, i - .19, f"{sen[c]:.2f}", va="center", fontsize=9.5, color=MUTE)
    a.set_yticks(y, [NICE[c] for c in CLASSES]); a.set_xlim(0, 1.08); a.set_xlabel("F1, mean of five folds, same ten cows and instants", color=MUTE); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(.4, 1.13), ncol=2); f.tight_layout(); f.savefig(d / "per_class_paired.png"); plt.close(f)
    C = np.array(m["B_all16"]["confusion"], float); R = C / np.maximum(C.sum(1, keepdims=True), 1); f, a = _ax(plt, 8.4, 5.2); from matplotlib.colors import LinearSegmentedColormap
    a.imshow(R, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"]), vmin=0, vmax=1, aspect="auto"); [a.text(j, i, f"{R[i, j]:.2f}" if R[i, j] >= .005 else "", ha="center", va="center", color="white" if R[i, j] > .45 else INK, fontsize=9.5) for i in range(7) for j in range(8)]
    a.set_xticks(range(8), ["No\nanswer"] + [NICE[c].replace(", ", ",\n") for c in CLASSES], fontsize=9); a.set_yticks(range(7), [f"{NICE[c]} ({int(n):,})" for c, n in zip(CLASSES, C.sum(1))]); a.set_xlabel("What the camera answered (share of each human label)", color=MUTE); f.tight_layout(); f.savefig(d / "confusion_all16.png"); plt.close(f)
    f, a = _ax(plt, 8.6, 3.4); k = [str(i) for i in range(1, 6)]; x = np.arange(5); a.plot(x, [m["C_camera"]["folds"][i]["macro_f1"] for i in k], "o", color=BLUE, ms=9, label="Camera"); a.plot(x, [m["C_sensor"]["folds"][i]["macro_f1"] for i in k], "o", color=ORANGE, ms=9, label="Collar sensor"); a.axhline(.737, color=MUTE, lw=1); a.text(4.45, .737, "0.737", va="bottom", ha="right", color=MUTE, fontsize=9.5)
    a.set_xticks(x, [f"Fold {i}" for i in k]); a.set_ylabel("Macro F1", color=MUTE); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.legend(frameon=False, ncol=2, loc="lower left"); f.tight_layout(); f.savefig(d / "folds_paired.png"); plt.close(f)
    M = pd.read_csv(REPORTS / "farmer_minutes.csv"); M = M[M.activity.isin(["feeding", "drinking", "lying", "walking"])]; f, ax = plt.subplots(1, 4, figsize=(12, 3.5), dpi=150)
    for a, (n, g) in zip(ax, M.groupby("activity", sort=False)):
        t = g.sensor_min.notna(); hi = max(g.human_min.max(), g.camera_min.max(), np.nanmax(g.sensor_min)) * 1.08; a.plot([0, hi], [0, hi], color=GRID, lw=1.5, zorder=0); a.plot(g.human_min[t], g.sensor_min[t], "o", color=ORANGE, ms=7, mec="white", label="Collar sensor"); a.plot(g.human_min, g.camera_min, "o", color=BLUE, ms=7, mec="white", label="Camera")
        a.set_title(n.capitalize(), loc="left", fontsize=11.5); [a.spines[s].set_visible(False) for s in ("top", "right")]; [a.spines[s].set_color(GRID) for s in ("left", "bottom")]; a.tick_params(colors=MUTE, length=0); a.set_xlabel("Human label, minutes", color=MUTE)
    ax[0].set_ylabel("Estimated minutes", color=MUTE); ax[0].legend(frameon=False, loc="upper left", fontsize=9.5); f.tight_layout(); f.savefig(d / "farmer_minutes.png"); plt.close(f)


def closing(m):
    """Largest error source, one next experiment and what the evidence can replace. Numbers from saved results; no test-informed tuning."""
    B, C, S = m["B_all16"]["class_f1"], m["C_camera"]["class_f1"], m["C_sensor"]["class_f1"]; a = sorted(CLASSES, key=lambda c: B[c]); g = sorted(CLASSES, key=lambda c: C[c] - S[c]); w = g[-1]; low = lambda c: NICE[c].lower().replace(",", "")
    L = ["## Where the score is lost", "", f"- **All 16 cows.** {NICE[a[0]]} costs the most, {(1-B[a[0]])/7:.3f} of the average, then {low(a[1])} ({(1-B[a[1]])/7:.3f}) and {low(a[2])} ({(1-B[a[2]])/7:.3f}).",
         f"- **Against the collar sensor, same ten cows.** {NICE[g[0]]} is the biggest deficit, {(S[g[0]]-C[g[0]])/7:.3f} of the average." + (f" The camera wins back {(C[w]-S[w])/7:.3f} on {low(w)}." if C[w] > S[w] else ""), ""]
    f, r2 = REPORTS / "v2_development.json", REPORTS / "v2_result.json"
    if r2.exists():
        r = json.loads(r2.read_text()); d, ci, cs = r["deltas"], r["B_vs_v1"]["delta_ci"], r["C_vs_sensor"]["30"]["delta_ci"]
        L += ["## Second attempt (exploratory, cannot change the level)", "", f"Trained on more footage: every labelled second, twelve unlabelled days from the same camera, and a few seconds of motion. All 16 cows **{r['B']['macro_f1']:.4f}** ({d['B_vs_v1']:+.4f} against the first run, 95% interval {ci[0]:+.3f} to {ci[1]:+.3f}). Same ten cows: camera **{r['C_camera']['macro_f1']:.4f}**, collar {r['C_sensor']['macro_f1']:.4f}, difference {d['C_vs_sensor']:+.4f} ({cs[0]:+.3f} to {cs[1]:+.3f}). Details: [`docs/SECOND_ATTEMPT.md`](../docs/SECOND_ATTEMPT.md).", "",
              "## Next experiment", "", "Label a few hours of another day from the same camera. This day's hours have now been tested twice, so only new labels can give a clean number. They would also add examples of walking, licking and drinking, the behaviours that cost the most.", ""]
    elif f.exists():
        d = json.loads(f.read_text()); q, t = d.get("motion"), d.get("training_footage"); L += ["## Next experiment", "", "Train on other days from the same camera. The dataset holds 14 more days of camera 1 that nobody labelled."]
        if t: L.append(f"On validation hours, networks trained on three segments instead of two name {t['three segments']['identity']:.0%} of cows correctly instead of {t['two segments']['identity']:.0%}, so more footage is the clearest lead.")
        if (h := d.get("self_labels")): L.append(f"The model would have to label those days itself. On validation hours its surest labels are right {h['single_frame']['right']:.0%} of the time and cover {h['single_frame']['cows_covered']:.0%} of cows, so a gain is plausible but not certain.")
        if q: L.append(f"Adding a few seconds of motion before each decision was also tried on validation hours: {q['v1']:.3f} to {q['with_motion']:.3f}. Useful, mostly for walking, but not enough for Gold on its own. It has not been run on the test hours.")
        if (g := REPORTS / "v2_stopped.json").exists():
            s = json.loads(g.read_text())["practice"]["scores"]; a, b = s["first run's networks"]["f1"], s["with the new ConvNeXt"]["f1"]
            L += ["", f"A second attempt along these lines was started on 23 December 2026 and stopped before its final test. On one fold's practice hours it went from {a:.3f} to {b:.3f}. It has no result; what it tried is in [`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md)."]
        L.append("")
    if not m["verdict"]["paired_win"]: L += ["## What this lets us replace today", "", f"No collar yet. On the same ten cows the collar method scores {m['C_sensor']['macro_f1']:.3f} and the camera {m['C_camera']['macro_f1']:.3f}. What the camera adds is an answer for the six cows that wear no tag" + (f", and far better detection of {low(w)} ({C[w]:.2f} against {S[w]:.2f})." if C[w] > S[w] else "."), ""]
    return L


def _steady(m):
    o = m.get("leave_one_cow_out"); s = [q["macro_f1"] for q in m["B_all16"]["folds"].values()]; L = [f"- **Spread:** the five folds run from {min(s):.3f} to {max(s):.3f} on all 16 cows. Pooling every hour gives {m['B_all16']['pooled_macro_f1']:.3f}."]
    if o: d = [q["delta"] for q in o.values()]; L.append(f"- **Leaving out any one cow** gives a difference between {min(d):+.3f} and {max(d):+.3f}.")
    return L


def _naming(I):
    if not I.get("by_class"): return []
    c, w = I["by_class"], I["by_cow"]; a = min(c, key=c.get); r = sorted(v for k, v in c.items() if k != a); k = min(w, key=w.get); return [f"- Naming is hardest while a cow is {NICE[a].lower()}: {c[a]:.0%} of visible cow-times, against {r[0]:.0%} to {r[-1]:.0%} for the other behaviours. The hardest cow is number {k}, at {w[k]:.0%}."]


def report(log=print):
    p = REPORTS / "metrics.json"
    if not p.exists(): raise SystemExit("nothing to report; run: python -m cowcam evaluate")
    m = json.loads(p.read_text())
    if "C_camera" not in m: log("incomplete run; no plots or verdict"); return
    plots(m); v = m["verdict"]; b = m["bootstrap"]["30"]; B, C, S = m["B_all16"], m["C_camera"], m["C_sensor"]; I = m["identity"]; M = pd.read_csv(REPORTS / "farmer_minutes.csv")
    t = M[M.sensor_min.notna()].groupby("activity")[["human_min", "camera_abs_err", "sensor_abs_err"]].mean(); allc = M.groupby("activity")[["human_min", "camera_abs_err", "sampling_err"]].mean(); one = M.drop_duplicates("cow"); u = v["uncertainty"]
    L = ["# Verdict", "", f"**Tier: {v['tier']}.** Platinum: {v['platinum']}." + (f" Blocked by: {', '.join(v['blockers'])}." if v["blockers"] else ""), "",
         "Simulated budget camera (camera 1, 1080p, JPEG 75) on research footage from one barn on one day.", "", "| Question | Camera | Collar sensor |", "|---|---|---|",
         f"| All 16 cows, five-fold macro F1 | **{B['macro_f1']:.4f}** (95% interval {m['B_ci'][0]:.3f} to {m['B_ci'][1]:.3f}) | not measurable, ten tags |", f"| Same ten cows and instants | **{C['macro_f1']:.4f}** | **{S['macro_f1']:.4f}** |"]
    if "C_sensor_modern_sklearn" in m: q = m["bootstrap_modern"]["delta_ci"]; L.append(f"| Same, sensor method under scikit-learn 1.10 | {C['macro_f1']:.4f} | {m['C_sensor_modern_sklearn']['macro_f1']:.4f} (difference interval {q[0]:+.3f} to {q[1]:+.3f}) |")
    L += [f"| Ten cows including sensor outages | {m['fullgrid_camera']['macro_f1']:.4f} | {m['fullgrid_sensor']['macro_f1']:.4f} |", "", "## Three separate answers", "", f"- **Threshold cleared** (over 0.737): all 16 cows {'yes' if v['threshold_cleared_B'] else 'no'}, paired ten {'yes' if v['threshold_cleared_C'] else 'no'}.", f"- **Paired win:** {'yes' if v['paired_win'] else 'no'}, difference {m['delta']:+.4f}.",
          f"- **Uncertainty:** {u}. 95% interval {b['delta_ci'][0]:+.3f} to {b['delta_ci'][1]:+.3f} (30-minute blocks; 15 min {m['bootstrap']['15']['delta_ci'][0]:+.3f} to {m['bootstrap']['15']['delta_ci'][1]:+.3f}, 60 min {m['bootstrap']['60']['delta_ci'][0]:+.3f} to {m['bootstrap']['60']['delta_ci'][1]:+.3f}).", *_steady(m), "",
          "## Behaviour by behaviour (paired ten cows)", "", "| Behaviour | Camera F1 | Sensor F1 | Cow-times |", "|---|---|---|---|", *[f"| {NICE[c]} | {C['class_f1'][c]:.3f} | {S['class_f1'][c]:.3f} | {C['support'][c]:,} |" for c in CLASSES], "",
          "## How much is seen, how much is inferred", "", f"- The camera answered {B['coverage']:.1%} of cow-times: {m['sources'].get('observed', 0):.1%} from a box in that frame, {m['sources'].get('inferred', 0):.1%} inferred while the cow was not identified, {m['sources'].get('unknown', 0):.1%} left unknown.", f"- Scoring only directly observed answers gives {m['B_observed_only']['macro_f1']:.3f}. On visible cows only (diagnostic) it is {m['B_visible_only_diagnostic']['macro_f1']:.3f}.",
          f"- It found {I['detection_recall']:.1%} of visible cows and named {I['id_accuracy_given_match']:.1%} of matched ones correctly: {I['correctly_identified']:.1%} correctly identified end to end, with {I['identity_switches']:,} identity switches and {I['unmatched_detections']:,} boxes on no labelled cow.", *_naming(I), "", "## The farmer's question: minutes per cow", "", f"Evaluation window: about {M.window_min.median()/60:.1f} hours per cow. No extrapolation to 24 hours.", "",
          "| Activity | Human, mean min (ten cows) | Camera error | Sensor error | Camera error, all 16 | 15 s sampling error |", "|---|---|---|---|---|---|", *[f"| {a.capitalize()} | {t.human_min[a]:.0f} | {t.camera_abs_err[a]:.1f} | {t.sensor_abs_err[a]:.1f} | {allc.camera_abs_err[a]:.1f} | {allc.sampling_err[a]:.2f} |" for a in ("feeding", "drinking", "lying", "walking")], "",
          f"Longest stretch without a direct sighting: median {one.longest_blind_min.median():.0f} min per cow, worst {one.longest_blind_min.max():.0f} min.", "", "Plots: `reports/plots/`. Numbers: `reports/metrics.json`, `per_class.csv`, `per_cow.csv`, `farmer_minutes.csv`.", ""]
    L[-2:-2] = closing(m)
    if (REPORTS / "reproduction.json").exists():
        from .reproduce import lines
        L += [*lines(), ""]
    ex = REPORTS / "extra.md"; (REPORTS / "VERDICT.md").write_text("\n".join(L) + (("\n" + ex.read_text()) if ex.exists() else "")); log(f"[report] {REPORTS/'VERDICT.md'}")
    from . import ledger, summary; log(f"[report] {ledger.write()}"); log(f"[report] {summary.write()}")
