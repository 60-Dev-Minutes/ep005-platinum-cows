"""docs/EPISODE.md from saved metrics and rule-picked examples. Shareable: names times and numbers, no footage."""
from __future__ import annotations
import json
from .common import CLASSES, REPORTS, ROOT, RUNS
from .report import NICE

N = ["no answer"] + [NICE[c].lower() for c in CLASSES]


def _again(v):
    r = json.loads((REPORTS / "v2_result.json").read_text()); d = r["deltas"]["B_vs_v1"]; say = "It helped" if d > 0 else "It did not help"
    return ["## The second try (optional, 20 seconds)", f"Same camera, much more footage: twelve days nobody labelled, which the system labelled for itself, and a few seconds of motion before each decision. {say}: all 16 cows went from {r['B_v1']['macro_f1']:.3f} to **{r['B']['macro_f1']:.3f}**, and the ten collared cows score {r['C_camera']['macro_f1']:.3f} against {r['C_sensor']['macro_f1']:.3f} for the collar. Say on camera that this try was designed after the first scores were known, so the level stays {v['tier']} (`docs/SECOND_ATTEMPT.md`).", ""]


def write():
    m = json.loads((REPORTS / "metrics.json").read_text()); ex = json.loads((REPORTS / "local/reel/examples.json").read_text()) if (REPORTS / "local/reel/examples.json").exists() else None
    v, B, C, S, b = m["verdict"], m["B_all16"], m["C_camera"], m["C_sensor"], m["bootstrap"]["30"]; d = m["delta"]; I = m["identity"]
    best = max(CLASSES, key=lambda c: C["class_f1"][c] - S["class_f1"][c]); worst = min(CLASSES, key=lambda c: C["class_f1"][c] - S["class_f1"][c])
    e = lambda k: f"cow {ex[k]['cow']} at {ex[k]['local']} (human: {N[ex[k]['human']]}, camera: {N[ex[k]['camera']]}" + (f", collar: {N[ex[k]['collar']]}" if ex[k].get("collar") is not None else "") + ")" if ex else "(run `python -m cowcam.reel`)"
    L = [f"# Episode outline: can a NZ$50 camera replace a smart cow collar?", "", "*Simulation on research footage. Numbers from `reports/metrics.json`; examples picked after scoring by fixed rules (`cowcam/reel.py`).*", "",
         "## Cold open (0:00-0:10)", f"Paused frame, {e('opening')}. The collar and the camera disagree. Ask the viewer to guess, then reveal the human label.", "",
         "## The question (0:10-0:20)", "One fixed camera, sixteen cows, and no help from the collars ten of them wear. Can it tell which cow did what, and for how long, as well as a research-grade neck sensor?", "",
         "## The rules (0:20-0:40)",
         "- One camera, chosen before any modelling. Its picture is degraded to a 1080p budget profile before anything sees it.",
         "- Five time-based folds from the dataset authors. Every cow counts at every frame, even when she is out of view.",
         "- The camera has to name the cow before it is scored on her behaviour.",
         "- Medals use the paper's published numbers: Bronze 0.554, Silver 0.632, Gold 0.737. Platinum also needs a paired win over the collar.", "",
         "## Build montage (0:40-1:10)", "Detector, then identity and behaviour network, then a causal identity filter, then a behaviour model that remembers the last minute and keeps a bounded guess for cows out of sight.", "",
         "## The failure (1:10-1:25)", f"{e('failure')}. The camera was confident and wrong.", "",
         "## The ordinary case (1:25-1:35)", f"{e('ordinary')}. Everyone agrees, which is what most of the day looks like.", "",
         "## The scorecard (1:35-2:00)",
         f"- Camera, all 16 cows: **{B['macro_f1']:.3f}**. Paired ten cows: camera **{C['macro_f1']:.3f}**, collar **{S['macro_f1']:.3f}** (difference {d:+.3f}, 95% interval {b['delta_ci'][0]:+.3f} to {b['delta_ci'][1]:+.3f}).",
         f"- Tier: **{v['tier']}**. Platinum: {v['platinum']}.",
         f"- Where the camera wins: {NICE[best].lower()} ({C['class_f1'][best]:.2f} against {S['class_f1'][best]:.2f}). Where it loses most: {NICE[worst].lower()} ({C['class_f1'][worst]:.2f} against {S['class_f1'][worst]:.2f}).",
         f"- {m['sources'].get('inferred', 0):.0%} of answers were inferred while the cow was out of sight; {I['correctly_identified']:.0%} of visible cow-times were identified correctly.", "",
         *(_again(v) if (REPORTS / "v2_result.json").exists() else []),
         "## Close", "What the evidence lets us replace today, and the field test that would settle it (`docs/FIELD_TEST.md`).", "",
         "## Recording", "- `python -m cowcam.reel` writes `reports/local/reel/reel.mp4` and `poster.png`. They contain research footage: local use only; CC BY-NC-SA.",
         "- Shareable version: `COWCAM_HOME=runs/synthetic python -m cowcam.reel` (drawn shapes, no score).", "- Live: `python -m cowcam demo`, then use N (next disagreement), R (reveal), V (native/budget), S (scorecard), space (play)."]
    (ROOT / "docs/EPISODE.md").write_text("\n".join(L) + "\n"); return ROOT / "docs/EPISODE.md"
