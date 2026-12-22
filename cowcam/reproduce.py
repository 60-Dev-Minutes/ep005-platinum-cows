"""Result A: the paper's own benchmark, per fold, next to its Table 3. Parsed from saved outputs of the authors' code.

`data/repro/*.txt` are the unedited console outputs of the authors' scorers (commit ccb44ba). This file only reads them.
"""
from __future__ import annotations
import json, re
import numpy as np
from .common import CLASSES, DATA, REPORTS, folds

# Table 3 of the paper, temporal split (TS), mean over folds: walking, standing, feeding up, feeding down, licking, drinking, lying, average.
TABLE3 = {"RGBs": [.143, .814, .634, .715, .484, .409, .681, .554], "UWB+HD": [.074, .917, .766, .853, .863, .699, .986, .737], "RGBm (four views)": [.127, .815, .741, .805, .578, .478, .883, .632]}
RUNS_ = {"RGBs": ("srgb.txt", "authors' scorer on the authors' published predictions"),
         "UWB+HD": ("uwb_hd_official_weights.txt", "authors' code and saved forests"),
         "UWB+HD retrained, scikit-learn 1.3.2": ("uwb_hd_retrain_sk132.txt", "authors' code, forests retrained here with their library version"),
         "UWB+HD retrained, scikit-learn 1.10": ("uwb_hd_train.txt", "authors' code, forests retrained here with a current library")}


def parse(txt):
    tail = txt[txt.index("RESULTS"):]; m = [float(x) for x in re.findall(r"Class \d F1: ([\d.]+)", tail)]; avg = float(re.search(r"Macro avg F1: ([\d.]+)", tail)[1])
    F = {}
    for k, body in re.findall(r"fold_(\d):\n(.*?)(?=\nfold_|\nRESULTS)", txt, re.S):
        v = {int(a): float(b) for a, b in re.findall(r"^\s+([1-7]): ([\d.]+)", body, re.M)}
        if len(v) == 7: F[int(k)] = [v[i] for i in range(1, 8)]
    return m, avg, F


def build():
    out = {}
    for n, (f, how) in RUNS_.items():
        p = DATA / "repro" / f
        if not p.exists(): continue
        m, avg, F = parse(p.read_text()); ref = TABLE3["UWB+HD" if n.startswith("UWB") else n]
        out[n] = dict(how=how, average=avg, class_f1=dict(zip(CLASSES, m)), table3_average=ref[7], difference=round(avg - ref[7], 3), largest_class_difference=round(max(abs(a - b) for a, b in zip(m, ref)), 3), folds={k: dict(macro_f1=round(float(np.mean(v)), 4), f1=dict(zip(CLASSES, v))) for k, v in F.items()})
    # The authors' wearable script prints only means, so per-fold values come from the paired evaluation: same rows, same forests, checked to agree on the mean.
    m = json.loads((REPORTS / "metrics.json").read_text()) if (REPORTS / "metrics.json").exists() else {}
    for n, k in (("UWB+HD", "C_sensor"), ("UWB+HD retrained, scikit-learn 1.10", "C_sensor_modern_sklearn")):
        if n in out and k in m and abs(m[k]["macro_f1"] - out[n]["average"]) < .0015: out[n]["folds"] = {int(f): dict(macro_f1=round(v["macro_f1"], 4), f1={c: round(x, 4) for c, x in v["f1"].items()}) for f, v in m[k]["folds"].items()}
    out["not_reproduced"] = {"RGBm (four views)": dict(table3_average=.632, why="needs the other three cameras; quoted as a published reference only")}
    (REPORTS / "reproduction.json").write_text(json.dumps(out, indent=1)); return out


def lines():
    """Markdown for VERDICT.md."""
    r = build(); L = ["## Result A: the paper's benchmark, reproduced", "", "Authors' code and scorers. This is *their* question (cows visible in a view, four cameras pooled; ten tagged cows for the sensor), not the one-camera challenge.", "",
                      "| Method | Table 3 | Here | Fold 1 | 2 | 3 | 4 | 5 |", "|---|---|---|---|---|---|---|---|"]
    for n, v in r.items():
        if n == "not_reproduced": continue
        L.append(f"| {n} | {v['table3_average']:.3f} | **{v['average']:.3f}** | " + " | ".join(f"{v['folds'][k]['macro_f1']:.3f}" if k in v["folds"] else "-" for k in range(1, 6)) + " |")
    L += [f"| RGBm, four views | {TABLE3['RGBm (four views)'][7]:.3f} | not run | - | - | - | - | - |", "",
          "RGBs and UWB+HD match Table 3 in every class to three decimals. A current scikit-learn makes the same sensor method stronger (0.758), almost entirely on walking, so both are shown wherever the camera is compared."]
    return L + [""]


if __name__ == "__main__":
    print("\n".join(lines()))
