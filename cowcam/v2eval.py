"""Opens the truth for the second attempt, once. Same roster, scorer and intervals as v1, then paired with v1 and with the collar.

Exploratory by definition: v1's test scores were known when this attempt was designed, so v1's level stands whatever comes out here.
"""
from __future__ import annotations
import json, time
import numpy as np
import pandas as pd
from .common import CLASSES, REPORTS, RUNS, TAGGED
from .evaluate import identity, minutes, roster, score_frame, wearable_predictions
from .score import THRESHOLDS, paired_bootstrap
from .v2 import FROZEN, HOME, frozen_state

OUT = REPORTS / "v2_result.json"


def level(b, c, sensor):
    """The level these scores would reach if this had been the first attempt. Strictly greater than, unrounded."""
    r = "None"
    for n in ("Bronze", "Silver", "Gold"):
        if b > THRESHOLDS[n]: r = n
    return "Platinum" if b > THRESHOLDS["Platinum"] and c > THRESHOLDS["Platinum"] and c > sensor else r


def evaluate(reps=4000, log=print):
    t0 = time.time(); ok, why = frozen_state()
    if not ok: raise SystemExit(f"not frozen, or changed since: {why}")
    P = pd.concat([pd.read_parquet(p) for p in sorted((HOME / "oof").glob("*/fold_*.parquet"))], ignore_index=True); assert sorted(P.fold.unique()) == [1, 2, 3, 4, 5]
    T = roster(P); T = T.merge(pd.read_parquet(RUNS / "oof/roster.parquet")[["t", "cow", "y", "cam"]].rename(columns=dict(cam="v1", y="y1st")), on=["t", "cow"], how="left", validate="one_to_one"); assert (T.y == T.y1st).all() and T.v1.notna().all(); T["v1"] = T.v1.astype(int); J = T[T.cow.isin(TAGGED)]
    for n, w in wearable_predictions().items(): J = J.merge(w[["t", "cow", "p", "ok"]].rename(columns={"p": "s_" + n, "ok": "ok_" + n}), on=["t", "cow"], how="left", validate="one_to_one")
    C = J[J.ok_official.astype(bool)].copy(); pair = lambda D, a, b, n=reps, m=30: paired_bootstrap(D.assign(a=D[a], b=D[b]), m, n); f = lambda D, c: score_frame(D, c)
    R = dict(status="exploratory: designed after v1's test scores were known; v1's level stands", freeze=json.loads(FROZEN.read_text())["hash"], B=f(T, "cam"), B_v1=f(T, "v1"), B_visible_only_diagnostic=f(T[T.visible], "cam"), C_camera=f(C, "cam"), C_camera_v1=f(C, "v1"), C_sensor=f(C, "s_official"), C_sensor_modern=f(C, "s_modern"), C_excluded_rows=int(len(J) - len(C)), sources={k: float(v) for k, v in T.source.value_counts(normalize=True).items()},
             B_vs_v1=pair(T, "cam", "v1"), C_vs_v1=pair(C, "cam", "v1"), C_vs_sensor={str(m): pair(C, "cam", "s_official", m=m) for m in (15, 30, 60)}, C_vs_sensor_modern=pair(C, "cam", "s_modern"), identity=identity(T, files=sorted((HOME / "oof").glob("*/det_*.parquet"))))
    b, c, s, z = (R[k]["macro_f1"] for k in ("B", "C_camera", "C_sensor", "C_sensor_modern")); R["deltas"] = dict(B_vs_v1=b - R["B_v1"]["macro_f1"], C_vs_v1=c - R["C_camera_v1"]["macro_f1"], C_vs_sensor=c - s, C_vs_sensor_modern=c - z); R["level_if_it_had_been_first"] = level(b, c, s)
    M = minutes(T, wearable_predictions()["official"]); tag = M[M.sensor_min.notna()]; R["minutes_per_cow"] = {a: dict(human=g.human_min.mean(), camera_error=g.camera_abs_err.mean(), collar_error=g.sensor_abs_err.mean(), camera_error_all_16=M[M.activity == a].camera_abs_err.mean()) for a, g in tag.groupby("activity")}
    OUT.write_text(json.dumps(R, indent=1, default=float) + "\n"); (HOME / "scored").mkdir(exist_ok=True); T.to_parquet(HOME / "scored/roster.parquet"); C.to_parquet(HOME / "scored/paired.parquet")          # human labels: kept out of the folders the blindfold opens
    log(f"[v2] all 16 cows {b:.4f} (v1 {R['B_v1']['macro_f1']:.4f}, difference {R['B_vs_v1']['delta_ci'][0]:+.4f} to {R['B_vs_v1']['delta_ci'][1]:+.4f})  tagged cows {c:.4f} against collar {s:.4f} ({z:.4f} newer), difference {R['C_vs_sensor']['30']['delta_ci'][0]:+.4f} to {R['C_vs_sensor']['30']['delta_ci'][1]:+.4f}; as a first attempt: {R['level_if_it_had_been_first']}  ({time.time()-t0:.0f} s)")
    log(pd.DataFrame({n: R[k]["class_f1"] for n, k in (("v2", "B"), ("v1", "B_v1"), ("v2 tagged", "C_camera"), ("collar", "C_sensor"))}).round(3).to_string()); log(pd.DataFrame({n: {q: v["macro_f1"] for q, v in R[k]["folds"].items()} for n, k in (("v2", "B"), ("v1", "B_v1"), ("v2 tagged", "C_camera"), ("collar", "C_sensor"))}).round(3).to_string()); return R
