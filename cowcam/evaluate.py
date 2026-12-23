"""Opens the truth. Everything here reads saved predictions; no GPU, no network, no model."""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from .common import CLASSES, COWS, REPORTS, ROOT, RUNS, SYNTHETIC, TAGGED, folds, segment_of, sha
from .score import align, confusion, f1_from_confusion, fold_mean, paired_bootstrap, summarise, verdict
from .truth import grid

FROZEN = ROOT / "configs/frozen.json"


def frozen_state():
    """Every file that can change a prediction or a score must still match the hash recorded before test inference."""
    if not FROZEN.exists(): return False, ["no frozen config"]
    z = json.loads(FROZEN.read_text()); bad = [f for f, h in z["files"].items() if sha(ROOT / f) != h]
    bad += [f"fold {k} selection" for k, h in z.get("selections", {}).items() if not (RUNS / f"final/fold_{k}/selection.json").exists() or sha(RUNS / f"final/fold_{k}/selection.json") != h]
    return not bad, bad


def wearable_predictions():
    d = RUNS / "wearable"; d.mkdir(parents=True, exist_ok=True); code = "import sys;from cowcam.wearable import predict_all;from cowcam.truth import grid;predict_all(grid()).to_parquet(sys.argv[1])"
    env = {**os.environ, "PYTHONPATH": str(ROOT)}; pinned = ROOT / "data/repro/venv132/bin/python"; jobs = []
    for n, py in (("official", pinned if pinned.exists() else None), ("modern", Path(sys.executable))):
        if py and not (d / f"{n}.parquet").exists(): jobs.append(subprocess.Popen([str(py), "-c", code, str(d / f"{n}.parquet")], cwd=ROOT, env=env))
    if any(j.wait() for j in jobs): raise RuntimeError("wearable baseline failed")
    return {n: pd.read_parquet(d / f"{n}.parquet") for n in ("official", "modern") if (d / f"{n}.parquet").exists()}


def camera(run="budget1080", dest="oof"):
    fs = sorted((RUNS / dest / run).glob("fold_*.parquet")); return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def by_fold(D, col):
    return {int(f): summarise(g.y, g[col]) for f, g in D.groupby("fold")}


def score_frame(D, col):
    r = by_fold(D, col); pooled = summarise(D.y, D[col]); m = fold_mean(r)
    return dict(macro_f1=m, fold_sd=float(np.std([v["macro_f1"] for v in r.values()])), class_f1={c: float(np.mean([v["f1"][c] for v in r.values()])) for c in CLASSES},
                coverage=float((D[col] > 0).mean()), n=len(D), pooled_macro_f1=pooled["macro_f1"], confusion=pooled["confusion"], support=pooled["support"],
                folds={k: dict(macro_f1=v["macro_f1"], coverage=v["coverage"], f1=v["f1"], support=v["support"], absent=v["absent"]) for k, v in r.items()})


def roster(pred):
    """All eligible cow-times, joined with the camera's one answer; fold comes from the test segment, not from predictions."""
    G = grid(); test = {r["test"][0]: f for f, r in folds().items()}; T = G[G.y > 0].copy(); T["fold"] = T.chunk.map(test); T["seg"] = T.group * 10 + T.chunk
    T["cam"] = align(T, pred); T = T.merge(pred[["t", "cow", "source", "age", "never", "conf", "post", "x1", "y1", "x2", "y2"]], on=["t", "cow"], how="left", suffixes=("", "_p"))
    T["cam_obs"] = np.where(T.source == "observed", T.cam, 0); return T


def identity(T, profile="budget1080", files=None):
    """Boxes from human labels are used here to grade detection and identity, never to score behaviour."""
    from .crops import label_boxes
    from .associate import iou
    V = label_boxes(T[T.visible][["t", "cow", "x", "y_", "w", "h", "visible", "fold", "y"]], profile); det = pd.concat([pd.read_parquet(p) for p in files or sorted((RUNS / "oof" / profile).glob("det_*.parquet"))])
    det = {t: g[["x1", "y1", "x2", "y2"]].to_numpy() for t, g in det[det.conf >= .25].groupby("t")}; hit = np.zeros(len(V), bool); extra = 0
    for t, g in V.groupby("t"):
        if t in det:
            M = iou(g[["x1", "y1", "x2", "y2"]].to_numpy(), det[t]); hit[g.index] = M.max(1) > .5; extra += int((M.max(0) < .3).sum())
    P = T[T.source == "observed"][["t", "cow", "x1", "y1", "x2", "y2"]]; A = V[["t", "cow", "x1", "y1", "x2", "y2"]].merge(P, on="t", suffixes=("", "_p"))
    x = np.minimum(A.x2, A.x2_p) - np.maximum(A.x1, A.x1_p); y = np.minimum(A.y2, A.y2_p) - np.maximum(A.y1, A.y1_p); i = x.clip(lower=0) * y.clip(lower=0)
    A["iou"] = i / ((A.x2 - A.x1) * (A.y2 - A.y1) + (A.x2_p - A.x1_p) * (A.y2_p - A.y1_p) - i); A = A[A.iou > .5].sort_values("iou").drop_duplicates(["t", "cow"], keep="last")
    ok = A.cow == A.cow_p; A = A.sort_values(["cow", "t"]); sw = int(((A.cow == A.cow.shift()) & (A.t - A.t.shift() <= 60) & (A.cow_p != A.cow_p.shift())).sum())
    Z = V.merge(A[["t", "cow", "cow_p"]], on=["t", "cow"], how="left"); Z["right"] = Z.cow_p == Z.cow
    return dict(visible_cow_times=len(V), detection_recall=float(hit.mean()), id_accuracy_given_match=float(ok.mean()), correctly_identified=float(Z.right.mean()), identity_switches=sw, unmatched_detections=extra,
                duplicate_ids=0, by_class={CLASSES[k - 1]: float(v) for k, v in Z.groupby("y").right.mean().items()}, by_cow={int(k): float(v) for k, v in Z.groupby("cow").right.mean().items()})


def minutes(T, S):
    """Interval-weighted minutes: each eligible sample stands for 15 s; nothing is interpolated or extrapolated."""
    rows = []; s = S[["t", "cow", "p"]].rename(columns=dict(p="sens")); U = T.merge(s, on=["t", "cow"], how="left"); G = {"feeding": (3, 4), "drinking": (6,), "lying": (7,), "walking": (1,), "standing": (2,), "licking": (5,)}
    dense = {}
    from .truth import BEHAV
    span = sorted((T.t.min(), T.t.max()))
    for c in COWS:
        d = pd.read_csv(BEHAV / f"C{c:02d}_0725.csv"); dense[c] = d[(d.timestamp >= span[0]) & (d.timestamp < span[1] + 15)].behavior
    for c, g in U.groupby("cow"):
        z = (g.source != "observed").to_numpy(); t = g.t.to_numpy(); best = run = 0
        for k in range(len(z)):
            run = run + 15 if z[k] and (k == 0 or t[k] - t[k - 1] <= 15) else (15 if z[k] else 0); best = max(best, run)
        for n, ks in G.items():
            h = g.y.isin(ks).sum() / 4; rows.append(dict(cow=int(c), activity=n, human_min=h, human_dense_min=float(dense[c].isin(ks).sum() / 60), camera_min=g.cam.isin(ks).sum() / 4, camera_inferred_min=(g.cam.isin(ks) & (g.source == "inferred")).sum() / 4,
                sensor_min=(g.sens.isin(ks).sum() / 4 if c in TAGGED else np.nan), unaccounted_min=(g.cam == 0).sum() / 4, sensor_unaccounted_min=((g.sens.fillna(0) == 0).sum() / 4 if c in TAGGED else np.nan), longest_blind_min=best / 60, window_min=len(g) / 4))
    M = pd.DataFrame(rows); M["camera_abs_err"] = (M.camera_min - M.human_min).abs(); M["sensor_abs_err"] = (M.sensor_min - M.human_min).abs(); M["sampling_err"] = (M.human_min - M.human_dense_min).abs(); return M


def evaluate(run="budget1080", reps=4000, log=print):
    t0 = time.time(); REPORTS.mkdir(parents=True, exist_ok=True); P = camera(run); have = sorted(P.fold.unique().tolist()) if len(P) else []
    if have != [1, 2, 3, 4, 5]:
        v = verdict(synthetic=SYNTHETIC); json.dump(dict(verdict=v, folds_present=have), open(REPORTS / "metrics.json", "w"), indent=1); log("incomplete folds", have); return v
    T = roster(P); W = wearable_predictions(); ref = "official" if "official" in W else "modern"
    J = T[T.cow.isin(TAGGED)]
    for n, w in W.items(): J = J.merge(w[["t", "cow", "p", "ok"]].rename(columns={"p": "s_" + n, "ok": "ok_" + n}), on=["t", "cow"], how="left", validate="one_to_one")
    C = J[J["ok_" + ref].astype(bool)].copy(); vis = T.visible
    out = dict(run=run, B_all16=score_frame(T, "cam"), B_tagged10=score_frame(T[T.cow.isin(TAGGED)], "cam"), B_observed_only=score_frame(T, "cam_obs"), B_visible_only_diagnostic=score_frame(T[vis], "cam"),
               C_camera=score_frame(C, "cam"), C_sensor=score_frame(C, "s_" + ref), C_excluded_rows=int(len(J) - len(C)), C_excluded_by_cow={int(k): int(v) for k, v in J[~J["ok_" + ref].astype(bool)].groupby("cow").size().items()},
               fullgrid_camera=score_frame(J, "cam"), fullgrid_sensor=score_frame(J, "s_" + ref), sources={k: float(v) for k, v in T.source.value_counts(normalize=True).items()})
    if "modern" in W and ref != "modern": out["C_sensor_modern_sklearn"] = score_frame(C, "s_modern")
    c = C.rename(columns=dict(cam="a")); c["b"] = c["s_" + ref]; out["bootstrap"] = {b: paired_bootstrap(c, b, reps) for b in (15, 30, 60)}
    if "C_sensor_modern_sklearn" in out: c["b"] = c.s_modern; out["bootstrap_modern"] = paired_bootstrap(c, 30, reps)
    b = T.rename(columns=dict(cam="a")); b["b"] = b.a; out["B_ci"] = paired_bootstrap(b, 30, 2000)["a_ci"]
    out["leave_one_cow_out"] = {int(k): dict(camera=(x := score_frame(C[C.cow != k], "cam")["macro_f1"]), sensor=(y := score_frame(C[C.cow != k], "s_" + ref)["macro_f1"]), delta=x - y) for k in TAGGED}
    out["identity"] = identity(T); M = minutes(T, W[ref])
    fz, why = frozen_state(); ck = json.loads((RUNS / "checks.json").read_text()) if (RUNS / "checks.json").exists() else {}
    comp = abs(out["C_sensor"]["macro_f1"] - 0.737) < 0.0015
    out["verdict"] = verdict(out["B_all16"]["macro_f1"], out["C_camera"]["macro_f1"], out["C_sensor"]["macro_f1"], folds_complete=True, comparator_verified=comp and ref == "official", frozen=fz,
                             leakage_ok=bool(ck.get("leakage")), alignment_ok=bool(ck.get("alignment")), synthetic=SYNTHETIC, delta_ci=out["bootstrap"][30]["delta_ci"])
    out["frozen_problems"] = why; out["delta"] = out["C_camera"]["macro_f1"] - out["C_sensor"]["macro_f1"]
    (REPORTS / "metrics.json").write_text(json.dumps(out, indent=1, default=float)); T.to_parquet(RUNS / "oof/roster.parquet"); C.to_parquet(RUNS / "oof/paired.parquet"); M.to_csv(REPORTS / "farmer_minutes.csv", index=False, float_format="%.2f")
    pd.DataFrame([dict(comparison=k, fold=f, behaviour=b, f1=v["f1"][b], support=v["support"][b]) for k in ("B_all16", "C_camera", "C_sensor") for f, v in out[k]["folds"].items() for b in CLASSES]).to_csv(REPORTS / "per_class.csv", index=False, float_format="%.4f")
    cow = [dict(cow=int(k), n=len(g), camera_macro_f1=summarise(g.y, g.cam)["macro_f1"], camera_accuracy=float((g.cam == g.y).mean()), camera_coverage=float((g.cam > 0).mean()), visible=float(g.visible.mean()), identified=out["identity"]["by_cow"].get(int(k))) for k, g in T.groupby("cow")]
    s = {int(k): float((g["s_" + ref] == g.y).mean()) for k, g in C.groupby("cow")}; [r.update(sensor_accuracy=s.get(r["cow"])) for r in cow]; pd.DataFrame(cow).to_csv(REPORTS / "per_cow.csv", index=False, float_format="%.4f")
    log(f"[evaluate] B {out['B_all16']['macro_f1']:.4f}  C cam {out['C_camera']['macro_f1']:.4f}  sensor {out['C_sensor']['macro_f1']:.4f}  tier {out['verdict']['tier']}  ({time.time()-t0:.0f}s)"); return out
