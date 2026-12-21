"""Fold-local selection, fitting, label-blind test inference."""
from __future__ import annotations
import argparse, json, time
import joblib
import numpy as np
import pandas as pd
from . import associate, behave, temporal
from .common import CAM, COWS, RUNS, folds, frame_times, local, segment_of, sha
from .degrade import frame_dir
from .stages import WH, detect, infer_net, plan, tag, train_net

ASSOC = [dict(alpha=a, lam=l, tau=t, conf=c, eps=e, beta=b) for a in (0.5, 0.8) for l in (0.5, 1.0) for t in (0.2, 0.35) for c in (0.25, 0.4) for e in (0.01, 0.03) for b in (0.0,)]
MODELS = {"lgbm_p15": dict(power=0.15), "lgbm_p3": dict(power=0.3), "lgbm_p5": dict(power=0.5), "lgbm_p3_l31": dict(power=0.3, params=dict(num_leaves=31, min_data_in_leaf=30)),
          "lgbm_p3_nolag": dict(power=0.3, drop=("p_walk_", "p_stand_", "p_fup_", "p_fdn_", "p_lick_", "p_drink_", "p_lie_", "vis_", "step_", "e5_", "e9_"))}


def clock(profile, chunk):
    ts = np.array(frame_times(frame_dir(profile))); g, c = segment_of(ts); m = c == chunk
    return ts[m].tolist(), (g[m] * 10 + c[m])


ENSEMBLES = ("single", "mean4")


def need_vision(fold, profile="budget1080", net="", det=""):
    """Network outputs the selection needs; computed in a separate PyTorch process if missing (never next to LightGBM)."""
    import subprocess, sys
    cross, tr, val, _ = plan(fold); jobs = [(cross[c], cross[c], c) for c in tr] + [(tr, tr, val)] + [(w, tr, val) for w in cross.values()]
    miss = [j for j in jobs if not (RUNS / f"net{net}" / tag(j[0]) / f"pred_{profile}_d{tag(j[1])}_{j[2]}.npz").exists()]
    if miss:
        code = f"from cowcam.stages import infer_net\nif __name__=='__main__':\n" + "".join(f"    infer_net({profile!r},{a},{b},{c},{net!r},{det!r})\n" for a, b, c in miss)
        subprocess.run([sys.executable, "-c", code], check=True)
    return jobs


def outputs(fold, profile="budget1080", net="", det="", ensemble="single"):
    """{chunk: (detections, id logp, beh logp)}. Training segments always come from the one network that never saw them."""
    need_vision(fold, profile, net, det); cross, tr, val, _ = plan(fold); o = {}
    for c in tr:
        w = cross[c]; I, B, _ = infer_net(profile, w, w, c, net, det); o[c] = (detect(profile, w, c, det), I, B)
    Z = [infer_net(profile, w, tr, val, net, det) for w in [tr, *(cross.values() if ensemble == "mean4" else [])]]
    o[val] = (detect(profile, tr, val, det), np.mean([z[0] for z in Z], 0), np.mean([z[1] for z in Z], 0)); return o


def match(asg, det, L):
    """Fraction of visible eligible cow-times whose assigned box is really that cow, and wrong assignments."""
    a = asg.merge(det[["x1", "y1", "x2", "y2"]], left_on="det", right_index=True).merge(L, on=["t", "cow"], how="outer", suffixes=("", "_g"))
    x = np.minimum(a.x2, a.x2_g) - np.maximum(a.x1, a.x1_g); y = np.minimum(a.y2, a.y2_g) - np.maximum(a.y1, a.y1_g); i = x.clip(lower=0) * y.clip(lower=0)
    u = (a.x2 - a.x1) * (a.y2 - a.y1) + (a.x2_g - a.x1_g) * (a.y2_g - a.y1_g) - i; ok = (i / u > .5).sum()
    return ok / a.x1_g.notna().sum(), ok / max(1, a.x1.notna().sum())


def priors(Y, profile, chunks, cross):
    """Place prior for each scored segment from training labels it is entitled to (cross-fitted inside training)."""
    from .associate import place_prior
    from .crops import label_boxes
    B = label_boxes(Y[Y.chunk.isin(chunks)], profile); return {c: place_prior(B[B.chunk.isin(w)], WH[profile]) for c, w in cross.items()}


def build(o, profile, chunks, assoc, pri):
    keys, X = [], []
    for c in chunks:
        ts, seg = clock(profile, c); k, x, cols = behave.table(o[c][0], o[c][1], o[c][2], ts, seg, WH[profile], assoc, pri[c]); k["chunk"] = c; keys.append(k); X.append(x)
    return pd.concat(keys, ignore_index=True), np.concatenate(X), cols


def rows_for_training(k, Y, purge=behave.PURGE):
    y = k[["t", "cow"]].merge(Y[["t", "cow", "y"]], on=["t", "cow"], how="left").y.fillna(0).astype(int).to_numpy()
    g = k.groupby("seg").t; edge = (k.t - g.transform("min") >= purge) & (g.transform("max") - k.t >= purge)
    return y, (y > 0) & edge.to_numpy()


def select(fold, profile="budget1080", net="", det="", assoc_grid=None, models=None, out="final", log=print):
    """Automated and identical in every fold. Reads train and val labels only."""
    from .crops import label_boxes
    from .truth import dev
    d = RUNS / out / f"fold_{fold}"; f = d / "model.joblib"
    if f.exists(): return json.loads((d / "selection.json").read_text())
    t0 = time.time(); cross, tr, val, _ = plan(fold); o = outputs(fold, profile, net, det); o4 = outputs(fold, profile, net, det, "mean4"); Yt, Yv = dev(fold, "train"), dev(fold, "val"); Y = pd.concat([Yt, Yv])
    pri = priors(Yt, profile, tr, {**cross, val: tr})
    L = label_boxes(Yv[Yv.y > 0], profile)[["t", "cow", "x1", "y1", "x2", "y2"]]; ts, seg = clock(profile, val); A = []
    for a in assoc_grid or ASSOC:
        r, p = match(associate.run(o[val][0], o[val][1], ts, seg, prior=pri[val], WH=WH[profile], **a), o[val][0], L); A.append(dict(params=a, recall=r, precision=p, f1=2 * r * p / (r + p + 1e-9)))
    A.sort(key=lambda r: -r["f1"]); assoc = A[0]["params"]
    kt, Xt, cols = build(o, profile, tr, assoc, pri); yt, use = rows_for_training(kt, Y); V = {}
    for ens, oo in (("single", o), ("mean4", o4)):
        kv, Xv, _ = build(oo, profile, [val], assoc, pri); yv, _ = rows_for_training(kv, Y); V[ens] = (kv, Xv, yv, yv > 0)
    R, fitted = [], {}
    def try_(name, m):
        for ens, (kv, Xv, yv, e) in V.items():
            if m is None:
                P = Xv[:, [cols.index("p_" + n) for n in temporal.BEH]]; P = np.where(np.isnan(P), np.eye(7)[6], P)
            else: P = m.proba(Xv)
            for T in behave.TIMEOUTS:
                q = behave.decide(kv, P, T).p.to_numpy()[e]; R.append(dict(model=name, ensemble=ens, timeout=T, macro_f1=float(behave.macro(yv[e], q)), coverage=float((q > 0).mean())))
        fitted[name] = m
    try_("frame_only", None)
    for n, kw in (models or MODELS).items():
        m = behave.Booster(**kw).fit(Xt[use], yt[use], kt.chunk.to_numpy()[use], cols); try_(n, m); log(f"  fold {fold} {n}: oof {m.oof_score:.3f} val {max(r['macro_f1'] for r in R if r['model']==n):.3f}", flush=True)
    R.sort(key=lambda r: (-round(r["macro_f1"], 4), -r["coverage"], r["timeout"], r["ensemble"] != "single")); best = R[0]
    s = dict(fold=fold, profile=profile, assoc=assoc, assoc_ranking=A[:5], chosen=best, ranking=R, seconds=time.time() - t0, net=net, det=det)
    d.mkdir(parents=True, exist_ok=True); joblib.dump(dict(model=fitted[best["model"]], cols=cols, assoc=assoc, prior=pri[val], timeout=best["timeout"], name=best["model"], ensemble=best["ensemble"], fold=fold, profile=profile, net=net, det=det), f)
    (d / "selection.json").write_text(json.dumps(s, indent=1)); return s


def apply(M, det, I, B, ts, seg, wh):
    k, X, cols = behave.table(det, I, B, ts, seg, wh, M["assoc"], M.get("prior")); assert cols == M["cols"]
    if M["model"] is None:
        P = X[:, [cols.index("p_" + n) for n in temporal.BEH]]; P = np.where(np.isnan(P), np.eye(7)[6], P)
    else: P = M["model"].proba(X)
    r = behave.decide(k, P, M["timeout"]); r["det"] = k.det
    b = det[["x1", "y1", "x2", "y2"]].to_numpy(); j = r.det.to_numpy()
    for i, n in enumerate(["x1", "y1", "x2", "y2"]): r[n] = np.where(j >= 0, b[np.maximum(j, 0), i] if len(b) else np.nan, np.nan)
    return r


def _paths(fold, run, dest):
    d = RUNS / dest / run; d.mkdir(parents=True, exist_ok=True); return d / f"fold_{fold}.parquet", d / f"vision_{fold}.npz", d / f"det_{fold}.parquet"


def vision(fold, out="final", run="budget1080", frames_profile=None, dest="oof"):
    """Test segment, images and network weights only (PyTorch process)."""
    from . import cropnet as N, detect as D
    c = json.loads((RUNS / out / f"fold_{fold}/selection.json").read_text()); fp = frames_profile or c["profile"]; r = folds()[fold]; _, fz, fd = _paths(fold, run, dest)
    if fz.exists(): return fz
    ts, _ = clock(fp, r["test"][0]); P = {int(p.name[:10]): p for p in frame_dir(fp).glob("*.jpg")}; fr = {t: P[t] for t in ts}; t0 = time.time(); w = tag(r["train"])
    det = D.predict(RUNS / f"det{c['det']}" / w / "best.pt", list(fr.values())).sort_values(["t", "x1"], ignore_index=True); t1 = time.time()
    nets = [r["train"]] + ([[x for x in r["train"] if x != k] for k in r["train"]] if c["chosen"].get("ensemble") == "mean4" else [])
    Z = [N.predict(RUNS / f"net{c['net']}" / tag(n) / "model.pt", det, fr, WH=WH.get(fp, WH[c["profile"]])) for n in nets]; I = np.mean([z[0] for z in Z], 0); B = np.mean([z[1] for z in Z], 0); t2 = time.time()
    det.to_parquet(fd); np.savez(fz, I=I, B=B, frames=len(ts), sec_detect=t1 - t0, sec_net=t2 - t1); return fz


def infer(fold, out="final", run="budget1080", frames_profile=None, dest="oof"):
    """Causal identity filter and behaviour decision on saved vision outputs (LightGBM process, no GPU)."""
    M = joblib.load(RUNS / out / f"fold_{fold}/model.joblib"); prof = M["profile"]; fp = frames_profile or prof; f, fz, fd = _paths(fold, run, dest)
    if f.exists(): return f
    ts, seg = clock(fp, folds()[fold]["test"][0]); z = np.load(fz); det = pd.read_parquet(fd); t2 = time.time()
    r = apply(M, det, z["I"], z["B"], ts, seg, WH.get(fp, WH[prof])); t3 = time.time()
    r.insert(0, "run", run); r.insert(1, "fold", fold); r.insert(2, "camera", CAM); r["local"] = [local(t) for t in r.t]; r.to_parquet(f)
    f.with_suffix(".json").write_text(json.dumps(dict(sha256=sha(f), frames=len(ts), detections=len(det), sec_detect=float(z["sec_detect"]), sec_net=float(z["sec_net"]), sec_temporal=t3 - t2)))
    return f


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("stage", choices=["vision", "infer"]); a.add_argument("fold", type=int); a.add_argument("--out", default="final"); a.add_argument("--run", default="budget1080"); a.add_argument("--frames"); a.add_argument("--dest", default="oof")
    v = a.parse_args(); print({"vision": vision, "infer": infer}[v.stage](v.fold, v.out, v.run, v.frames, v.dest))
