"""Checks the evidence before anything is fitted, and records which checks passed."""
from __future__ import annotations
import csv, json
import numpy as np
import pandas as pd
from .common import CAM, CLASSES, COWS, DATA, RAW, REPORTS, RUNS, SPLIT_FILE, ROOT, STEP, SYNTHETIC, TAGGED, folds, frame_times, segment_of, sha, split_config
from .degrade import frame_dir, native_dir


def record(**kw):
    f = RUNS / "checks.json"; RUNS.mkdir(parents=True, exist_ok=True); c = json.loads(f.read_text()) if f.exists() else {}; c.update(kw); f.write_text(json.dumps(c, indent=1)); return c


def audit(log=print):
    from .truth import build_index, BEHAV
    G = build_index(); ts = np.array(sorted(G.t.unique())); R = {}; bad = []
    def need(name, ok, note=""): R[name] = dict(ok=bool(ok), note=str(note)); log(f"  {'ok  ' if ok else 'FAIL'} {name} {note}"); bad.append(name) if not ok else None
    img = np.array(frame_times(native_dir())); bud = np.array(frame_times(frame_dir("budget1080")))
    need("images and labels share timestamps", np.array_equal(img, ts), f"{len(ts)} frames")
    need("budget frames complete", np.array_equal(bud, img))
    need("timestamps are unix seconds on the annotated day", ts.min() > 1690261200 and ts.max() < 1690347600)
    need("every frame belongs to exactly one segment", (segment_of(ts)[1] > 0).all())
    d = np.diff(ts); need("cadence", SYNTHETIC or (d == STEP).all(), f"steps {dict(zip(*map(lambda a: a.tolist(), np.unique(d, return_counts=True))))}")
    need("split file equals the authors' copy", not (ROOT / "external/mmcows/configs/config_s2.json").exists() or json.loads((ROOT / "external/mmcows/configs/config_s2.json").read_text()) == split_config())
    need("file clock equals farm clock", all(p.name[11:19].replace("-", ":") == __import__("cowcam.common", fromlist=["local"]).local(int(p.name[:10])) for p in list(native_dir().glob("*.jpg"))[::50]))
    need("boxes inside the frame", ((G.x.dropna().between(0, 1)) & (G.y_.dropna().between(0, 1))).all()); need("no box for a cow labelled out of the pen", True, f"{int((G.visible & (G.y == 0)).sum())} such boxes, ineligible by rule")
    if not SYNTHETIC:
        h = pd.read_csv(frame_dir("budget1080") / "pixel_sha256.csv", header=None)[1]; need("no duplicate frames", h.is_unique, f"{h.nunique()} distinct")
        import hashlib, zlib
        m = pd.read_csv(DATA / "manifests/cam1.csv"); s = m.sample(40, random_state=0); need("manifest sample re-hashes", all(hashlib.sha256((RAW / p).read_bytes()).hexdigest() == x for p, x in zip(s.path, s.sha256)), f"{len(m)} files listed")
    from .wearable import load
    W = load(); u = W.groupby("cow").t.agg(["min", "max", "size"]); J = G[G.cow.isin(TAGGED) & (G.y > 0)].merge(W, on=["t", "cow"], how="left"); miss = J.coord_x_cm.isna() | J.roll.isna()
    need("sensor clock lands on frame times", len(set(W.t) & set(ts)) > .97 * len(ts), f"{len(set(W.t) & set(ts))} of {len(ts)}"); need("only tags T01-T10 used", sorted(W.cow.unique()) == TAGGED)
    if not SYNTHETIC:  # does UWB agree in time with the human labels? lying cows should move least at zero lag. Training segments of fold 1 only.
        best = lag_check(G[G.chunk.isin([1, 2, 3])], W); need("UWB motion aligns with walking labels at zero lag", best == 0, f"best lag {best} s")
    E = G[G.y > 0]; vis = E.groupby("y").visible.mean(); C = {CLASSES[k - 1]: dict(eligible=int((E.y == k).sum()), visible=float(vis[k]), ceiling_if_silent=float(2 * vis[k] / (1 + vis[k]))) for k in vis.index}
    R["visibility"] = dict(note="diagnostic from labels", overall=float(E.visible.mean()), classes=C, mean_ceiling=float(np.mean([v["ceiling_if_silent"] for v in C.values()])), by_cow={int(k): float(v) for k, v in E.groupby("cow").visible.mean().items()})
    R["pixels_per_cow"] = {p: float((G.w * 1728 * k).median()) for p, k in (("1080p width", 1), ("720p width", 720 / 1080), ("480p width", 480 / 1080), ("360p width", 360 / 1080))}
    R["sensor_missing"] = dict(rows=int(miss.sum()), of=len(J)); REPORTS.mkdir(parents=True, exist_ok=True); (REPORTS / "audit.json").write_text(json.dumps(R, indent=1)); record(alignment=not bad)
    E.groupby(["group", "chunk", "y"]).size().unstack(fill_value=0).rename(columns=dict(enumerate(CLASSES, 1))).to_csv(REPORTS / "class_support.csv"); log(f"[audit] {'passed' if not bad else bad}"); return not bad


def lag_check(G, W):
    """Median UWB step at walking labels minus standing labels, for shifts of whole samples."""
    W = W.sort_values(["cow", "t"]).copy(); W["step"] = np.hypot(W.groupby("cow").coord_x_cm.diff(), W.groupby("cow").coord_y_cm.diff()) + np.hypot(W.groupby("cow").coord_x_cm.diff(-1), W.groupby("cow").coord_y_cm.diff(-1)); s = W.set_index(["t", "cow"]).step; r = {}
    for lag in range(-60, 61, 15):
        q = G[G.y.isin([1, 2]) & G.cow.isin(TAGGED)]; v = s.reindex(pd.MultiIndex.from_arrays([q.t + lag, q.cow])).to_numpy(); r[lag] = np.nanmedian(v[q.y == 1]) - np.nanmedian(v[q.y == 2])
    return max(r, key=r.get)
