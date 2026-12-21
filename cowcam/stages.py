"""Resumable GPU stages. Every artefact is written once; reruns skip finished work."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from .common import DATA, RUNS, folds, frame_times, segment_of
from .degrade import frame_dir

from .degrade import PROFILES
WH = {"native": (4480, 2800), **{k: tuple(v["size"]) for k, v in PROFILES.items()}}


def tag(chunks): return "".join(map(str, sorted(chunks)))


def frames_for(profile, chunks):
    P = {int(p.name[:10]): p for p in frame_dir(profile).glob("*.jpg")}
    ts = np.array(sorted(P)); ts = ts[np.isin(segment_of(ts)[1], list(chunks))]
    return {int(t): P[int(t)] for t in ts}


def detect(profile, train_chunks, chunk, suffix="", frames=None, root=None):
    """Boxes from detector(train_chunks) on one segment id."""
    out = RUNS / f"det{suffix}" / tag(train_chunks) / f"boxes_{profile}_{chunk}.parquet"
    if out.exists(): return pd.read_parquet(out)
    from . import detect as D
    fr = frames or frames_for(profile, [chunk]); d = D.predict(RUNS / f"det{suffix}" / tag(train_chunks) / "best.pt", list(fr.values()))
    d = d.sort_values(["t", "x1"], ignore_index=True); d.to_parquet(out); return d


def train_net(profile, chunks, cfg=None, suffix=""):
    from . import cropnet as N
    d = pd.read_parquet(DATA / f"crops/{profile}.parquet"); d["row"] = np.arange(len(d))
    return N.train(d[d.chunk.isin(list(chunks))], DATA / f"crops/{profile}.npy", RUNS / f"net{suffix}" / tag(chunks), WH[profile], cfg)


def infer_net(profile, net_chunks, det_chunks, chunk, suffix="", det_suffix=""):
    f = RUNS / f"net{suffix}" / tag(net_chunks) / f"pred_{profile}_d{tag(det_chunks)}_{chunk}.npz"
    if f.exists():
        z = np.load(f); return z["I"], z["B"], z["Z"]
    from . import cropnet as N          # torch and LightGBM must never share a process (OpenMP clash on macOS)
    det = detect(profile, det_chunks, chunk, det_suffix)
    I, B, Z = N.predict(RUNS / f"net{suffix}" / tag(net_chunks) / "model.pt", det, frames_for(profile, [chunk]))
    np.savez(f, I=I, B=B, Z=Z); return I, B, Z


def plan(fold):
    """Which network scores which development segment: training segments are always scored by a net that never saw them."""
    f = folds()[fold]; tr = f["train"]; return {c: [x for x in tr if x != c] for c in tr}, tr, f["val"][0], f["test"][0]


def dev_fold(fold, profile="budget1080", cfg=None, suffix="", det_suffix="", root="yolo", log=print):
    """Detector and crop network for the fold, plus cross-fitted pairs so every training segment is scored out of sample."""
    from . import detect as D
    cross, tr, val, _ = plan(fold)
    D.train(tr, root=root, out=f"det{det_suffix}"); detect(profile, tr, val, det_suffix)
    train_net(profile, tr, cfg, suffix); infer_net(profile, tr, tr, val, suffix, det_suffix); log("fold model done", time.strftime("%X"), flush=True)
    for c, others in cross.items():
        D.train(others, root=root, out=f"det{det_suffix}"); detect(profile, others, c, det_suffix)
        train_net(profile, others, cfg, suffix); infer_net(profile, others, others, c, suffix, det_suffix); log("cross-fit", others, "->", c, time.strftime("%X"), flush=True)
