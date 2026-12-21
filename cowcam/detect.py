"""Single-class cow detector, trained per segment set on degraded frames only."""
from __future__ import annotations
import json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from .common import DATA, RUNS, ROOT, SYNTHETIC, segment_of, device as pick_device

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
CFG = dict(imgsz=960, epochs=12, batch=16, stride=2, lr0=0.002, weights="yolo11s.pt", conf=0.05, iou=0.75)


def name(chunks):
    return "".join(map(str, sorted(chunks)))


def train(chunks, root="yolo", out="det", cfg=None, device=None):
    cfg = {**CFG, **(cfg or {})}; device = device or pick_device()
    dst = RUNS / out / name(chunks); w = dst / "best.pt"
    if w.exists():
        return w
    dst.mkdir(parents=True, exist_ok=True)
    if SYNTHETIC:                      # drawn shapes on grey: colour blobs stand in for a trained detector
        w.write_bytes(b""); return w
    from ultralytics import YOLO
    img = DATA / root / "images"
    ts = np.array(sorted(int(p.stem) for p in img.glob("*.jpg")))
    ts = ts[np.isin(segment_of(ts)[1], list(chunks))][::cfg["stride"]]
    (dst / "train.txt").write_text("\n".join(str(img / f"{t}.jpg") for t in ts))
    (dst / "data.yaml").write_text(f"path: {dst}\ntrain: {dst/'train.txt'}\nval: {dst/'train.txt'}\nnames:\n  0: cow\n")
    t0 = time.time()
    m = YOLO(str(ROOT / ".cache/weights" / cfg["weights"]))
    # No early stopping and no validation pass: the recipe is fixed-length, last epoch wins.
    m.train(data=str(dst / "data.yaml"), imgsz=cfg["imgsz"], epochs=cfg["epochs"], batch=cfg["batch"], device=device, val=False,
            optimizer="AdamW", lr0=cfg["lr0"], lrf=0.05, warmup_epochs=1, cos_lr=True, seed=0, deterministic=False, workers=8, plots=False,
            project=str(dst), name="u", exist_ok=True, verbose=False, close_mosaic=4, scale=0.3, degrees=0, hsv_v=0.4, amp=False, cache="ram")
    os.replace(dst / "u/weights/last.pt", w)
    (dst / "meta.json").write_text(json.dumps(dict(chunks=sorted(chunks), n=len(ts), cfg=cfg, seconds=time.time() - t0), indent=1))
    return w


def predict(weights, frames, imgsz=None, device=None, batch=16):
    """frames: list of paths. Returns boxes in pixels of the frame it was given."""
    if SYNTHETIC:
        from .synthetic import blobs
        return blobs(frames)
    from ultralytics import YOLO
    device = device or pick_device(); m = YOLO(str(weights)); rows = []
    for i in range(0, len(frames), batch):
        b = frames[i:i + batch]
        for p, r in zip(b, m.predict([str(x) for x in b], imgsz=imgsz or CFG["imgsz"], conf=CFG["conf"], iou=CFG["iou"], device=device, verbose=False)):
            xy = r.boxes.xyxy.cpu().numpy(); s = r.boxes.conf.cpu().numpy(); t = int(Path(p).name[:10])
            rows += [(t, *map(float, q), float(c)) for q, c in zip(xy, s)]
    return pd.DataFrame(rows, columns=["t", "x1", "y1", "x2", "y2", "conf"])
