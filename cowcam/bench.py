"""Speed and memory, one frame at a time, as a camera would deliver them. Validation frames; fold 1 networks; no labels."""
from __future__ import annotations
import json, os, resource, time
import cv2
import numpy as np
from .common import REPORTS, ROOT, RUNS


def run(n=60, log=print):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    import pandas as pd, torch
    from ultralytics import YOLO
    from . import cropnet as N, detect as D
    from .crops import cut
    from .jobs import gpu
    from .stages import frames_for, plan, tag
    _, tr, val, _ = plan(1); fr = list(frames_for("budget1080", [val]).items())[::12][:n + 15]; dev = N.pick_device(); a, b, k = [], [], []
    with gpu("bench"):
        det = YOLO(str(RUNS / f"det/{tag(tr)}/best.pt")); net, cfg, WH = N.load(RUNS / f"net/{tag(tr)}/model.pt", dev)
        for t, p in fr:
            im = cv2.imread(str(p)); t0 = time.perf_counter(); r = det.predict(im, imgsz=D.CFG["imgsz"], conf=D.CFG["conf"], iou=D.CFG["iou"], device=dev, verbose=False)[0].boxes.xyxy.cpu().numpy(); t1 = time.perf_counter()
            if len(r) == 0: continue      # nothing to name in this frame
            N._fwd(net, cfg, WH, pd.DataFrame(r, columns=["x1", "y1", "x2", "y2"]), np.stack([cut(im, q) for q in r]), dev); a.append(t1 - t0); b.append(time.perf_counter() - t1); k.append(len(r))
        mem = torch.mps.driver_allocated_memory() / 1e9 if dev == "mps" else None
    a, b = np.array(a[5:]), np.array(b[5:]); out = dict(frames=len(a), boxes_per_frame=float(np.mean(k)), detect_ms=float(np.median(a) * 1e3), name_and_behaviour_ms=float(np.median(b) * 1e3), p95_total_ms=float(np.quantile(a + b, .95) * 1e3), gpu_memory_gb=mem, process_memory_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, weights_mb=sum(f.stat().st_size for f in (RUNS / f"det/{tag(tr)}/best.pt", RUNS / f"net/{tag(tr)}/model.pt")) / 1e6, machine="Apple M4 Max, other jobs may have been running")
    (REPORTS / "speed.json").write_text(json.dumps(out, indent=1)); log(out)


if __name__ == "__main__": run()
