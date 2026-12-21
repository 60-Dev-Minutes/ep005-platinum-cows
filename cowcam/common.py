"""Paths, constants, clocks and fold definitions shared by every stage."""
from __future__ import annotations
import hashlib, json, os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("COWCAM_HOME", ROOT)).resolve()      # synthetic runs live in their own home
DATA, RUNS, REPORTS = HOME / "data", HOME / "runs", HOME / "reports"
SYNTHETIC = (HOME / "SYNTHETIC").exists()
RAW = DATA / "raw"
TZ = ZoneInfo("America/Chicago")
CAM = 1
COWS = list(range(1, 17))
TAGGED = list(range(1, 11))
CLASSES = ["walking", "standing", "feeding_up", "feeding_down", "licking", "drinking", "lying"]
MISSING = 0            # "no answer" code; behaviours are 1..7 as in the raw labels
STEP = 15              # nominal seconds between annotated frames
SPLIT_FILE = ROOT / "configs" / "official_split_s2.json"


def unix(s: str) -> int:
    return int(datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ).timestamp())


def local(t: int) -> str:
    return datetime.fromtimestamp(int(t), TZ).strftime("%H:%M:%S")


def split_config():
    return json.loads(SPLIT_FILE.read_text())


def segment_ranges():
    """{(group, chunk): (start, end)} half-open unix ranges, exactly as released."""
    c = split_config()
    return {(g, int(k)): (unix(a), unix(b)) for g in (1, 2) for k, (a, b) in c[f"group_{g}"].items()}


def segment_of(ts):
    """Returns (group, chunk) arrays; 0 where a timestamp belongs to no segment."""
    ts = np.asarray(ts); g = np.zeros(len(ts), int); c = np.zeros(len(ts), int)
    for (gg, cc), (a, b) in segment_ranges().items():
        m = (ts >= a) & (ts < b); g[m] = gg; c[m] = cc
    return g, c


def folds():
    return {int(k.split("_")[1]): {r: [int(x) for x in v[r]] for r in ("train", "val", "test")}
            for k, v in split_config()["folds"].items()}


def frame_times(image_dir):
    return sorted(int(p.name[:10]) for p in Path(image_dir).glob("*.jpg"))


def sha(obj) -> str:
    if isinstance(obj, Path):
        return hashlib.sha256(obj.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def device():
    d = os.environ.get("COWCAM_DEVICE")
    if d: return d
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
