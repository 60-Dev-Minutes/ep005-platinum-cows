"""Fingerprints of the pinned inputs, small enough to commit, so a fresh clone can prove it downloaded the same bytes.

`python -m cowcam.digest` compares this machine's manifests with configs/data_digest.json; `write` creates that file.
"""
from __future__ import annotations
import hashlib, json, sys
import pandas as pd
from .common import DATA, ROOT

F = ROOT / "configs/data_digest.json"
SETS = ("cam1", "labels", "sensor", "sensor_weights", "preds", "pilot", "burst")


def digest():
    out = {}
    for n in SETS:
        p = DATA / f"manifests/{n}.csv"
        if p.exists():
            d = pd.read_csv(p).drop_duplicates("path").sort_values("path"); out[n] = dict(files=len(d), bytes=int(d.bytes.sum()), sha256=hashlib.sha256("\n".join(f"{a} {b}" for a, b in zip(d.path, d.sha256)).encode()).hexdigest())
    return out


def check(log=print):
    want, have = json.loads(F.read_text())["sets"], digest(); bad = [n for n in have if n in want and have[n] != want[n]]
    for n in want: log(f"{n:15s} {'not downloaded' if n not in have else 'DIFFERENT' if n in bad else 'identical'}")
    return not bad


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]: F.write_text(json.dumps(dict(note="SHA-256 over sorted 'path sha256' lines of each manifest; no data is included", sets=digest()), indent=1) + "\n"); print(F.read_text())
    elif not check(): raise SystemExit("inputs differ from the ones this result was built on")
