"""v2 input: other days from the same camera. Nobody labelled them, so they can teach only through the camera model's own labels.

Camera 1 only, with the same fixed region mask and budget profile as every other frame. No human label, sensor or other
camera is read here.
"""
from __future__ import annotations
import sys
from .burst import _Split, _ledger, pull, room, toc
from .common import DATA

DAYS = ("0723", "0724", "0726")      # nearest full days on both sides of the labelled one (25 July)
EVERY = 60                           # seconds between frames
OUT = DATA / "frames/days1080"


def listing(day):
    from .fetch import BASE
    u = [f"{BASE}1s_interval_images/{day}_cam_1.zip.part.{x}" for x in ("aa", "ab")]; S = _Split(u); return S, toc(S, DATA / f"manifests/day_{day}.toc.json"), u[0][:-2] + "aa+ab"


def fetch(days=DAYS, every=EVERY, log=print):
    """Resumable. Raw frames are never written to disk."""
    for d in days:
        S, L, src = listing(d); todo = [m for t, m in sorted(L.items()) if t % every == 0 and not (OUT / f"{t}.jpg").exists()]; need = sum(m["csize"] for m in todo)
        log(f"[days] {d}: {len(L)} seconds in the archive, {len(todo)} to fetch, {need/1e9:.2f} GB; {_ledger(0)/1e9:.2f} GB used so far", flush=True)
        if todo: room(need); pull(S, todo, OUT, DATA / "manifests/days.csv", src, "camera 1, unlabelled day", log=log)
    log(f"[days] done; total transferred {_ledger(0)/1e9:.2f} GB", flush=True)


if __name__ == "__main__": fetch(tuple(sys.argv[1:]) or DAYS)
