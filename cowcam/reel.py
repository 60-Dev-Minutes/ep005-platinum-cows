"""Deterministic demo reel: examples chosen by fixed rules after scoring, then a scripted browser recording."""
from __future__ import annotations
import json, subprocess, threading
import numpy as np
import pandas as pd
from .common import REPORTS, RUNS, SYNTHETIC, local
from . import demo

RULES = {"opening": "paired cow-time where camera and collar disagree, the camera agrees with the human and is observed; highest camera confidence, then earliest",
         "failure": "observed cow-time where the camera is wrong; highest confidence, then earliest",
         "ordinary": "camera, collar and human all agree; one draw with seed 7"}


def pick():
    if SYNTHETIC:
        d = json.loads((demo.OUT / "data.json").read_text()); n = len(d["t"]); return {k: dict(t=d["t"][n * (i + 1) // 4], cow=i + 2, rule="synthetic") for i, k in enumerate(RULES)}
    C = pd.read_parquet(RUNS / "oof/paired.parquet"); s = "s_official" if "s_official" in C else "s_modern"; o = C[C.source == "observed"]
    a = o[(o.cam != o[s]) & (o.cam == o.y)].sort_values(["conf", "t"], ascending=[False, True]).iloc[0]
    T = pd.read_parquet(RUNS / "oof/roster.parquet"); f = T[(T.source == "observed") & (T.cam != T.y)].sort_values(["conf", "t"], ascending=[False, True]).iloc[0]
    g = o[(o.cam == o[s]) & (o.cam == o.y)].sample(1, random_state=7).iloc[0]
    P = lambda r, k: dict(t=int(r.t), cow=int(r.cow), local=local(r.t), human=int(r.y), camera=int(r.cam), collar=int(r[s]) if s in r else None, rule=RULES[k])
    return dict(opening=P(a, "opening"), failure=P(f, "failure"), ordinary=P(g, "ordinary"))


def record(out=None):
    from playwright.sync_api import sync_playwright
    out = out or (REPORTS / "local/reel"); out.mkdir(parents=True, exist_ok=True); demo.export(); ex = pick(); (out / "examples.json").write_text(json.dumps(ex, indent=1))
    s = demo.serve(0, False); threading.Thread(target=s.serve_forever, daemon=True).start(); u = f"http://127.0.0.1:{s.server_address[1]}/"
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome"); c = b.new_context(viewport=dict(width=1920, height=1080), record_video_dir=str(out / "raw"), record_video_size=dict(width=1920, height=1080)); g = c.new_page()
        go = lambda e, rev=False: (g.goto(u + f"?t={e['t']}&cow={e['cow']}" + ("&reveal=1" if rev else "")), g.wait_for_function("window.ready"), g.wait_for_timeout(900))
        go(ex["opening"]); g.wait_for_timeout(5500); g.keyboard.press("r"); g.wait_for_timeout(6000)          # guess, then reveal
        g.keyboard.press("v") if not SYNTHETIC else None; g.wait_for_timeout(3500); g.keyboard.press("v") if not SYNTHETIC else None
        g.keyboard.press(" "); g.wait_for_timeout(9000); g.keyboard.press(" ")                                  # replay forward
        go(ex["ordinary"], True); g.wait_for_timeout(5000)
        go(ex["failure"]); g.wait_for_timeout(4000); g.keyboard.press("r"); g.wait_for_timeout(6000)              # a failure
        g.keyboard.press("s"); g.wait_for_timeout(9000); g.screenshot(path=str(out / "poster.png")); v = g.video.path(); c.close(); b.close()
    s.shutdown(); mp4 = out / ("reel_synthetic.mp4" if SYNTHETIC else "reel.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", v, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(mp4)], check=True)
    d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4)], capture_output=True, text=True).stdout); return mp4, d, ex


if __name__ == "__main__":
    print(record())
