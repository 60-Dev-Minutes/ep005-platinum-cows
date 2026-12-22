"""A one-minute "before and now" video from saved results. One timeline, two cuts:

  footage   the real barn view with the camera's saved answers. Contains MmCows imagery (CC BY-NC-SA 4.0): local use.
  drawn     the same answers acted out by drawn cows. No research imagery, so it can be shared.

The half hour is picked by rule, not by looks: of all daylight windows inside one test segment with at least 8 cows
identified on average, the one whose agreement with the human labels is closest to the whole day's. The freeze-frame has at
least 10 identified cows and agreement within 6 points of the usual rate; among those, the most varied by human label. (Picking
the most varied by the camera's own answers was tried first and rejected: it selects for mistakes.)
"""
from __future__ import annotations
import base64, json, subprocess, sys, tempfile, threading
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
import numpy as np
import pandas as pd
from . import demo
from .common import CLASSES, REPORTS, RUNS, local

OUT = REPORTS / "local/promo"; UI = Path(__file__).parent / "ui"; N, RAW, FPS = 120, 72, 30


def clip():
    T = pd.read_parquet(RUNS / "oof/roster.parquet"); T = T[T.y > 0]; T["ok"] = T.cam == T.y; day = T.ok.mean(); h = T.groupby("t").agg(obs=("source", lambda s: (s == "observed").sum()), fold=("fold", "first")); ts = h.index.to_numpy(); best = None
    for i in range(0, len(ts) - N, 4):
        w = ts[i:i + N]
        if w[-1] - w[0] != (N - 1) * 15 or h.fold.loc[w].nunique() > 1 or local(w[0]) < "08:00:00" or local(w[-1]) > "18:00:00" or h.obs.loc[w].mean() < 8: continue
        a = T[(T.t >= w[0]) & (T.t <= w[-1])].ok.mean()
        if best is None or abs(a - day) < best[0]: best = (abs(a - day), w, a)
    return best[1], float(best[2]), float(day)


def export():
    """promo.json: the clip, the minutes before it, the camera's answers and the headline scores."""
    OUT.mkdir(parents=True, exist_ok=True); w, agree, day = clip(); D = json.loads(Path(demo.export()).read_text()); at = {t: i for i, t in enumerate(D["t"])}; act = [0, 1, 2, 3, 3, 5, 6, 7]      # head-up and head-down feeding share one word on screen
    seen = lambda i: [c for c in range(16) if D["src"][c][i] == 1]; ix = [at[t] for t in w]
    hit = lambda i: np.mean([D["cam"][c][i] == D["truth"][c][i] for c in seen(i)]); R0 = pd.read_parquet(RUNS / "oof/roster.parquet"); R0 = R0[(R0.y > 0) & (R0.source == "observed")]; usual = (R0.cam == R0.y).mean()
    still = max([i for i in ix if len(seen(i)) >= 10 and abs(hit(i) - usual) < .06], key=lambda i: (len({act[D["truth"][c][i]] for c in seen(i)}), len(seen(i)), -i)); right = sum(D["cam"][c][still] == D["truth"][c][still] for c in seen(still)); raw = list(range(still - RAW, still + 1)); use = sorted({*raw, *ix}); pos = {i: k for k, i in enumerate(use)}
    m = json.loads((REPORTS / "metrics.json").read_text()); R = json.loads((REPORTS / "reproduction.json").read_text()) if (REPORTS / "reproduction.json").exists() else {}
    d = dict(t=[D["t"][i] for i in use], local=[D["local"][i] for i in use], act=[[act[D["cam"][c][i]] for i in use] for c in range(16)], src=[[D["src"][c][i] for i in use] for c in range(16)], box=[[D["box"][c][i] for i in use] for c in range(16)],
             raw=[pos[i] for i in raw], clip=[pos[i] for i in ix], still=pos[still], still_clip=ix.index(still), still_right=right, still_seen=len(seen(still)), wrong=[c for c in seen(still) if D["cam"][c][still] != D["truth"][c][still]], agree=agree, day=day,
             scores=dict(one=.554, four=.632, now=m["B_all16"]["macro_f1"], collar=.737, paired_camera=m["C_camera"]["macro_f1"], paired_collar=m["C_sensor"]["macro_f1"]), tier=m["verdict"]["tier"], classes=[dict(camera=m["C_camera"]["class_f1"][c], collar=m["C_sensor"]["class_f1"][c]) for c in CLASSES])
    (OUT / "promo.json").write_text(json.dumps(d, separators=(",", ":"))); print({k: d[k] for k in ("still_clip", "still_right", "still_seen", "wrong", "agree", "day", "scores", "tier")}, d["local"][pos[ix[0]]], d["local"][pos[ix[-1]]], "still", D["local"][still]); return d


class Handler(demo.Handler):
    def do_GET(self):
        u = self.path.split("?")[0]
        if u == "/promo.json": return self._file(OUT / "promo.json", "application/json")
        if u == "/promo.html": return self._file(UI / "promo.html", "text/html")
        return super().do_GET() if u.startswith("/frame/") else self.send_error(404)


def shoot(a):
    """Renders a list of (number, second) in its own browser. Same input, same pixels."""
    from playwright.sync_api import sync_playwright
    mode, jobs, folder = a; s = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(UI))); threading.Thread(target=s.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome"); g = b.new_page(viewport=dict(width=1920, height=1080)); err = []; g.on("pageerror", lambda e: err.append(str(e))); g.goto(f"http://127.0.0.1:{s.server_address[1]}/promo.html?mode={mode}"); g.wait_for_function("window.ready")
        for n, t in jobs: Path(folder, f"{n:05d}.jpg").write_bytes(base64.b64decode(g.evaluate("t=>shot(t)", t)))
        d = g.evaluate("DURATION"); b.close()
    s.shutdown()
    if err: raise RuntimeError(err[0])
    return d


def stills(mode, times, folder): Path(folder).mkdir(parents=True, exist_ok=True); return shoot((mode, [(int(round(t * 100)), t) for t in times], folder))


def render(mode, workers=4):
    d = stills(mode, [0], OUT / "stills"); n = int(round(d * FPS)); f = OUT / f"before_and_now_{mode}.mp4"
    with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
        J = [(i, i / FPS) for i in range(n)]; k = -(-n // workers)
        with ProcessPoolExecutor(workers) as ex: list(ex.map(shoot, [(mode, J[a:a + k], tmp) for a in range(0, n, k)]))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/%05d.jpg", "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(f)], check=True)
    print(f, f"{d:.1f} s", f"{f.stat().st_size/1e6:.1f} MB"); return f


if __name__ == "__main__":
    export()
    for m in sys.argv[1:] or ["footage", "drawn"]: render(m)
