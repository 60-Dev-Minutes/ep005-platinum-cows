"""Exports saved predictions for the replay page and serves it on 127.0.0.1 only."""
from __future__ import annotations
import json, re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import pandas as pd
from .common import CLASSES, COWS, REPORTS, RUNS, SYNTHETIC, folds, frame_times, local, segment_of
from .degrade import frame_dir

UI = Path(__file__).parent / "ui"; OUT = REPORTS / "local/demo"


def headline(m):
    v = m["verdict"]; d = m["delta"]; n = "a numerical lead only: the 95% interval includes zero" if v["uncertainty"] == "inconclusive" else "a difference the 95% interval supports"
    h = f"{v['tier']} tier" if v["tier"] != "None" else "No tier reached"
    return h, f"Published reference thresholds: Bronze 0.554, Silver 0.632, Gold and Platinum 0.737. Platinum also needs a paired win over the collar sensor. Platinum status: {v['platinum']}. The camera is {'ahead' if d > 0 else 'behind'} by {abs(d):.3f}, {n}."


def export(run="budget1080"):
    from .evaluate import camera, wearable_predictions
    from .truth import grid
    OUT.mkdir(parents=True, exist_ok=True); P = camera(run); G = grid(); ts = np.array(frame_times(frame_dir("budget1080"))); ts = ts[np.isin(ts, P.t.unique())]; ti = {t: i for i, t in enumerate(ts)}
    def mat(d, col, fill=0): M = np.full((16, len(ts)), fill, float); q = d[d.t.isin(ti)]; M[q.cow.to_numpy() - 1, q.t.map(ti).to_numpy()] = q[col]; return M
    P = P.assign(src=P.source.map(dict(unknown=0, observed=1, inferred=2)), nv=P.never.astype(int), pc=(P.conf * 100).round()); W = wearable_predictions(); W = W.get("official", W.get("modern"))
    box = [[None] * len(ts) for _ in COWS]
    for r in P[P.source == "observed"].itertuples(): box[r.cow - 1][ti[r.t]] = [round(r.x1), round(r.y1), round(r.x2), round(r.y2)]
    I = lambda M: M.astype(int).tolist(); s = mat(W, "p"); g, c = segment_of(ts); mp = REPORTS / "metrics.json"; score = None
    if mp.exists() and not SYNTHETIC and "C_camera" in (m := json.loads(mp.read_text())):
        h, e = headline(m); k = m["C_camera"]; q = m["C_sensor"]
        score = dict(B=m["B_all16"]["macro_f1"], C=k["macro_f1"], sensor=q["macro_f1"], delta=m["delta"], ci=m["bootstrap"]["30"]["delta_ci"], headline=h, explain=e, classes=[dict(cam=k["class_f1"][x], sensor=q["class_f1"][x], n=k["support"][x]) for x in CLASSES],
                     notes=f"The camera answered {m['B_all16']['coverage']:.1%} of all cow-times: {m['sources'].get('observed',0):.1%} seen directly and {m['sources'].get('inferred',0):.1%} inferred while the cow was out of view. One barn, one day, simulated camera." + (f" With a newer scikit-learn the same sensor method scores {m['C_sensor_modern_sklearn']['macro_f1']:.3f}." if "C_sensor_modern_sklearn" in m else ""))
    d = dict(synthetic=SYNTHETIC, native=not SYNTHETIC and frame_dir("native").exists(), date="25 July 2023", cadence=15, t=ts.tolist(), local=[local(t) for t in ts], seg=(g * 10 + c).tolist(), cows=COWS, cam=I(mat(P, "p")), src=I(mat(P, "src")), age=I(mat(P, "age")), never=I(mat(P, "nv")),
             conf=I(mat(P, "pc")), box=box, truth=I(mat(G[G.t.isin(ti)], "y")), sensor=[I(s)[k] if k < 10 else None for k in range(16)], score=score)
    (OUT / "data.json").write_text(json.dumps(d, separators=(",", ":"))); return OUT / "data.json"


class Handler(SimpleHTTPRequestHandler):
    index = {}
    def log_message(self, *a): pass
    def _file(self, p, ct):
        b = Path(p).read_bytes(); self.send_response(200); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store" if ct.endswith("json") else "max-age=600"); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        u = self.path.split("?")[0]
        if u == "/data.json" and (OUT / "data.json").exists(): return self._file(OUT / "data.json", "application/json")
        m = re.fullmatch(r"/frame/(budget|native)/(\d{10})\.jpg", u)
        if m:
            prof = "budget1080" if m[1] == "budget" else "native"; ix = self.index.setdefault(prof, {p.name[:10]: p for p in frame_dir(prof).glob("*.jpg")})
            return self._file(ix[m[2]], "image/jpeg") if m[2] in ix else self.send_error(404)
        if u in ("/", "/index.html", "/ui.js", "/ui.css"): return super().do_GET()
        self.send_error(404)


def serve(port=8765, block=True):
    s = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(UI))); print(f"Replay (local only): http://127.0.0.1:{s.server_address[1]}/", flush=True)
    if block:
        try: s.serve_forever()
        except KeyboardInterrupt: pass
    return s
