"""Zero-shot stress tests: frozen budget models on test frames degraded differently. Never used for selection."""
from __future__ import annotations
import json, sys
from .common import RUNS, folds, frame_times, segment_of
from .degrade import PROFILES, build, native_dir

STRESS = ["s720", "s480", "s360", "jpeg30", "blur", "noise", "lowlight", "obstruct"]


def frames(profile):
    """Degrade only the test-segment frames from the native originals (before any model reads them)."""
    import numpy as np
    ts = np.array(frame_times(native_dir())); build(profile, times=ts.tolist())


def run(profiles=STRESS):
    from .__main__ import predict
    for p in profiles:
        frames(p); predict(run=p, frames=p)


def _q(t):
    """Likeness of every profile's saved frame to the clean picture at the same 1080p layout, inside the pen only."""
    import cv2
    import numpy as np
    from .burst import POLY
    from .degrade import frame_dir, placement
    cv2.setNumThreads(1); N = (4480, 2800); f = lambda p: next(frame_dir(p).glob(f"{t}_*.jpg")); raw = cv2.imread(str(f("native"))); w, h = 1728, 1080; g = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32); a = g(cv2.resize(raw, (w, h), interpolation=cv2.INTER_AREA)); m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [(POLY * (w / N[0])).astype(np.int32)], 1); m = cv2.erode(m, np.ones((15, 15), np.uint8)) > 0; B = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5); r = {}
    for p in ["budget1080", *STRESS]:
        _, pw, ph, ox, oy = placement(N, PROFILES[p]["size"]); b = g(cv2.resize(cv2.imread(str(f(p)))[oy:oy + ph, ox:ox + pw], (w, h), interpolation=cv2.INTER_CUBIC)); ma, mb = B(a), B(b); va, vb, c = B(a * a) - ma * ma, B(b * b) - mb * mb, B(a * b) - ma * mb
        s = (2 * ma * mb + 6.5025) * (2 * c + 58.5225) / ((ma * ma + mb * mb + 6.5025) * (va + vb + 58.5225)); r[p] = (10 * np.log10(255 ** 2 / ((a - b)[m] ** 2).mean()), s[m].mean(), b[m].mean() / a[m].mean())
    return r


def quality(n=60, workers=8):
    """Pixels per cow and likeness to the clean picture for each profile, on n test frames spread over the day. Reads no labels beyond box size."""
    from concurrent.futures import ProcessPoolExecutor
    import numpy as np
    from .common import REPORTS
    from .degrade import placement
    ts = frame_times(native_dir()); T = [ts[i] for i in np.linspace(0, len(ts) - 1, n).round().astype(int)]; px = json.loads((REPORTS / "audit_plots.json").read_text())["size_px"]["Camera 1 (used)"][1]
    with ProcessPoolExecutor(workers) as ex: R = list(ex.map(_q, T))
    out = {p: dict(psnr_db=float(np.mean([r[p][0] for r in R])), ssim=float(np.mean([r[p][1] for r in R])), brightness=float(np.mean([r[p][2] for r in R])), cow_px=px * placement((4480, 2800), PROFILES[p]["size"])[0] / placement((4480, 2800), PROFILES["budget1080"]["size"])[0], settings=PROFILES[p]) for p in ["budget1080", *STRESS]}
    (REPORTS / "picture_quality.json").write_text(json.dumps(dict(frames=n, reference="the original picture reduced to 1080p, uncompressed; inside the pen only", profiles=out), indent=1) + "\n"); return out


if __name__ == "__main__":
    if sys.argv[1:] == ["quality"]: print("\n".join(f"{p:11s} {q['psnr_db']:5.1f} dB  ssim {q['ssim']:.3f}  brightness {q['brightness']:.2f}  cow {q['cow_px']:.0f} px" for p, q in quality().items()))
    else: run(sys.argv[1:] or STRESS)
