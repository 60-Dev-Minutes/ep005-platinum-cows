"""Simulated budget-camera profiles. A transparent proxy for lost detail, not a calibrated camera.

Primary profile: whole 4480x2800 frame -> INTER_AREA to 1728x1080 -> pad to 1920x1080 ->
one JPEG encode/decode at quality 75. The degraded JPEG is the only thing any budget
model ever reads.
"""
from __future__ import annotations
import hashlib, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from .common import DATA, RAW, CAM, sha

PROFILES = {
    "budget1080": dict(size=(1920, 1080), q=75),
    "s720": dict(size=(1280, 720), q=75),
    "s480": dict(size=(854, 480), q=75),
    "s360": dict(size=(640, 360), q=75),
    "jpeg30": dict(size=(1920, 1080), q=30),
    "blur": dict(size=(1920, 1080), q=75, blur=2.0),
    "noise": dict(size=(1920, 1080), q=75, noise=12.0),
    "lowlight": dict(size=(1920, 1080), q=75, gain=0.35, gamma=1.3, noise=6.0),
    "obstruct": dict(size=(1920, 1080), q=75, obstruct=0.15),
}


def placement(src_wh, size):
    """scale, x offset, y offset mapping source pixels into the padded output."""
    s = min(size[0] / src_wh[0], size[1] / src_wh[1])
    w, h = round(src_wh[0] * s), round(src_wh[1] * s)
    return s, w, h, (size[0] - w) // 2, (size[1] - h) // 2


def degrade(img, prof, seed=0):
    W, H = prof["size"]
    s, w, h, ox, oy = placement((img.shape[1], img.shape[0]), (W, H))
    x = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    if prof.get("blur"):
        x = cv2.GaussianBlur(x, (0, 0), prof["blur"])
    if prof.get("gain"):
        x = (np.power(x / 255.0, prof["gamma"]) * prof["gain"] * 255).astype(np.float32)
    if prof.get("noise"):
        x = x.astype(np.float32) + np.random.default_rng(seed).normal(0, prof["noise"], x.shape)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if prof.get("obstruct"):  # fixed smear covering a fraction of the lens, same place in every frame
        r = int(np.sqrt(prof["obstruct"] * w * h / np.pi))
        m = np.zeros((h, w), np.float32); cv2.circle(m, (int(.62 * w), int(.30 * h)), r, 1, -1)
        m = cv2.GaussianBlur(m, (0, 0), r / 6)[..., None]
        x = (x * (1 - m) + cv2.GaussianBlur(x, (0, 0), 25) * m).astype(np.uint8)
    out = np.zeros((H, W, 3), np.uint8); out[oy:oy + h, ox:ox + w] = x
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, prof["q"]])
    assert ok
    return enc.tobytes()


def _one(a):
    src, dst, name = a
    cv2.setNumThreads(1)
    raw = cv2.imread(src)
    b = degrade(raw, PROFILES[name], seed=int(Path(src).name[:10]))
    t = Path(dst + ".part"); t.write_bytes(b); os.replace(t, dst)
    return hashlib.sha256(cv2.imdecode(np.frombuffer(b, np.uint8), 1).tobytes()).hexdigest()


def native_dir():
    return RAW / f"visual_data/images/0725/cam_{CAM}"


def frame_dir(profile):
    return native_dir() if profile == "native" else DATA / "frames" / profile


def build(profile, times=None, workers=None, src_dir=None, out=None, log=print):
    src_dir = Path(src_dir or native_dir()); out = Path(out or frame_dir(profile)); out.mkdir(parents=True, exist_ok=True)
    src = sorted(src_dir.glob("*.jpg"))
    if times is not None:
        keep = set(times); src = [p for p in src if int(p.name[:10]) in keep]
    todo = [(str(p), str(out / p.name), profile) for p in src if not (out / p.name).exists()]
    log(f"[degrade] {profile}: {len(src)} frames, {len(todo)} to do")
    if todo:
        with ProcessPoolExecutor(workers or max(1, min(10, os.cpu_count() - 4))) as ex:
            hs = list(ex.map(_one, todo, chunksize=16))
        with (out / "pixel_sha256.csv").open("a") as f:
            f.writelines(f"{Path(t[1]).name},{h}\n" for t, h in zip(todo, hs))
        (out / "profile.json").write_text(json.dumps(dict(name=profile, **PROFILES[profile], opencv=cv2.__version__,
            interp="INTER_AREA", source=str(src_dir.name), hash=sha(PROFILES[profile])), indent=1))
    return out
