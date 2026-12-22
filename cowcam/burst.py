"""v2 input: the same camera, a few seconds of history before each decision instead of one still every 15 s.

The dataset also publishes camera 1 at one frame per second for the whole annotated day. This module fetches only the
seconds needed before each decision instant, applies the same fixed region mask the 15 s images already carry (the authors
black out *other pens*), and degrades them with the unchanged budget profile. v1's frozen files are not touched.
"""
from __future__ import annotations
import csv, hashlib, io, json, os, shutil, time, zipfile, zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
import cv2
import numpy as np
from .common import DATA, RAW, ROOT, RUNS, frame_times
from .degrade import PROFILES, degrade, frame_dir

LAGS = (0, 1, 2, 4)                       # seconds before the decision instant; 0 comes from the same archive so differences are clean
ARCHIVE = "1s_interval_images/0725_cam_1.zip.part."
OUT = DATA / "frames/burst1080"
PILOT = RAW / "0725_cam_1_1200-1500"
# Camera 1 region of interest, copied from the authors' visualization/utils/mask_profiles.py (MIT), in 4480x2800 pixels.
POLY = (np.array([[3, 1193], [1, 6], [783, 46], [1060, 129], [1901, 325], [1844, 400], [1826, 482], [1564, 591], [1480, 620], [1470, 652],
                  [1355, 696], [1304, 685], [1019, 800], [217, 1067], [154, 1193]]) * (2800 / 1200)).astype(int)


def masked(img):
    m = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(m, [POLY], 255); return cv2.bitwise_and(img, img, mask=m)


def _encode(raw, t, out=OUT):
    """Raw archive JPEG -> region mask -> budget profile. The only route from archive pixels to a model."""
    cv2.setNumThreads(1); b = degrade(masked(cv2.imdecode(np.frombuffer(raw, np.uint8), 1)), PROFILES["budget1080"], seed=t)
    f = Path(out) / f"{t}.jpg"; q = f.with_suffix(".part"); q.write_bytes(b); os.replace(q, f); return hashlib.sha256(b).hexdigest()


def _local(a): t, p = a; return t, _encode(Path(p).read_bytes(), t)


def wanted(lags=LAGS, instants=None):
    ts = instants if instants is not None else frame_times(frame_dir("budget1080")); return sorted({t - l for t in ts for l in lags})


def build_local(times, workers=10):
    """Seconds that the 12:00-15:00 pilot already put on disk."""
    OUT.mkdir(parents=True, exist_ok=True); P = {int(p.name[:10]): p for p in PILOT.glob("*.jpg")}; todo = [(t, P[t]) for t in times if t in P and not (OUT / f"{t}.jpg").exists()]
    with ProcessPoolExecutor(workers) as ex: r = list(ex.map(_local, todo, chunksize=8))
    return len(r)


class _Split(io.RawIOBase):
    """Read-only view over the archive's parts as one file, by HTTP range."""
    def __init__(s, urls):
        import requests
        s.http = requests.Session(); s.http.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32)); s.u = urls; h = [s.http.head(u, allow_redirects=True, timeout=60) for u in urls]; s.n = [int(x.headers["Content-Length"]) for x in h]; s.direct = [x.url for x in h]; s.size = sum(s.n); s.p = 0; s.moved = 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = (0, s.p, s.size)[w] + o; return s.p
    def span(s, a, k, tries=6):
        out = b""
        while k > 0:
            base = 0
            for i, n in enumerate(s.n):
                if a < base + n: break
                base += n
            m = min(k, base + n - a)
            for q in range(tries):
                try:
                    r = s.http.get(s.direct[i] if q == 0 else s.u[i], headers={"Range": f"bytes={a-base}-{a-base+m-1}"}, timeout=120)
                    if r.status_code == 206 and len(r.content) == m:
                        if q: s.direct[i] = r.url
                        break
                except Exception: pass
                time.sleep(2 ** q)
            else: raise RuntimeError(f"range failed at {a}")
            out += r.content; a += m; k -= m; s.moved += m
        return out
    def readinto(s, b): d = s.span(s.p, min(len(b), s.size - s.p)); b[:len(d)] = d; s.p += len(d); return len(d)


def toc(S, f):
    """Central directory of a split archive, read once and cached: {unix second: member}."""
    if not f.exists():
        z = zipfile.ZipFile(io.BufferedReader(S, 1 << 20)); f.write_text(json.dumps([dict(name=i.filename, size=i.file_size, csize=i.compress_size, crc=i.CRC, method=i.compress_type, off=i.header_offset) for i in z.infolist() if i.filename.endswith(".jpg")])); _ledger(S.moved)
    return {int(os.path.basename(m["name"])[:10]): m for m in json.loads(f.read_text())}


def listing():
    from .fetch import BASE
    S = _Split([BASE + ARCHIVE + x for x in ("aa", "ab")]); return S, toc(S, DATA / "manifests/burst.toc.json")


def _ledger(n):
    f = DATA / "manifests/transfer.json"; b = json.loads(f.read_text())["bytes"] if f.exists() else 0; f.write_text(json.dumps(dict(bytes=b + n))); return b + n


def room(need, budget_gb=60.0, min_free_gb=20.0):
    """Refuses a download that would break the transfer budget or the free-disk floor."""
    used = _ledger(0)
    if used + need > budget_gb * 1e9: raise SystemExit(f"transfer budget would be exceeded: {used/1e9:.1f} GB used, {need/1e9:.1f} GB more wanted")
    if shutil.disk_usage(ROOT).free - 0.4 * need < min_free_gb * 1e9: raise SystemExit("free-disk floor would be crossed")


def pull(S, todo, out, man, source, role, workers=20, log=print):
    """Range-fetch archive members. Raw frames are never written to disk: each is CRC-checked, hashed, masked, degraded and dropped."""
    from .fetch import REV
    out.mkdir(parents=True, exist_ok=True); need = sum(m["csize"] for m in todo); jobs, cur = [], []
    for m in sorted(todo, key=lambda m: m["off"]):
        if cur and (m["off"] - (cur[-1]["off"] + cur[-1]["csize"]) > 1 << 16 or m["off"] + m["csize"] - cur[0]["off"] > 24 << 20): jobs.append(cur); cur = []
        cur.append(m)
    if cur: jobs.append(cur)
    new = not man.exists(); t0 = time.time(); got = 0
    def one(j):
        a = j[0]["off"]; e = j[-1]["off"] + 30 + 2 * len(j[-1]["name"]) + 256 + j[-1]["csize"]; b = S.span(a, min(e, S.size) - a); got = []
        for m in j:
            o = m["off"] - a; k = 30 + int.from_bytes(b[o + 26:o + 28], "little") + int.from_bytes(b[o + 28:o + 30], "little"); raw = b[o + k:o + k + m["csize"]]
            if b[o:o + 4] != b"PK\x03\x04" or m["method"] != 0 or len(raw) != m["size"] or zlib.crc32(raw) != m["crc"]: raise RuntimeError(f"checksum mismatch: {m['name']}")
            got.append((m, raw))
        return len(b), got
    with man.open("a", newline="") as fh, ThreadPoolExecutor(workers) as net, ProcessPoolExecutor(9) as cpu:
        w = csv.writer(fh)
        if new: w.writerow(["path", "bytes", "crc32", "sha256", "budget_jpeg_sha256", "source", "revision", "licence", "role"])
        for i in range(0, len(jobs), 6 * workers):      # bounded: raw frames wait in memory only for this group
            busy = []
            for f in as_completed([net.submit(one, j) for j in jobs[i:i + 6 * workers]]):
                nb, items = f.result(); got += nb; _ledger(nb); busy += [(m, hashlib.sha256(r).hexdigest(), cpu.submit(_encode, r, int(os.path.basename(m["name"])[:10]), out)) for m, r in items]
            w.writerows([m["name"], m["size"], f"{m['crc']:08x}", h, q.result(), source, REV, "CC-BY-NC-SA-4.0", role] for m, h, q in busy)
            fh.flush(); log(f"[pull]   {got/1e9:.2f}/{need/1e9:.2f} GB  {got/1e6/(time.time()-t0):.0f} MB/s", flush=True)


def fetch(lags=LAGS, log=print):
    """Resumable download of the seconds before each decision instant."""
    from .fetch import BASE
    OUT.mkdir(parents=True, exist_ok=True); T = wanted(lags); n = build_local(T); log(f"[burst] {len(T)} seconds wanted, {n} built from the pilot already on disk", flush=True)
    S, L = listing(); miss = [t for t in T if t not in L]
    if miss: raise SystemExit(f"{len(miss)} seconds are not in the archive")
    todo = [L[t] for t in T if not (OUT / f"{t}.jpg").exists()]; need = sum(m["csize"] for m in todo); log(f"[burst] {len(todo)} to fetch, {need/1e9:.2f} GB; {_ledger(0)/1e9:.2f} GB used so far", flush=True)
    if todo: room(need); pull(S, todo, OUT, DATA / "manifests/burst.csv", BASE + ARCHIVE + "aa+ab", "camera 1, seconds before each decision instant", log=log)
    log(f"[burst] done; total transferred {_ledger(0)/1e9:.2f} GB", flush=True)


def link(det, I, bdet, bI, instants, lags=LAGS):
    """For every box at decision time t: the same animal's box in each burst frame (row in bdet, -1 if lost).

    Walks backwards one frame at a time, one-to-one, using overlap plus appearance agreement. Only frames <= t are read.
    """
    from scipy.optimize import linear_sum_assignment
    from .associate import iou
    C = ["x1", "y1", "x2", "y2"]; A, Bx = det[C].to_numpy(float), bdet[C].to_numpy(float); P, Q = np.exp(I), np.exp(bI); L = np.full((len(det), len(lags)), -1); at = det.groupby("t").indices; bt = bdet.groupby("t").indices
    for t in instants:
        ix = at.get(t)
        if ix is None: continue
        box, app, prev = A[ix].copy(), P[ix].copy(), 0
        for k, l in enumerate(lags):
            j = bt.get(t - l)
            if j is None: continue
            gap = max(1, l - prev); size = np.sqrt((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])); u = iou(box, Bx[j]); sim = np.sqrt(app[:, None] * Q[j][None]).sum(-1)
            c, d = (box[:, :2] + box[:, 2:]) / 2, (Bx[j][:, :2] + Bx[j][:, 2:]) / 2; far = np.linalg.norm(c[:, None] - d[None], axis=2) / size[:, None]; ok = (u > .5) | ((sim > .45) & (far < .55 * gap + .15))
            r, q = linear_sum_assignment(-(u + .6 * sim) * ok); m = ok[r, q]; r, q = r[m], q[m]; L[ix[r], k] = j[q]; box[r] = Bx[j[q]]; app[r] = .5 * app[r] + .5 * Q[j[q]]; prev = l
    return L


def _pix(a):
    """Mean absolute grey change inside each box (whole, legs, front/back halves) and in the ring around it, against lag 0."""
    t, boxes, lags = a; cv2.setNumThreads(1); g = {}
    for l in lags:
        f = OUT / f"{t - l}.jpg"
        if f.exists(): g[l] = cv2.GaussianBlur(cv2.imread(str(f), cv2.IMREAD_REDUCED_GRAYSCALE_2), (0, 0), 1.0).astype(np.float32)
    R = np.full((len(boxes), len(lags) - 1, 5), np.nan, np.float32)
    if lags[0] not in g: return R
    for k, l in enumerate(lags[1:]):
        if l not in g: continue
        S = cv2.integral(np.minimum(np.abs(g[lags[0]] - g[l]), 60)); H, W = g[l].shape
        def m(x1, y1, x2, y2):
            x1, x2 = np.clip([x1, x2], 0, W).astype(int); y1, y2 = np.clip([y1, y2], 0, H).astype(int); n = (x2 - x1) * (y2 - y1); return ((S[y2, x2] - S[y1, x2] - S[y2, x1] + S[y1, x1]) / n if n > 0 else np.nan), n
        for i, b in enumerate(boxes / 2):
            x1, y1, x2, y2 = b; w, h = x2 - x1, y2 - y1; a0, n0 = m(x1, y1, x2, y2); a1, n1 = m(x1 - .25 * w, y1 - .25 * h, x2 + .25 * w, y2 + .25 * h)
            R[i, k] = a0, m(x1, y1 + .6 * h, x2, y2)[0], m(x1, y1, x1 + .5 * w, y2)[0], m(x1 + .5 * w, y1, x2, y2)[0], (a1 * n1 - a0 * n0) / (n1 - n0) if n1 > n0 else np.nan
    return R


def pixels(det, lags=LAGS, workers=8):
    B = det[["x1", "y1", "x2", "y2"]].to_numpy(float); G = det.groupby("t").indices; R = np.full((len(det), len(lags) - 1, 5), np.nan, np.float32)
    with ProcessPoolExecutor(workers) as ex:
        for (t, ix), r in zip(G.items(), ex.map(_pix, [(t, B[ix], lags) for t, ix in G.items()], chunksize=16)): R[ix] = r
    return R


FLOW = ("med", "coh", "p75", "moving", "legs", "ring")


def _flow(a):
    """Dense optical flow from lag 0 back to each earlier frame, summarised inside each box in units of the cow's own size."""
    t, boxes, lags = a; cv2.setNumThreads(1); g = {}
    for l in lags:
        f = OUT / f"{t - l}.jpg"
        if f.exists(): g[l] = cv2.imread(str(f), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    R = np.full((len(boxes), len(lags) - 1, len(FLOW)), np.nan, np.float32); V = np.full((len(boxes), len(lags) - 1, 2), np.nan, np.float32)
    if lags[0] not in g: return R, V
    D = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); prev = None
    for k, l in enumerate(lags[1:]):
        if l not in g: continue
        fl = D.calc(g[lags[0]], g[l], prev.copy() if prev is not None else None); prev = fl; H, W = g[l].shape; mag = np.hypot(fl[..., 0], fl[..., 1])
        for i, (x1, y1, x2, y2) in enumerate(boxes / 2):
            w, h = x2 - x1, y2 - y1; s = np.sqrt(max(w * h, 1)); cut = lambda q, a, b, c, d: q[int(np.clip(b, 0, H)):int(np.clip(d, 0, H)), int(np.clip(a, 0, W)):int(np.clip(c, 0, W))]
            q = cut(fl, x1 + .15 * w, y1 + .1 * h, x2 - .15 * w, y1 + .7 * h).reshape(-1, 2)
            if len(q) < 12: continue
            m = np.hypot(q[:, 0], q[:, 1]) / s; md = np.median(q, 0); lg = cut(mag, x1, y1 + .65 * h, x2, y2); a_, b_, c_, d_ = x1 - .25 * w, y1 - .25 * h, x2 + .25 * w, y2 + .25 * h; ou, inn = cut(mag, a_, b_, c_, d_), cut(mag, x1, y1, x2, y2); n = ou.size - inn.size
            V[i, k] = md * 2; R[i, k] = np.median(m), np.hypot(*q.mean(0)) / s, np.percentile(m, 75), (m > .03).mean(), lg.mean() / s if lg.size else np.nan, (ou.sum() - inn.sum()) / n / s if n > 0 else np.nan
    return R, V


def flow(det, lags=LAGS, workers=8):
    B = det[["x1", "y1", "x2", "y2"]].to_numpy(float); G = det.groupby("t").indices; R = np.full((len(det), len(lags) - 1, len(FLOW)), np.nan, np.float32); V = np.full((len(det), len(lags) - 1, 2), np.nan, np.float32)
    with ProcessPoolExecutor(workers) as ex:
        for (t, ix), (r, v) in zip(G.items(), ex.map(_flow, [(t, B[ix], lags) for t, ix in G.items()], chunksize=8)): R[ix], V[ix] = r, v
    return R, V


def flow_table(R, X, lags=LAGS):
    """Detector-free motion features: optical flow plus pixel change."""
    F, N = [], []
    for k, l in enumerate(lags[1:]):
        for a, m in enumerate(FLOW): N.append(f"f_{m}_{l}"); F.append(R[:, k, a])
        for a, m in enumerate(("all", "legs", "left", "right", "ring")): N.append(f"x_{m}_{l}"); F.append(X[:, k, a])
        N.append(f"x_rel_{l}"); F.append(X[:, k, 0] / (X[:, k, 4] + 1)); N.append(f"f_rate_{l}"); F.append(R[:, k, 0] / l)
    r = np.stack([R[:, k, 0] / l for k, l in enumerate(lags[1:])], 1); N += ["f_rate_lo", "f_rate_hi"]; F += [r.min(1), r.max(1)]; return np.stack(F, 1).astype(np.float32), N


BEH = ["walk", "stand", "fup", "fdn", "lick", "drink", "lie"]


def motion(det, B, I, bdet, bB, bI, L, X, cows=None, lags=LAGS):
    """Causal per-detection features from the linked burst. L from link(), X from pixels()."""
    C = ["x1", "y1", "x2", "y2"]; b = bdet[C].to_numpy(float); n = len(det); F, N = [], []
    def add(k, v): N.append(k); F.append(np.asarray(v, np.float32))
    z = L[:, 0]; ref = np.where((z >= 0)[:, None], b[np.maximum(z, 0)], np.nan); s = np.sqrt((ref[:, 2] - ref[:, 0]) * (ref[:, 3] - ref[:, 1])); cx, cy, by = (ref[:, 0] + ref[:, 2]) / 2, (ref[:, 1] + ref[:, 3]) / 2, ref[:, 3]; sp = []
    for k, l in enumerate(lags[1:], 1):
        j = L[:, k]; q = np.where((j >= 0)[:, None], b[np.maximum(j, 0)], np.nan); dx, dy, db = (cx - (q[:, 0] + q[:, 2]) / 2) / s, (cy - (q[:, 1] + q[:, 3]) / 2) / s, (by - q[:, 3]) / s; d = np.hypot(dx, dy); sp.append(d / l)
        add(f"b_step_{l}", d); add(f"b_dx_{l}", np.abs(dx)); add(f"b_foot_{l}", db); add(f"b_dw_{l}", np.log((ref[:, 2] - ref[:, 0]) / (q[:, 2] - q[:, 0]))); add(f"b_dh_{l}", np.log((ref[:, 3] - ref[:, 1]) / (q[:, 3] - q[:, 1]))); add(f"b_lost_{l}", j < 0)
        for a, m in enumerate(("all", "legs", "left", "right", "ring")): add(f"b_px_{m}_{l}", X[:, k - 1, a])
        add(f"b_pxrel_{l}", X[:, k - 1, 0] / (X[:, k - 1, 4] + 1))
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); add("b_speed_med", np.nanmedian(np.stack(sp), 0)); add("b_speed_min", np.nanmin(np.stack(sp), 0)); add("b_speed_max", np.nanmax(np.stack(sp), 0))
    P = np.stack([np.where((L[:, k] >= 0)[:, None], np.exp(bB[np.maximum(L[:, k], 0)]), np.nan) for k in range(len(lags))], 1); P = np.concatenate([np.exp(B)[:, None], P], 1); m = np.nanmean(P, 1); sd = np.nanstd(P, 1)
    for i, c in enumerate(BEH): add(f"b_mean_{c}", m[:, i]); add(f"b_sd_{c}", sd[:, i])
    return np.stack(F, 1), N


def pooled(I, bI, L, w=.5):
    """Identity evidence averaged over the linked burst: more looks at the same animal, still one decision."""
    S = I.copy(); n = np.ones(len(I))
    for k in range(L.shape[1]): j = L[:, k]; o = j >= 0; S[o] += w * bI[j[o]]; n[o] += w
    S = S / n[:, None]; return S - np.log(np.exp(S - S.max(1, keepdims=True)).sum(1, keepdims=True)) - S.max(1, keepdims=True)


def dev_sources(chunk):
    """Every (detector, segment) table that training or validation needs for this segment. Test tables are never listed here."""
    from .common import folds
    from .stages import plan, tag
    S = set()
    for f in folds():
        cross, tr, val, _ = plan(f)
        if chunk in cross: S.add(tag(cross[chunk]))
        if chunk == val: S.add(tag(tr))
    return sorted(S)


def motion_file(src, chunk): return RUNS / f"burst/motion_{src}_{chunk}.npz"


def prepare_dev(chunk, workers=8, log=print):
    """Flow and pixel change once per frame, summarised for all detectors that look at this development segment."""
    import pandas as pd
    from .stages import detect
    (RUNS / "burst").mkdir(exist_ok=True); S = [s for s in dev_sources(chunk) if not motion_file(s, chunk).exists()]
    if not S: return
    D = [detect("budget1080", [int(x) for x in s], chunk) for s in S]; A = pd.concat(D, ignore_index=True); t0 = time.time(); R, V = flow(A, workers=workers); X = pixels(A, workers=workers); T, names = flow_table(R, X); a = 0
    for s, d in zip(S, D): np.savez_compressed(motion_file(s, chunk), F=T[a:a + len(d)], V=V[a:a + len(d)], names=np.array(names)); a += len(d)
    log(f"[motion] segment {chunk}: detectors {S}, {len(A)} boxes, {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "dev":
        for c in range(1, 6): prepare_dev(c)
    else: fetch()
