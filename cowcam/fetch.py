"""Resumable, selective download from the pinned MmCows revision.

The published archives are ZIP files with *stored* (uncompressed) members, so the
members we need are pulled with HTTP range requests. Every member is checked against
the CRC32 in the archive's central directory and hashed with SHA-256.
"""
from __future__ import annotations
import csv, json, re, shutil, struct, time, zlib, hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests
from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPO = "neis-lab/mmcows"
REV = "310667084905487154b66b2fe5fbaa992cf55e3a"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
JOB_BYTES, GAP = 48 << 20, 1 << 20
DAY = "0725"

# set name -> (archive, member regex, role)
SETS = {
    "labels": ("visual_data.zip", r"visual_data/(labels/combined|proj_mat|behavior_labels)/", "human labels (all views; other views used for paper reproduction only)"),
    "preds": ("pred_labels.zip", r"pred_labels/", "authors' published RGB predictions (paper reproduction only)"),
    "sensor": ("sensor_data.zip", rf"sensor_data/(main_data/uwb|sub_data/head_direction)/T(0\d|10)/T\d\d_{DAY}\.csv", "wearable UWB + head direction, tagged cows, annotated day"),
    "sensor_weights": ("sensor_model_weights.zip", r"uwb_hd/weights/uwb_hd_s2/", "authors' UWB+HD random forests (verification only)"),
    "cam1": ("visual_data.zip", rf"visual_data/images/{DAY}/cam_1/", "headline imagery, fixed camera, ~15 s cadence"),
    "pilot": (f"1s_interval_images_3hr/{DAY}_cam_1_1200-1500.zip", r"\.jpg$", "dense 1 s pilot, fixed camera, 12:00-15:00"),
}
_lock = threading.Lock()


def _listing(archive):
    p = DATA / "manifests" / (archive.replace("/", "__") + ".toc.json")
    if p.exists():
        return json.loads(p.read_text())
    with RemoteZip(BASE + archive) as z:
        toc = [dict(name=i.filename, size=i.file_size, csize=i.compress_size, crc=i.CRC,
                    method=i.compress_type, off=i.header_offset) for i in z.infolist() if not i.is_dir()]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(toc))
    return toc


def _dest(name):
    d = (DATA / "raw" / name).resolve()
    if not d.is_relative_to((DATA / "raw").resolve()):
        raise ValueError(f"unsafe archive member path: {name}")
    return d


def _jobs(members):
    jobs, cur, start, end = [], [], None, None
    for m in sorted(members, key=lambda m: m["off"]):
        e = m["off"] + 30 + 2 * len(m["name"].encode()) + 256 + m["csize"]
        if cur and (m["off"] - end > GAP or e - start > JOB_BYTES):
            jobs.append((start, end, cur)); cur = []
        if not cur:
            start = m["off"]
        cur.append(m); end = e
    if cur:
        jobs.append((start, end, cur))
    return jobs


def _get(archive, start, end, tries=6):
    for k in range(tries):
        try:
            r = requests.get(BASE + archive, headers={"Range": f"bytes={start}-{end-1}"}, timeout=120)
            if r.status_code == 206:
                return r.content
            if r.status_code == 416 or r.status_code == 200:
                raise RuntimeError(f"range not honoured: {r.status_code}")
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    raise RuntimeError(f"failed {archive} {start}-{end}")


def _run_job(archive, job):
    start, end, members = job
    buf = _get(archive, start, end)
    out = []
    for m in members:
        o = m["off"] - start
        sig, _, _, method, *_ = struct.unpack("<IHHHHHIIIHH", buf[o:o + 30])
        nlen, xlen = struct.unpack("<HH", buf[o + 26:o + 30])
        assert sig == 0x04034B50, "bad local header"
        raw = buf[o + 30 + nlen + xlen:o + 30 + nlen + xlen + m["csize"]]
        if method == 8:
            raw = zlib.decompress(raw, -15)
        if len(raw) != m["size"] or zlib.crc32(raw) != m["crc"]:
            raise RuntimeError(f"checksum mismatch: {m['name']}")
        d = _dest(m["name"]); d.parent.mkdir(parents=True, exist_ok=True)
        t = d.with_name(d.name + ".part"); t.write_bytes(raw); t.rename(d)
        out.append((m["name"], m["size"], f"{m['crc']:08x}", hashlib.sha256(raw).hexdigest()))
    return len(buf), out


def fetch(names=None, workers=8, budget_gb=60.0, min_free_gb=25.0, log=print):
    names = names or list(SETS)
    ledger = DATA / "manifests" / "transfer.json"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    used = json.loads(ledger.read_text())["bytes"] if ledger.exists() else 0
    for s in names:
        archive, pat, role = SETS[s]
        sel = [m for m in _listing(archive) if re.search(pat, m["name"]) and "__MACOSX" not in m["name"] and not m["name"].endswith(".DS_Store")]
        todo = [m for m in sel if not (_dest(m["name"]).exists() and _dest(m["name"]).stat().st_size == m["size"])]
        need = sum(m["csize"] for m in todo)
        log(f"[fetch] {s}: {len(sel)} files, {len(todo)} to do, {need/1e9:.2f} GB")
        if used + need > budget_gb * 1e9:
            raise SystemExit(f"transfer budget would be exceeded ({(used+need)/1e9:.1f} GB); resume: python -m cowcam fetch --set {s} --budget-gb N")
        if shutil.disk_usage(ROOT).free - need < min_free_gb * 1e9:
            raise SystemExit("free-disk floor would be crossed; free space then rerun: python -m cowcam fetch")
        man = DATA / "manifests" / f"{s}.csv"
        new = not man.exists()
        with man.open("a", newline="") as fh, ThreadPoolExecutor(workers) as ex:
            w = csv.writer(fh)
            if new:
                w.writerow(["path", "bytes", "crc32", "sha256", "source", "revision", "licence", "role"])
            t0, got = time.time(), 0
            futs = [ex.submit(_run_job, archive, j) for j in _jobs(todo)]
            for k, f in enumerate(as_completed(futs)):
                n, rows = f.result(); got += n; used += n
                w.writerows([*r, BASE + archive, REV, "CC-BY-NC-SA-4.0", role] for r in rows)
                fh.flush(); ledger.write_text(json.dumps({"bytes": used}))
                if k % 20 == 0:
                    log(f"[fetch]   {got/1e9:.2f}/{need/1e9:.2f} GB  {got/1e6/(time.time()-t0+1e-9):.0f} MB/s")
    log(f"[fetch] total transferred so far {used/1e9:.2f} GB")
