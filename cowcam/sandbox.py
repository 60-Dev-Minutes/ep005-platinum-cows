"""Run a command with every label, sensor, native-image and other-camera path unreadable (macOS seatbelt)."""
from __future__ import annotations
import subprocess, sys
from .common import DATA, RAW, REPORTS, RUNS, ROOT

HIDDEN = [RAW, DATA / "truth_grid.parquet", DATA / "boxes_raw.parquet", DATA / "crops", DATA / "yolo", DATA / "repro", REPORTS]


def profile(allow=()):
    deny = "\n".join(f'(deny file-read* file-write* (subpath "{p}"))' for p in HIDDEN if p not in allow)
    return f"(version 1)\n(allow default)\n(deny network*)\n{deny}\n"


def run(args, allow=(), **kw):
    if sys.platform != "darwin":
        raise RuntimeError("isolated inference is implemented with macOS sandbox-exec; elsewhere, unmount data/raw first")
    return subprocess.run(["/usr/bin/sandbox-exec", "-p", profile(allow), *args], cwd=ROOT, **kw)


def self_test():
    """The sandbox must block labels yet permit budget frames."""
    code = ("import pathlib,sys\nbad=[]\n"
            f"for p in {[str(p) for p in HIDDEN]!r}:\n"
            "    q=pathlib.Path(p)\n"
            "    try:\n        (list(q.iterdir()) if q.is_dir() else q.open('rb').read(1)); bad.append(p)\n"
            "    except FileNotFoundError: pass\n    except PermissionError: pass\n"
            "print(bad); sys.exit(bool(bad))")
    r = run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()
