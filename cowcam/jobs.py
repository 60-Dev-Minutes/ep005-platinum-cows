"""One GPU job at a time: an exclusive lock shared by every accelerator stage."""
import contextlib, json, os, time
from .common import RUNS

try:
    import fcntl
    def _lock(f): fcntl.flock(f, fcntl.LOCK_EX)          # closing the file lets go
    def _unlock(f): pass
except ImportError:          # Windows
    import msvcrt
    def _lock(f):
        while True:
            try: f.seek(0); return msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
            except OSError: time.sleep(1)          # LK_LOCK gives up after ten seconds
    def _unlock(f): f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def whole(f, write):
    """Writes a file so that a program stopped halfway leaves all of it or nothing. write: gets an open file."""
    q = f.with_name(f.name + ".part")
    with q.open("wb") as h: write(h)
    os.replace(q, f)


@contextlib.contextmanager
def gpu(name):
    RUNS.mkdir(exist_ok=True)
    with (RUNS / "gpu.lock").open("a") as f:
        _lock(f); t, m = time.time(), time.monotonic()          # monotonic: a sleeping computer trains nothing
        try:
            yield
        finally:
            with (RUNS / "gpu_ledger.jsonl").open("a") as g:
                g.write(json.dumps(dict(job=name, start=int(t), seconds=round(time.monotonic() - m, 1))) + "\n")
            _unlock(f)
