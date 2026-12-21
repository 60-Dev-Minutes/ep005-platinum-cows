"""One GPU job at a time: an exclusive lock shared by every accelerator stage."""
import contextlib, fcntl, json, time
from .common import RUNS


@contextlib.contextmanager
def gpu(name):
    RUNS.mkdir(exist_ok=True)
    with (RUNS / "gpu.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX); t = time.time()
        try:
            yield
        finally:
            with (RUNS / "gpu_ledger.jsonl").open("a") as g:
                g.write(json.dumps(dict(job=name, start=int(t), seconds=round(time.time() - t, 1))) + "\n")
