"""End-to-end checks. The synthetic world uses the real code on CPU in its own home directory."""
import hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest

ROOT = Path(__file__).resolve().parents[1]; SYN = ROOT / "runs/synthetic"
env = {**os.environ, "COWCAM_HOME": str(SYN), "COWCAM_DEVICE": "cpu", "PYTHONPATH": str(ROOT)}
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def py(code, **kw): return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, **kw)


@pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS only")
def test_sandbox_hides_every_label_path():
    r = py("from cowcam.sandbox import self_test; ok, n = self_test(); print(ok, n); assert ok"); assert r.returncode == 0, r.stdout + r.stderr


@pytest.fixture(scope="module")
def synthetic():
    if not (SYN / "runs/oof/budget1080/fold_1.parquet").exists():
        subprocess.run([sys.executable, "-m", "cowcam", "smoke"], cwd=ROOT, check=True, capture_output=True)
    return SYN


def test_resume_changes_nothing(synthetic):
    f = synthetic / "runs/oof/budget1080/fold_1.parquet"; before = h(f)
    r = subprocess.run([sys.executable, "-m", "cowcam", "smoke"], cwd=ROOT, capture_output=True, text=True); assert r.returncode == 0, r.stderr[-800:]
    assert h(f) == before


def test_hiding_labels_leaves_inference_identical(synthetic):
    """Same inference outside the sandbox (labels readable) gives byte-identical answers."""
    for st in ("vision", "infer"):
        r = py(f"from cowcam.final import {st}; print({st}(1, dest='oof_unsandboxed'))"); assert r.returncode == 0, r.stderr[-800:]
    for n in ("vision_1.npz", "det_1.parquet"):
        a, b = synthetic / "runs/oof/budget1080" / n, synthetic / "runs/oof_unsandboxed/budget1080" / n
        if n.endswith("npz"): [np.testing.assert_allclose(np.load(a)[k], np.load(b)[k], atol=1e-5) for k in ("I", "B")]
        else: pd.testing.assert_frame_equal(pd.read_parquet(a), pd.read_parquet(b))
    a = pd.read_parquet(synthetic / "runs/oof/budget1080/fold_1.parquet"); b = pd.read_parquet(synthetic / "runs/oof_unsandboxed/budget1080/fold_1.parquet")
    pd.testing.assert_frame_equal(a, b)


def test_predictions_carry_required_fields(synthetic):
    p = pd.read_parquet(synthetic / "runs/oof/budget1080/fold_1.parquet")
    for c in ("run", "fold", "camera", "t", "local", "cow", "p", "conf", "source", "age"): assert c in p
    assert p.camera.eq(1).all() and not p.duplicated(["t", "cow"]).any() and set(p.source) <= {"observed", "inferred", "unknown"}
    assert (p.p == 0).eq(p.source == "unknown").all()


def test_synthetic_refuses_a_tier(synthetic):
    m = json.loads((synthetic / "reports/metrics.json").read_text()); assert m["verdict"]["tier"] == "None" and "synthetic data" in m["verdict"]["blockers"]


@pytest.mark.skipif(not (ROOT / "runs/final/fold_1/model.joblib").exists(), reason="needs the real fold 1 selection")
def test_shuffled_time_control():
    """Labels shifted in time against the features (development data only) must collapse the score."""
    code = """
import numpy as np, joblib
from cowcam import final, behave
from cowcam.truth import dev
M = joblib.load('runs/final/fold_1/model.joblib'); o = final.outputs(1); Yt, Yv = dev(1, 'train'), dev(1, 'val')
kt, Xt, cols = final.build(o, 'budget1080', [1, 2, 3], M['assoc'], {c: None for c in (1, 2, 3)}); kv, Xv, _ = final.build(o, 'budget1080', [4], M['assoc'], {4: None})
Ys = Yt.copy(); Ys['t'] = Ys.groupby('chunk').t.transform(lambda s: np.roll(s.to_numpy(), len(s) // 2)); y, use = final.rows_for_training(kt, Ys)
m = behave.Booster(power=.3, seeds=(0,)).fit(Xt[use], y[use], kt.chunk.to_numpy()[use], cols); yv, _ = final.rows_for_training(kv, Yv); e = yv > 0
s = behave.macro(yv[e], behave.decide(kv, m.proba(Xv), M['timeout']).p.to_numpy()[e]); print(s); assert s < 0.35, s
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True); assert r.returncode == 0, r.stdout + r.stderr[-1500:]
