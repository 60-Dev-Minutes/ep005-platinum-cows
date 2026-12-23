"""Post-verdict pieces: past-only bursts, one-to-one tracks, honest GPU hours, and public numbers equal to the saved results."""
import json, subprocess, sys
import pandas as pd
import pytest
from cowcam import burst, digest, extra, selftrain
from cowcam.common import DATA, REPORTS, ROOT, RUNS, SYNTHETIC

scored = pytest.mark.skipif(SYNTHETIC or not (REPORTS / "metrics.json").exists(), reason="needs a scored run")
labelled = pytest.mark.skipif(not (DATA / "raw/visual_data").exists() or not (RUNS / "oof/budget1080").exists(), reason="needs the dataset's labels and this machine's predictions")


def test_burst_reads_only_the_past():
    assert min(burst.LAGS) == 0
    for t in (1000, 5000): assert max(burst.wanted(instants=[t])) == t


def test_tracks_are_one_to_one_and_stop_at_gaps():
    d = pd.DataFrame([(0, 0, 0, 10, 10), (0, 20, 0, 30, 10), (60, 1, 0, 11, 10), (60, 21, 0, 31, 10), (400, 1, 0, 11, 10)], columns=["t", "x1", "y1", "x2", "y2"]); a = selftrain.tracks(d, 90, .6)
    assert a[0] == a[2] and a[1] == a[3] and a[0] != a[1] and a[4] not in a[:4]


def test_a_pause_is_not_counted_as_gpu_time(tmp_path, monkeypatch):
    (tmp_path / "gpu_ledger.jsonl").write_text(json.dumps(dict(job="x", start=0, seconds=4 * 3600)) + "\n")
    for n, s in dict(a=900, b=900, c=900, d=11700).items(): (tmp_path / "net" / n).mkdir(parents=True); (tmp_path / "net" / n / "meta.json").write_text(json.dumps(dict(seconds=s)))
    monkeypatch.setattr(extra, "RUNS", tmp_path); assert extra.gpu_hours() == (4.0, 3.0)


def test_inputs_match_the_committed_fingerprints():
    want = json.loads(digest.F.read_text())["sets"]; have = digest.digest()
    if not have: pytest.skip("no data here")
    assert all(have[k] == want[k] for k in have)


@scored
def test_summary_and_video_numbers_come_from_the_result():
    m = json.loads((REPORTS / "metrics.json").read_text()); s = (ROOT / "docs/SUMMARY.md").read_text(); assert f"Level reached: {m['verdict']['tier']}." in s
    for k in ("B_all16", "C_camera", "C_sensor"): assert f"{m[k]['macro_f1']:.3f}" in s
    f = REPORTS / "local/promo/promo.json"
    if f.exists():
        d = json.loads(f.read_text()); assert d["scores"]["now"] == m["B_all16"]["macro_f1"] and d["tier"] == m["verdict"]["tier"] and abs(d["agree"] - d["day"]) < .01 and abs(d["still_right"] / d["still_seen"] - .857) < .06


@scored
@labelled
def test_a_second_scorer_agrees():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/independent_score.py")], capture_output=True, text=True); assert "MATCHES metrics.json: True True True True" in r.stdout, r.stdout + r.stderr


def _key(times, segs):
    import numpy as np
    n = len(times); return pd.DataFrame(dict(t=np.repeat(times, 16), cow=np.tile(range(1, 17), n), seg=np.repeat(segs, 16), visible=True, chunk=1))


def test_recurrent_windows_never_look_ahead_or_across_a_break():
    from cowcam.compare import STEPS, _windows
    t = [15 * i for i in range(12)] + [15 * i + 9000 for i in range(12)] + [15 * i + 9400 for i in range(5)]; s = [1] * 12 + [2] * 17; k = _key(t, s); W = _windows(k); T, C, S = (k[c].to_numpy() for c in ("t", "cow", "seg"))
    assert (W[:, -1] == range(len(k))).all()
    for j in range(STEPS):
        m = W[:, j] >= 0; a = W[m, j]; assert (T[a] == T[m] - 15 * (STEPS - 1 - j)).all() and (C[a] == C[m]).all() and (S[a] == S[m]).all()
    assert (W[16 * 12:16 * 13, :-1] == -1).all() and (W[16 * 24:16 * 25, :-1] == -1).all() and (W[16 * 11] >= 0).all()


def test_transition_model_is_causal():
    import numpy as np
    from cowcam.compare import _transition
    r = np.random.default_rng(0); n = 60; k = _key([15 * i for i in range(n)], [1] * n); k["visible"] = r.random(len(k)) < .7; cols = np.array(["p_" + b for b in ("walk", "stand", "fup", "fdn", "lick", "drink", "lie")]); X = r.dirichlet(np.ones(7), len(k)); X[~k.visible.to_numpy()] = np.nan; y = r.integers(1, 8, len(k))
    z = dict(cols=cols, Xt=X, yt=y, use=np.ones(len(k), bool), Xv=X.copy()); a = _transition(z, k, k)[1]; z["Xv"] = X.copy(); z["Xv"][16 * 40:] = np.roll(X[16 * 40:], 3, 1); b = _transition(z, k, k)[1]
    assert np.allclose(a[:16 * 40], b[:16 * 40]) and not np.allclose(a[16 * 40:], b[16 * 40:]) and np.allclose(a.sum(1), 1)


def test_the_published_number_of_settings_is_the_number_tried():
    from cowcam import behave, final
    n = (len(final.MODELS) + 1) * len(final.ENSEMBLES) * len(behave.TIMEOUTS)
    assert f"{len(final.ASSOC)} naming settings and {n} behaviour settings" in (ROOT / "docs/EXPERIMENTS.md").read_text()
    d = pd.read_csv(ROOT / "reports/parameter_search.csv"); assert d.groupby("fold").size().tolist() == [n] * 5
