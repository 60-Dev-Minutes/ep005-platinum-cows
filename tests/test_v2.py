"""The second attempt: past-only motion, networks that never read their own lessons, a wider blindfold, and a scorer that returns v1's numbers for v1's answers."""
import json, subprocess, sys
import cv2
import numpy as np
import pandas as pd
import pytest
from cowcam import seconds, v2
from cowcam.common import DATA, REPORTS, ROOT, RUNS, SYNTHETIC, folds

scored = pytest.mark.skipif(SYNTHETIC or not (RUNS / "oof/roster.parquet").exists(), reason="needs a scored run")
pictures = pytest.mark.skipif(SYNTHETIC or not (DATA / "frames/burst1080").exists(), reason="needs the frames")
trained = pytest.mark.skipif(not list((RUNS / "det").glob("*/best.pt")), reason="needs the first run's networks")


def scene(folder, t, shift, seed=0):
    """A textured patch on a flat floor, moved by shift pixels."""
    r = np.random.default_rng(seed); im = np.full((1080, 1920, 3), 90, np.uint8); coat = cv2.resize(r.integers(0, 255, (10, 14, 3), np.uint8), (180, 120), interpolation=cv2.INTER_CUBIC); x, y = 800 + shift, 500; im[y:y + 120, x:x + 180] = coat; cv2.imwrite(str(folder / f"{t}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])


@trained
def test_no_network_reads_a_segment_it_learned_from():
    for w in v2.sets():
        assert set(v2.drawer(w)) <= set(v2.tag(w)) and all(set(n) <= set(v2.tag(w)) for n in v2.inside(w))
    for w in v2.sets()[:10]: assert not set(v2.cross(w)) & set(w)
    for f, r in folds().items():
        w, e = v2.four(f); assert e == r["test"][0] and e not in w and len(w) == 4 and not {str(e)} & set("".join(v2.inside(w)) + v2.drawer(w))
        for x in w: assert [q for q in w if q != x] in v2.sets()[:10]


def test_motion_reads_only_the_past(tmp_path):
    from cowcam.v2net import read
    for l, s in ((0, 0), (1, -30), (2, -60), (4, -120), (-1, 40)): scene(tmp_path, 1000 - l, s)
    box = [np.array([790., 490., 990., 630.])]; X, M = read(tmp_path, 1000, box); assert np.abs(M.astype(int)).mean((0, 1, 2)).min() > 3
    scene(tmp_path, 1001, 300, seed=5); X2, M2 = read(tmp_path, 1000, box); assert (X == X2).all() and (M == M2).all()
    (tmp_path / "998.jpg").unlink(); M3 = read(tmp_path, 1000, box)[1]; assert not M3[..., 1].any() and (M3[..., [0, 2]] == M[..., [0, 2]]).all()


def test_motion_input_starts_neutral():
    import torch
    from cowcam.v2net import Net
    n = Net("convnext_tiny.in12k_ft_in1k", False, True).eval(); x, g, m = torch.randn(2, 3, 224, 224), torch.randn(2, next(p for p in n.geo.parameters()).shape[1]), torch.randn(2, 3, 224, 224)
    with torch.inference_mode(): a, b = n(x, g)[:2], n(x, g, m)[:2]
    assert all(torch.equal(p, q) for p, q in zip(a, b))


def test_a_box_is_carried_back_with_the_cow(tmp_path, monkeypatch):
    for l, s in ((0, 0), (1, -24), (2, -50), (4, -96)): scene(tmp_path, 1000 - l, s)
    monkeypatch.setattr(seconds, "OUT", tmp_path); r = seconds._carry((1000, np.array([[790., 490., 990., 630.]]), (0, 1, 2, 4)))[0]
    assert np.abs(r[:, 0] - [-24, -50, -96]).max() <= 4 and np.abs(r[:, 1]).max() <= 4 and r[:, 2].min() > .8


@scored
def test_extra_seconds_carry_their_own_label_and_avoid_segment_ends():
    from cowcam.common import segment_ranges
    S = pd.read_parquet(seconds.FILE).query("lag>0").sample(4000, random_state=0); Y = seconds.labels(); R = segment_ranges(); assert (Y.reindex(S.t).to_numpy()[np.arange(len(S)), S.cow - 1] == S.y).all()
    a, b = (np.array([R[g, c][k] for g, c in zip(S.group, S.chunk)]) for k in (0, 1)); assert (S.t - a >= seconds.EDGE).all() and (b - S.t > seconds.EDGE).all()


def test_a_rehearsal_never_uses_the_test_segment():
    for f, r in folds().items():
        with pytest.raises(SystemExit): v2.parts(f, r["test"][0])
        for x in v2.four(f)[0]: w, e, d = v2.parts(f, x); assert e == x and x not in w and len(w) == 3 and d != v2.parts(f)[2]


def test_a_step_made_from_changed_files_is_noticed(tmp_path, monkeypatch):
    monkeypatch.setattr(v2, "HOME", tmp_path); monkeypatch.setattr(v2, "STEPS", ("choose", "tables")); (tmp_path / "read").mkdir(); a, b = tmp_path / "read/a.npz", tmp_path / "choice_1.json"; a.write_bytes(b"one"); b.write_text("{}")
    assert v2.stale(1) == ["choose", "tables"]; v2._made(1, "choose", [a]); v2._made(1, "tables", [b, a]); assert v2.stale(1) == []
    b.write_text("{ }"); assert v2.stale(1) == ["tables"]; a.write_bytes(b"two"); assert v2.stale(1) == ["choose", "tables"]; a.unlink(); assert v2.stale(1) == ["choose", "tables"]


@pytest.mark.skipif(sys.platform != "darwin" or SYNTHETIC or not (RUNS / "net/123/model.pt").exists(), reason="needs macOS and the first run's networks")
@pytest.mark.parametrize("fold,x", [(1, None), (2, 3)])
def test_blindfold_opens_only_what_the_fold_needs(fold, x, monkeypatch):
    monkeypatch.setattr(v2, "chosen", lambda f: (v2.KINDS, {})); w, e, _ = v2.parts(fold, x); N = v2.needed(fold, x); nets = [p.parent.name for p in N if p.name in ("model.pt", "best.pt")]; assert len(nets) > 5 and all(set(n) <= set(v2.tag(w)) and str(e) not in n for n in nets)
    ok, note = v2.blind_test(fold, x, thin=50); assert ok, note
    code = "from cowcam import v2; import json; print(json.dumps([v2.inside(%r), v2.drawer(%r)]))" % (w, w); assert json.loads(v2.blind([sys.executable, "-c", code], fold, x, capture_output=True, text=True).stdout) == [v2.inside(w), v2.drawer(w)]


def test_one_thread_gives_the_same_trees():
    """In a process of its own: LightGBM and PyTorch bring rival OpenMP libraries and hang together."""
    code = """import numpy as np
from cowcam import behave, v2time
r = np.random.default_rng(0); X = r.normal(size=(1500, 12)).astype(np.float32); y = 1 + (np.digitize(X[:, 0] + .3 * r.normal(size=1500), np.linspace(-1.5, 1.5, 6)))
behave.LGB["num_threads"] = 4; a = behave.Booster(power=.3, seeds=(0,))._fit(X, y, (0,))[0].predict(X[:200]); b = v2time._fit(("lgbm_p3", 0, X, y, X[:200])); assert np.allclose(a, b)"""
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=100); assert r.returncode == 0, r.stderr[-500:]


def _herd():
    """Three segments, four cows; the answer depends only on the previous row, so a model without memory cannot find it."""
    r = np.random.default_rng(0); T = 100; k = pd.concat([pd.DataFrame(dict(t=np.repeat(np.arange(T) * 15 + 10000 * c, 4), cow=np.tile(range(1, 5), T), seg=c, chunk=c)) for c in (1, 2, 3)], ignore_index=True); X = r.normal(size=(len(k), 5)).astype(np.float32); X[::7, 2] = np.nan
    before = pd.Series(X[:, 0]).groupby([k.chunk, k.cow]).shift(1).fillna(0).to_numpy(); return dict(k=k, X=X, y=1 + 3 * (before > 0).astype(int), u=np.ones(len(k), bool))


def test_the_recurrent_model_remembers_and_never_looks_ahead(tmp_path, monkeypatch):
    from cowcam import v2seq
    monkeypatch.setitem(v2seq.CFG, "window", 32); D = _herd(); f = tmp_path / "m.pt"; v2seq.fit(D, f, seeds=(0,), half=1, log=lambda *a, **q: None); P = v2seq.proba(f, D["k"], D["X"]); assert (P.argmax(1) + 1 == D["y"]).mean() > .7
    early = (D["k"].t % 10000 <= 700).to_numpy(); assert np.allclose(v2seq.proba(f, D["k"][early], D["X"][early]), P[early], atol=1e-5)


def test_choices_are_judged_on_segments_the_thresholds_never_saw(monkeypatch):
    from cowcam import behave
    D = _herd(); D["k"]["visible"], D["k"]["age"] = True, 0.; seen = []; fit = behave.fit_bias; monkeypatch.setattr(behave, "fit_bias", lambda P, y, g: (seen.append(set(np.unique(g))), fit(P, y, g))[1]); P = np.full((len(D["y"]), 7), .01); P[np.arange(len(P)), D["y"] - 1] = .9
    r = v2.held_out(D, P); assert list(r) == [1, 2, 3] and all(g not in s and len(s) == 2 for g, s in zip(r, seen)) and all(abs(v[[0, 3]].mean() - 1) < 1e-9 for v in r.values())


def test_both_behaviour_models_count_the_same():
    r = np.random.default_rng(0); a, b = r.dirichlet(np.ones(7), 50), r.dirichlet(np.ones(7), 50); p = v2.pool(a, b); assert np.allclose(p.sum(1), 1) and np.allclose(p, v2.pool(b, a)) and np.allclose(v2.pool(a, a), a, atol=1e-4)


@trained
def test_every_fold_keeps_its_test_segment_out_of_its_tables():
    for f, r in folds().items():
        for x in v2.four(f)[0]: w = [q for q in v2.four(f)[0] if q != x]; assert not {r["test"][0], x} & {int(c) for n in v2.inside(w) + [v2.drawer(w)] for c in n}


def test_the_labelled_day_is_not_among_the_unlabelled_ones():
    from cowcam.moredays import OUT
    from cowcam.selftrain import DAY
    from cowcam.common import local
    assert local(DAY[0]) == local(DAY[1]) == "00:00:00" and DAY[1] - DAY[0] == 86400
    from cowcam.common import segment_ranges
    T = np.array([int(p.stem) for p in OUT.glob("*.jpg")]); assert not ((T >= DAY[0]) & (T < DAY[1])).any()
    assert not any(((T > a - seconds.EDGE) & (T < b + seconds.EDGE)).any() for a, b in segment_ranges().values())          # nor within the buffer around any labelled segment


def test_self_made_labels_come_only_from_the_same_segments(monkeypatch, tmp_path):
    from cowcam import selftrain
    used = []; f = tmp_path / "vit/123/model.pt"; f.parent.mkdir(parents=True); f.touch(); monkeypatch.setattr(v2, "HOME", tmp_path); monkeypatch.setattr(selftrain, "teach", lambda w, **k: used.append(("first", v2.tag(w)))); monkeypatch.setattr(selftrain, "teach_again", lambda w, reader, **k: reader("boxes", "folder")); monkeypatch.setattr(v2, "look", lambda kind, n, det, folder=None: used.append((kind, n, folder)))
    v2.lessons("vit", [1, 2, 3]); assert used == [("first", "123")]
    v2.lessons("days", [1, 2, 3]); assert used[1:] == [("first", "123"), ("vit", "123", "folder")]
    with pytest.raises(SystemExit): v2.lessons("days", [1, 2, 4])          # never another segment's transformer


@pictures
def test_faster_reader_agrees_with_the_first():
    from cowcam import cropnet, v2net
    from cowcam.stages import detect, frames_for
    f = RUNS / "net/123/model.pt"
    if not f.exists(): pytest.skip("no weights here")
    det = detect("budget1080", [1, 2, 3], 4); det = det[det.t.isin(sorted(det.t.unique())[::400])].reset_index(drop=True); fr = frames_for("budget1080", [4]); I, B = cropnet.predict(f, det, fr)[:2]; J, D = v2net.predict(f, det, fr)
    assert (I.argmax(1) == J.argmax(1)).mean() > .97 and (B.argmax(1) == D.argmax(1)).mean() > .97 and np.abs(np.exp(I) - np.exp(J)).mean() < .01 and np.abs(np.exp(B) - np.exp(D)).mean() < .01


@scored
def test_new_scorer_returns_the_first_runs_numbers(tmp_path, monkeypatch):
    from cowcam import v2eval as E
    for p in (RUNS / "oof/budget1080").glob("*.parquet"): d = tmp_path / "oof" / p.stem[-1]; d.mkdir(parents=True, exist_ok=True); (d / p.name).symlink_to(p)
    (tmp_path / "frozen.json").write_text(json.dumps(dict(hash="test")))
    monkeypatch.setattr(E, "HOME", tmp_path); monkeypatch.setattr(E, "FROZEN", tmp_path / "frozen.json"); monkeypatch.setattr(E, "OUT", tmp_path / "r.json"); monkeypatch.setattr(E, "frozen_state", lambda: (True, [])); r = E.evaluate(reps=20, log=lambda *_: None); m = json.loads((REPORTS / "metrics.json").read_text())
    assert all(r[a]["macro_f1"] == m[b]["macro_f1"] for a, b in (("B", "B_all16"), ("C_camera", "C_camera"), ("C_sensor", "C_sensor"))) and r["deltas"]["B_vs_v1"] == 0 and r["level_if_it_had_been_first"] == m["verdict"]["tier"] and json.loads(json.dumps(r["identity"], default=float)) == m["identity"]
    assert not list((tmp_path / "oof").glob("**/roster*")) and (tmp_path / "scored/roster.parquet").exists()          # labels never land where the blindfold opens


def test_nothing_changed_since_the_second_freeze():
    if not v2.FROZEN.exists() or not (v2.HOME / "vit").exists(): pytest.skip("no frozen second run here")
    assert v2.frozen_state() == (True, [])


def _eyes(day=1690600000):
    from cowcam import eyes
    d = pd.DataFrame(dict(t=[day, day, day + 180, day + 180], x1=[750., 752, 750, 300], y1=[80.] * 4, x2=[840., 842, 840, 400], y2=[170.] * 4, conf=.9)); d[eyes.B] = np.array([[.05, .15, .1, .3, .3, .05, .05]] * 4); d["draw"] = 1.0; d.loc[1, "y1"] = 120.
    c = pd.DataFrame([dict(seg=g, y=y, a=a, sure=2) for g in (1, 2, 3, 4) for y, a in [(5, 5)] * 8 + [(5, 4)] * 2 + [(4, 4)] * 9 + [(4, 5)]]); return eyes, d, c


def test_labels_by_eye_are_trusted_only_as_far_as_the_sets_own_segments_show():
    eyes, d, c = _eyes(); T = eyes.trust(c, [1, 2, 3]); q = c.copy(); q.loc[q.seg == 4, "a"] = 2; assert eyes.trust(q, [1, 2, 3]) == T and eyes.trust(q, [2, 3, 4]) != eyes.trust(c, [2, 3, 4])
    assert T["licking"] > T["perhaps licking"] > 0 > T["perhaps not"] > T["not licking"]


def test_a_label_by_eye_moves_only_the_cow_it_belongs_to():
    eyes, d, c = _eyes(); ask = eyes.asks(d); assert ask.tolist() == [True, True, True, False]          # the last cow stands elsewhere
    L = d.iloc[[0, 2, 3]][["t", *eyes.C]].assign(a=[5, 4, 5], sure=[3, 3, 3]).reset_index(drop=True); m, w = eyes.merge(d, L, eyes.trust(c, [1, 2, 3]), ask); assert w.tolist() == [0, 2]
    b, o = m[eyes.B].to_numpy(), d[eyes.B].to_numpy(); T = eyes.trust(c, [1, 2, 3]); odds = lambda n: .3 / .7 * np.exp(eyes.PUSH * T[n]); assert np.allclose(b.sum(1), 1) and np.allclose(b[[0, 2], 4], [odds(n) / (1 + odds(n)) for n in ('licking', 'not licking')]) and b[0, 4] > .5 > .2 > b[2, 4] and b[2].argmax() == 3 and np.array_equal(b[[1, 3]], o[[1, 3]]); share = o.mean(0) ** .6
    assert m.draw[1] == m.draw[3] == 1 and np.allclose(m.draw[[0, 2]], [2 * (b[i] / share).sum() / (o[i] / share).sum() for i in (0, 2)])          # drawn twice as often as its new behaviour alone would give


def test_a_box_that_holds_no_cow_teaches_nothing():
    eyes, d, c = _eyes(); d["wi"] = d["wb"] = 1.0; L = d.iloc[[0]][["t", *eyes.C]].assign(a=eyes.NOT_A_COW, sure=3); m, w = eyes.merge(d, L, eyes.trust(c, [1]), eyes.asks(d))
    assert w.tolist() == [0] and m.loc[0, ["wi", "wb", "draw"]].tolist() == [0, 0, 0] and m.drop(0).equals(d.drop(0))


def test_labels_by_eye_never_come_from_the_labelled_day():
    from cowcam.selftrain import DAY
    eyes, d, c = _eyes(DAY[0] + 5000)
    with pytest.raises(AssertionError): eyes.merge(d, d[["t", *eyes.C]].assign(a=5, sure=3), eyes.trust(c, [1]), eyes.asks(d))
    if (eyes.HOME / "mineral.parquet").exists(): t = eyes.load("mineral").t; assert not ((t >= DAY[0]) & (t < DAY[1])).any()
