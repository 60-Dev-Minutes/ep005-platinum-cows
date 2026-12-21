import numpy as np, pandas as pd, pytest
from cowcam import score as S


def mk(y, p):
    t = pd.DataFrame(dict(t=range(len(y)), cow=1, y=y)); q = pd.DataFrame(dict(t=range(len(p)), cow=1, p=p))
    return t, q


def test_hand_computed():
    # walking: TP1 FN1 FP1 -> 2/(2+1+1)=.5 ; standing: TP1 FN1(missing) FP1 -> .5 ; others absent -> 0
    r = S.summarise([1, 1, 2, 2, 2], [1, 2, 2, 0, 1])
    assert r["f1"]["walking"] == .5
    assert r["f1"]["standing"] == pytest.approx(2 * 1 / (2 * 1 + 1 + 2))
    assert r["macro_f1"] == pytest.approx((.5 + .4) / 7) and "lying" in r["absent"]
    assert r["coverage"] == pytest.approx(.8)


def test_perfect_and_all_missing():
    y = [1, 2, 3, 4, 5, 6, 7]
    assert S.summarise(y, y)["macro_f1"] == 1.0
    assert S.summarise(y, [0] * 7)["macro_f1"] == 0.0


def test_missing_rows_stay_in_grid():
    t, q = mk([1, 2, 3], [1, 2, 3])
    p = S.align(t, q.iloc[:1])
    assert list(p) == [1, 0, 0] and S.summarise(t.y, p)["n"] == 3


def test_wrong_id_scores_under_predicted_identity():
    t = pd.DataFrame(dict(t=[0, 0], cow=[1, 2], y=[7, 6])); q = pd.DataFrame(dict(t=[0, 0], cow=[2, 1], p=[7, 6]))
    assert S.summarise(t.y, S.align(t, q))["macro_f1"] == 0


def test_duplicate_answers_and_bad_codes_rejected():
    t, q = mk([1, 2], [1, 2])
    with pytest.raises(ValueError): S.align(t, pd.concat([q, q]))
    with pytest.raises(ValueError): S.align(t, q.assign(p=9))


def test_matches_sklearn():
    from sklearn.metrics import f1_score
    r = np.random.default_rng(0); y = r.integers(1, 8, 2000); p = r.integers(0, 8, 2000)
    assert S.summarise(y, p)["macro_f1"] == pytest.approx(f1_score(y, p, labels=range(1, 8), average="macro", zero_division=0))


OK = dict(folds_complete=True, comparator_verified=True, frozen=True, leakage_ok=True, alignment_ok=True)


def test_threshold_tie_is_not_a_win():
    assert S.verdict(.737, .8, .7, **OK)["tier"] == "Silver"
    assert S.verdict(.7370001, .7370001, .7370001, **OK)["tier"] == "Gold"
    assert S.verdict(.75, .75, .74, **OK)["tier"] == "Platinum"


@pytest.mark.parametrize("bad", [dict(folds_complete=False), dict(comparator_verified=False), dict(frozen=False), dict(leakage_ok=False),
                                 dict(alignment_ok=False), dict(synthetic=True), dict(oracle=True), dict(pilot=True)])
def test_platinum_refused(bad):
    v = S.verdict(.9, .9, .5, **{**OK, **bad})
    assert v["tier"] != "Platinum" and v["platinum"] == "unverified"


def test_missing_fold_raises():
    with pytest.raises(ValueError): S.fold_mean({1: dict(macro_f1=1)})


def test_bootstrap_zero_delta():
    r = np.random.default_rng(1); n = 4000
    d = pd.DataFrame(dict(fold=np.repeat([1, 2], n // 2), seg=np.repeat([1, 2], n // 2), t=np.tile(np.repeat(np.arange(n // 32) * 60, 16), 2), y=r.integers(1, 8, n)))
    d["a"] = d.y
    d["b"] = d.y
    o = S.paired_bootstrap(d, reps=200); assert o["delta_ci"] == [0, 0]
