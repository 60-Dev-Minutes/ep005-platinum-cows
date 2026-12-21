import numpy as np, pandas as pd, pytest
from cowcam import behave, associate
WH = (1920, 1080)


def fake(T=60, n=10, seed=0):
    r = np.random.default_rng(seed); rows = []; I = []; B = []
    c = r.uniform([300, 300], [1600, 900], (n, 2))
    for t in range(T):
        c = c + r.normal(0, 8, c.shape)
        for k in range(n):
            if r.random() < .15: continue
            rows.append((1000 + 15 * t, c[k, 0] - 80, c[k, 1] - 50, c[k, 0] + 80, c[k, 1] + 50, r.uniform(.3, 1)))
            i = r.normal(0, 1, 16); i[k] += 3; I.append(i - np.logaddexp.reduce(i)); b = r.normal(0, 1, 7); B.append(b - np.logaddexp.reduce(b))
    return pd.DataFrame(rows, columns=["t", "x1", "y1", "x2", "y2", "conf"]), np.array(I), np.array(B), [1000 + 15 * t for t in range(T)]


def test_future_cannot_change_the_past():
    d, I, B, ts = fake(); seg = np.r_[np.ones(30, int), np.full(30, 2)]
    k0, X0, _ = behave.table(d, I, B, ts, seg, WH)
    d2, I2, B2 = d.copy(), I.copy(), B.copy(); f = (d.t > ts[20]).to_numpy()
    d2.loc[f, ["x1", "x2"]] += 200; I2[f] = I2[f][:, ::-1]; B2[f] = B2[f][:, ::-1]
    k1, X1, _ = behave.table(d2, I2, B2, ts, seg, WH)
    n = 21 * 16; np.testing.assert_array_equal(X0[:n], X1[:n]); assert not np.array_equal(np.nan_to_num(X0[n:]), np.nan_to_num(X1[n:]))


def test_state_resets_at_segment_boundary_and_gap():
    d, I, B, ts = fake(); seg = np.r_[np.ones(30, int), np.full(30, 2)]
    k, X, _ = behave.table(d, I, B, ts, seg, WH)
    m = (d.t >= ts[30]).to_numpy(); k2, X2, _ = behave.table(d[m].reset_index(drop=True), I[m], B[m], ts[30:], seg[30:], WH)
    np.testing.assert_array_equal(X[30 * 16:], X2)
    ts2 = ts[:30] + [t + 600 for t in ts[30:]]; d3 = d.copy(); d3.loc[m, "t"] += 600
    _, X3, _ = behave.table(d3, I, B, ts2, np.ones(60, int), WH); np.testing.assert_array_equal(X3[30 * 16:], X2)


def test_one_cow_one_box_per_frame():
    d, I, B, ts = fake(); a = associate.run(d, I, ts, np.ones(60, int))
    assert not a.duplicated(["t", "cow"]).any() and not a.duplicated(["det"]).any() and a.cow.between(1, 16).all()


def test_dropped_frame_and_expiry():
    d, I, B, ts = fake(); d = d[d.t != ts[10]]; m = d.index.to_numpy(); d = d.reset_index(drop=True)
    k, X, _ = behave.table(d, I[m], B[m], ts, np.ones(60, int), WH)
    P = np.full((len(k), 7), 1 / 7); o = behave.decide(k, P, 0); assert (o[o.t == ts[10]].p == 0).all()
    o = behave.decide(k, P, 60); assert (o[(o.source == "inferred")].age <= 60).all() and (o[o.source == "unknown"].age > 60).all()
    assert len(o) == 60 * 16 and not o.duplicated(["t", "cow"]).any()
