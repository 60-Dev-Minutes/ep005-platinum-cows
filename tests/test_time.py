import numpy as np
from cowcam.common import segment_ranges, segment_of, folds, unix, local


def test_segments_do_not_overlap():
    r = sorted(segment_ranges().values())
    assert all(a[1] <= b[0] for a, b in zip(r, r[1:])) and len(r) == 10


def test_boundary_is_half_open():
    t = unix("2023-07-25 06:00:00"); g, c = segment_of([t - 1, t]); assert list(g) == [1, 2] and list(c) == [2, 1]


def test_units_and_midnight():
    assert unix("2023-07-25 00:00:00") == 1690261200          # seconds, CDT
    assert local(1690261200) == "00:00:00" and local(1690261200 + 86400) == "00:00:00"
    g, c = segment_of([unix("2023-07-25 23:57:16"), unix("2023-07-25 02:00:00")]); assert not g.any()


def test_every_segment_tested_once():
    f = folds(); assert sorted(x for v in f.values() for x in v["test"]) == [1, 2, 3, 4, 5]
    for v in f.values(): assert not (set(v["train"]) & set(v["test"]) or set(v["val"]) & set(v["test"]) or set(v["train"]) & set(v["val"]))
