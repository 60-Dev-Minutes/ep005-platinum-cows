"""Zero-shot stress tests: frozen budget models on test frames degraded differently. Never used for selection."""
from __future__ import annotations
import json, sys
from .common import RUNS, folds, frame_times, segment_of
from .degrade import PROFILES, build, native_dir

STRESS = ["s720", "s480", "s360", "jpeg30", "blur", "noise", "lowlight", "obstruct"]


def frames(profile):
    """Degrade only the test-segment frames from the native originals (before any model reads them)."""
    import numpy as np
    ts = np.array(frame_times(native_dir())); build(profile, times=ts.tolist())


def run(profiles=STRESS):
    from .__main__ import predict
    for p in profiles:
        frames(p); predict(run=p, frames=p)


if __name__ == "__main__":
    run(sys.argv[1:] or STRESS)
