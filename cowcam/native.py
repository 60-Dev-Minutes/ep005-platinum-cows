"""Native-resolution control at the classification stage (off the medal board).

Same recipe, same folds, crops cut from the 4480x2800 originals instead of the budget frames. Both networks are
scored on the same test cow-times, using the human boxes for both (oracle localisation), so only pixel detail differs.
"""
from __future__ import annotations
import json, sys
import numpy as np
import pandas as pd
from .common import DATA, REPORTS, RUNS, folds
from .stages import tag, train_net


def train():
    from .jobs import gpu
    for f, r in folds().items():
        with gpu(f"native_fold{f}"): train_net("native", r["train"], suffix="_native")


def compare():
    from . import cropnet as N
    from .score import summarise
    from .jobs import gpu
    out = {}
    for prof, suf, WH in (("budget1080", "", (1920, 1080)), ("native", "_native", (4480, 2800))):
        d = pd.read_parquet(DATA / f"crops/{prof}.parquet"); d["row"] = np.arange(len(d)); X = np.load(DATA / f"crops/{prof}.npy", mmap_mode="r"); res = []
        for f, r in folds().items():
            net, cfg, _ = N.load(RUNS / f"net{suf}/{tag(r['train'])}/model.pt"); v = d[(d.chunk == r["test"][0]) & (d.y > 0)].sort_values(["t", "cow"]); I, B = [], []
            with gpu(f"native_compare_{prof}_{f}"):
                for k in range(0, len(v), 256):
                    a, b, _ = N._fwd(net, cfg, WH, v.iloc[k:k + 256], X[v.row.to_numpy()[k:k + 256]], N.pick_device()); I.append(a); B.append(b)
            I, B = np.concatenate(I), np.concatenate(B); res.append(dict(fold=f, id_acc=float((I.argmax(1) + 1 == v.cow).mean()), beh=summarise(v.y, B.argmax(1) + 1)["macro_f1"], n=len(v)))
        out[prof] = dict(id_accuracy=float(np.mean([x["id_acc"] for x in res])), behaviour_macro_f1_visible=float(np.mean([x["beh"] for x in res])), folds=res)
    out["note"] = "human boxes for both arms; visible cows only; identical cow-times; not end to end"; (REPORTS / "native_control.json").write_text(json.dumps(out, indent=1)); return out


if __name__ == "__main__":
    {"train": train, "compare": compare}[sys.argv[1]]()
