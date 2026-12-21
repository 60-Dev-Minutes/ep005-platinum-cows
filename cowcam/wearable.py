"""UWB location + head direction random forest: the authors' preprocessing, on an auditable grid.

Official recipe: head direction averaged within each second then sampled at UWB times (15 s);
features x,y,z,roll,pitch,yaw; RandomForest(100, balanced, seed 42) fit on train+val.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .common import RAW, TAGGED, folds, segment_of

S = RAW / "sensor_data"
FEAT = ["coord_x_cm", "coord_y_cm", "coord_z_cm", "roll", "pitch", "yaw"]


def load():
    out = []
    for c in TAGGED:
        u = pd.read_csv(S / f"main_data/uwb/T{c:02d}/T{c:02d}_0725.csv"); h = pd.read_csv(S / f"sub_data/head_direction/T{c:02d}/T{c:02d}_0725.csv")
        h["timestamp"] = np.floor(h.timestamp).astype(int); h = h.groupby("timestamp")[["roll", "pitch", "yaw"]].mean()
        u["timestamp"] = u.timestamp.astype(int)
        d = u.join(h, on="timestamp"); d["cow"] = c; out.append(d.rename(columns={"timestamp": "t"})[["t", "cow", *FEAT]])
    return pd.concat(out, ignore_index=True)


def predict_all(G):
    """G: truth grid for the ten tagged cows. Returns fold,t,cow,p,available for test rows."""
    from sklearn.ensemble import RandomForestClassifier
    X = load(); D = G[G.cow.isin(TAGGED) & (G.y > 0)].merge(X, on=["t", "cow"], how="left"); D["ok"] = D[FEAT].notna().all(axis=1); out = []
    for f, r in folds().items():
        tr = D[D.chunk.isin(r["train"] + r["val"]) & D.ok]; te = D[D.chunk.isin(r["test"])].copy()
        # author row order (cow, then group/segment) matters for bit-exact forests
        tr = pd.concat([g for role in ("train", "val") for grp in (1, 2) for k in r[role] for g in [tr[(tr.group == grp) & (tr.chunk == k)].sort_values(["cow", "t"])]])
        m = RandomForestClassifier(100, random_state=42, class_weight="balanced", n_jobs=4).fit(tr[FEAT].to_numpy(), tr.y.to_numpy())
        te["p"] = 0; te.loc[te.ok, "p"] = m.predict(te.loc[te.ok, FEAT].to_numpy()); te["conf"] = 0.0
        te.loc[te.ok, "conf"] = m.predict_proba(te.loc[te.ok, FEAT].to_numpy()).max(1); te["fold"] = f
        out.append(te[["fold", "group", "chunk", "t", "cow", "y", "p", "conf", "ok"]])
    return pd.concat(out, ignore_index=True)
