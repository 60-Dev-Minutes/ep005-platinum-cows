"""Does identity lean on something the cows wear? (Post-verdict diagnostic on validation segments; never used for selection.)

Ten of the sixteen cows carry the research sensors in this footage, and many wear ear tags. If the camera named cows by
their hardware, "replacing the collar" would be circular. Four checks, all with networks that never saw the segment:

  1. natural control   cows 11-16 wear no research sensor. Are they recognised as well as cows 1-10?
  2. visibility        can generic features tell a sensor-wearing cow from a bare one, for cows held out of the probe?
  3. cue removal       ear-tag colours painted out, all colour removed, fine detail (tag numbers, straps) blurred away
  4. local occlusion   a collar-sized patch hidden anywhere on the cow, including the single most damaging place
"""
from __future__ import annotations
import json, os, subprocess, sys
import cv2
import numpy as np
import pandas as pd
from .common import DATA, REPORTS, ROOT, RUNS, TAGGED, folds
from .crops import SIDE, WIN

N_PER_FOLD, G = 1600, 4
F = RUNS / "shortcuts.npz"


def sample():
    d = pd.read_parquet(DATA / "crops/budget1080.parquet"); d["row"] = np.arange(len(d)); out = []
    for f, r in folds().items():
        v = d[(d.chunk == r["val"][0]) & (d.y > 0)]; k = N_PER_FOLD // 16
        out.append(pd.concat([g.sample(min(k, len(g)), random_state=0) for _, g in v.groupby("cow")]).assign(fold=f))
    return pd.concat(out, ignore_index=True)


def no_tags(u, box):
    """Small saturated yellow spots on the cow (the ear tags) replaced by the median of their surroundings. Crops are BGR."""
    h = cv2.cvtColor(u, cv2.COLOR_BGR2HSV); m = ((h[..., 0] > 16) & (h[..., 0] < 40) & (h[..., 1] > 85) & (h[..., 2] > 105)).astype(np.uint8)
    x1, y1, x2, y2 = box; k = np.zeros_like(m); k[max(0, y1):y2, max(0, x1):x2] = 1; m = cv2.dilate(m * k, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); small = np.isin(lab, [i for i in range(1, n) if 9 < st[i, 4] < 260]); b = cv2.medianBlur(u, 21); return np.where(small[..., None], b, u), bool(small.any())


def boxes(d):
    """Each cow's own box in stored-crop pixels."""
    w, h = (d.x2 - d.x1).to_numpy(), (d.y2 - d.y1).to_numpy(); m = np.maximum(w, h); a, b = SIDE / 2 * w / m / WIN, SIDE / 2 * h / m / WIN; c = SIDE / 2
    return [tuple(int(round(v)) for v in (c - p, c - q, c + p, c + q)) for p, q in zip(a, b)]


def patches(d):
    """Pixel rectangles of a GxG grid over each cow's own box, in stored-crop coordinates."""
    w, h = (d.x2 - d.x1).to_numpy(), (d.y2 - d.y1).to_numpy(); m = np.maximum(w, h); hw, hh = SIDE / 2 * w / m / WIN, SIDE / 2 * h / m / WIN; c = SIDE / 2
    return [[(int(c - a + 2 * a * i / G), int(c - b + 2 * b * j / G), int(np.ceil(c - a + 2 * a * (i + 1) / G)), int(np.ceil(c - b + 2 * b * (j + 1) / G))) for a, b in zip(hw, hh)] for j in range(G) for i in range(G)]


def vision():
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/hf"))
    import timm, torch
    from . import cropnet as N
    from .jobs import gpu
    from .stages import tag
    D = sample(); X = np.load(DATA / "crops/budget1080.npy", mmap_mode="r"); U = X[D.row.to_numpy()]; dev = N.pick_device(); names = ["as seen", "ear tags painted out", "no colour", "fine detail blurred"]
    T, has = zip(*[no_tags(u, b) for u, b in zip(U, boxes(D))]); V = {"as seen": U, "ear tags painted out": np.stack(T), "no colour": np.stack([cv2.cvtColor(cv2.cvtColor(u, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) for u in U]), "fine detail blurred": np.stack([cv2.GaussianBlur(u, (0, 0), 3.0) for u in U])}
    B = np.stack([cv2.GaussianBlur(u, (0, 0), 22) for u in U]); R = patches(D); true = np.zeros((len(D), len(names) + G * G), np.float32); top = np.zeros_like(true, int)
    with gpu("shortcut_test"):
        for f, r in folds().items():
            ix = np.flatnonzero(D.fold == f); net, cfg, WH = N.load(RUNS / f"net/{tag(r['train'])}/model.pt")
            def go(u, k):
                p = np.concatenate([N._fwd(net, cfg, WH, D.iloc[ix[a:a + 256]], u[a:a + 256], dev)[0] for a in range(0, len(ix), 256)]); top[ix, k] = p.argmax(1) + 1; true[ix, k] = p[np.arange(len(ix)), D.cow.to_numpy()[ix] - 1]
            for k, n in enumerate(names): go(V[n][ix], k)
            for q in range(G * G):
                u = U[ix].copy()
                for a, i in enumerate(ix): x1, y1, x2, y2 = R[q][i]; u[a, y1:y2, x1:x2] = B[i, y1:y2, x1:x2]
                go(u, len(names) + q)
        m = timm.create_model("convnext_tiny.in12k_ft_in1k", pretrained=True, num_classes=0).to(dev).eval(); E = []      # ImageNet features: never told who is who
        with torch.inference_mode():
            for a in range(0, len(D), 256):
                d = D.iloc[a:a + 256]; wh = torch.from_numpy(np.stack([d.x2 - d.x1, d.y2 - d.y1], 1).astype(np.float32)).to(dev); E.append(m(N.warp(U[a:a + 256], wh, {**N.CFG}, False, dev)).cpu().numpy())
    np.savez(F, top=top, true=true, E=np.concatenate(E), has=np.array(has), cow=D.cow, y=D.y, fold=D.fold, names=np.array(names))


def probe(E, cow, reps=60, seed=0):
    """Can 'wears sensors' be read off a cow the probe has never met? 0.5 is chance."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    Z = PCA(64, whiten=True, random_state=0).fit_transform(E); t = np.isin(cow, TAGGED); A = []
    for a in TAGGED:
        for b in range(11, 17):
            te = np.isin(cow, [a, b]); A.append(roc_auc_score(t[te], LogisticRegression(C=.1, max_iter=400, class_weight="balanced").fit(Z[~te], t[~te]).decision_function(Z[te])))
    rng = np.random.default_rng(seed); null = []      # the same probe with six arbitrary cows called "bare"
    for _ in range(reps):
        bare = rng.choice(np.arange(1, 17), 6, replace=False); q = ~np.isin(cow, bare); a, b = rng.choice(np.setdiff1d(np.arange(1, 17), bare)), rng.choice(bare); te = np.isin(cow, [a, b])
        null.append(roc_auc_score(q[te], LogisticRegression(C=.1, max_iter=400, class_weight="balanced").fit(Z[~te], q[~te]).decision_function(Z[te])))
    return float(np.mean(A)), float(np.std(A)), float(np.mean(null)), float(np.std(null))


def analyse():
    z = np.load(F, allow_pickle=True); cow, y, fold = z["cow"], z["y"], z["fold"]; ok = z["top"] == cow[:, None]; tagd = np.isin(cow, TAGGED); acc = lambda m, k: float(np.mean([ok[m & (cow == c), k].mean() for c in np.unique(cow[m])])); names = list(z["names"]); up = y != 7
    P = ok[:, len(names):]; worst = z["true"][:, len(names):].argmin(1); W = P[np.arange(len(P)), worst]; base = ok[:, 0]; by = lambda v, m: float(np.mean([v[m & (cow == c)].mean() for c in np.unique(cow[m])]))
    a, s, n0, ns = probe(z["E"].astype(np.float32), cow); every = np.ones(len(cow), bool); conf = z["top"][:, 0]; wrong = ~base; same = np.isin(conf, TAGGED) == tagd
    exp = np.where(tagd, 9 / 15, 5 / 15)
    out = dict(n=int(len(cow)), note="validation segments, human boxes, each cow weighted equally; diagnostic only",
               natural_control=dict(sensor_cows=acc(tagd, 0), bare_cows=acc(~tagd, 0), sensor_cows_not_lying=acc(tagd & up, 0), bare_cows_not_lying=acc(~tagd & up, 0), per_cow={int(c): float(base[cow == c].mean()) for c in np.unique(cow)}),
               confusions=dict(wrong=int(wrong.sum()), within_same_group=float(same[wrong].mean()), expected_if_hardware_is_irrelevant=float(exp[wrong].mean())),
               visibility_probe=dict(auc_unseen_cows=a, sd_over_pairs=s, auc_when_groups_are_arbitrary=n0, sd_arbitrary=ns),
               cue_removal={n: acc(every, k) for k, n in enumerate(names)}, crops_with_ear_tag_pixels=float(z["has"].mean()), cue_removal_on_crops_with_tag_pixels={n: by(ok[:, k], z["has"]) for k, n in enumerate(names[:2])},
               local_occlusion=dict(patch="1/16 of the cow's box", average_place=by(P.mean(1), every), most_damaging_place=by(W, every), of_correct_cows_still_correct_at_worst=float(W[base].mean())))
    (REPORTS / "shortcut_test.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items()}, indent=1)); return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "vision": vision()
    elif len(sys.argv) > 1: analyse()
    else:
        for s in ("vision", "analyse"): subprocess.run([sys.executable, "-m", "cowcam.shortcuts", s], cwd=ROOT, check=True)
