"""Design comparisons the brief asks for, on training and validation segments only. Run after the verdict; none can change it.

  identity    the trained identity head against a gallery of prototypes per cow, and both together
  features    generic ImageNet features with a light classifier against the fine-tuned network
  time        single frames, a causal transition model, a small causal GRU over 120 s, and the boosted trees that were chosen
  rate        motion history at 1, 0.5 and 0.25 frames per second before each decision

Every setting is fitted on a fold's training segments and scored on its validation segment. No test segment is read here.
"""
from __future__ import annotations
import json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .common import CLASSES, DATA, REPORTS, ROOT, RUNS, folds

D = RUNS / "compare"; OUT = REPORTS / "comparisons.json"; P = "budget1080"; C4 = ["x1", "y1", "x2", "y2"]
PER_COW = 150        # gallery crops per cow and training segment


def _save(key, v):
    d = json.loads(OUT.read_text()) if OUT.exists() else dict(note="validation hours, averaged over five folds; settings fitted on training hours only; run after the verdict and unable to change it"); d[key] = v; OUT.write_text(json.dumps(d, indent=1) + "\n")


def store():
    d = pd.read_parquet(DATA / f"crops/{P}.parquet"); d["row"] = np.arange(len(d)); return d[d.y > 0].reset_index(drop=True)


def nets():
    """{network: training segments}; the fold networks (three segments) and their cross-fitting pairs."""
    from .stages import plan, tag
    R = {}
    for f in folds(): cross, tr, _, _ = plan(f); R[tag(tr)] = sorted(tr); R.update({tag(w): sorted(w) for w in cross.values()})
    return R


def vision():
    """GPU stage: generic features for every human-boxed crop, gallery embeddings per network, fold networks on validation crops."""
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/hf")); os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import timm, torch
    from concurrent.futures import ThreadPoolExecutor
    from . import cropnet as N
    from .jobs import gpu
    from .stages import plan, tag
    D.mkdir(exist_ok=True); S = store(); X = np.load(DATA / f"crops/{P}.npy", mmap_mode="r"); dev = N.pick_device(); rows = S.row.to_numpy()
    def batches(ix, n=256):
        with ThreadPoolExecutor(4) as ex:
            cut = [ix[a:a + n] for a in range(0, len(ix), n)]; q = []
            for k, j in enumerate(cut):
                q.append((j, ex.submit(lambda j: X[rows[j]], j)))
                if len(q) > 6: a, b = q.pop(0); yield a, b.result()
            for a, b in q: yield a, b.result()
    val = {tag(plan(f)[1]): plan(f)[2] for f in folds()}
    with gpu("compare"), torch.inference_mode():
        f = D / "frozen.npy"
        if not f.exists():
            m = timm.create_model(N.CFG["backbone"], pretrained=True, num_classes=0).to(dev).eval(); E = np.zeros((len(S), 768), np.float16)
            for j, u in batches(np.arange(len(S))):
                d = S.iloc[j]; wh = torch.from_numpy(np.stack([d.x2 - d.x1, d.y2 - d.y1], 1).astype(np.float32)).to(dev); E[j] = m(N.warp(u, wh, {**N.CFG}, False, dev)).float().cpu().numpy()
            np.save(f, E); print("generic features", E.shape, flush=True)
        for n, seg in nets().items():
            f = D / f"net_{n}.npz"
            if f.exists(): continue
            g = S[S.chunk.isin(seg)]; pick = np.sort(np.concatenate([h.sample(min(PER_COW, len(h)), random_state=0).index.to_numpy() for _, h in g.groupby(["cow", "chunk"])])); net, cfg, WH = N.load(RUNS / f"net/{n}/model.pt")
            def go(ix):
                I, B, Z = np.zeros((len(ix), 16), np.float32), np.zeros((len(ix), 7), np.float32), np.zeros((len(ix), 256), np.float16); a = 0
                for j, u in batches(ix): I[a:a + len(j)], B[a:a + len(j)], Z[a:a + len(j)] = N._fwd(net, cfg, WH, S.iloc[j], u, dev); a += len(j)
                return I, B, Z
            out = dict(gallery=pick, GZ=go(pick)[2])
            if n in val: v = S.index[S.chunk == val[n]].to_numpy(); I, B, Z = go(v); out.update(val=v, VI=I, VB=B, VZ=Z)
            np.savez(f, **out); print("network", n, len(pick), flush=True)


def _matched(det, V):
    """Detections that sit on a human box (IoU over 0.5): indices into V and into det."""
    from .associate import iou
    at = det.groupby("t").indices; I, J = [], []
    for t, ix in V.groupby("t").indices.items():
        if t in at: M = iou(V[C4].to_numpy()[ix], det[C4].to_numpy()[at[t]]); ok = M.max(1) > .5; I += ix[ok].tolist(); J += at[t][M.argmax(1)[ok]].tolist()
    return np.array(I), np.array(J)


def _unit(Z): Z = Z.astype(np.float32); return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)


def _gallery(net, cow_of, k):
    """k prototypes per cow, by k-means on unit embeddings of that network's own training crops."""
    from sklearn.cluster import KMeans
    z = np.load(D / f"net_{net}.npz"); G, c = _unit(z["GZ"]), cow_of[z["gallery"]]
    return [_unit(KMeans(k, n_init=2, random_state=0).fit(G[c == i]).cluster_centers_) for i in range(1, 17)]


def _logp(Z, Q, tau):
    s = np.stack([(Z @ q.T).max(1) for q in Q], 1) / tau; s -= s.max(1, keepdims=True); return s - np.log(np.exp(s).sum(1, keepdims=True))


def _norm(L): L = L - L.max(1, keepdims=True); return L - np.log(np.exp(L).sum(1, keepdims=True))


def _identity(f):
    from . import associate, final
    from .crops import label_boxes
    from .stages import WH, detect, infer_net, plan, tag
    from .truth import dev
    cross, tr, val, _ = plan(f); S = store().cow.to_numpy(); Yt, Yv = label_boxes(dev(f, "train").query("y>0"), P), label_boxes(dev(f, "val").query("y>0"), P); T = []
    for c, w in cross.items():      # out-of-sample training queries: the pair network has never seen segment c
        d = detect(P, w, c); I, _, Z = infer_net(P, w, w, c); V = Yt[Yt.chunk == c].reset_index(drop=True); i, j = _matched(d, V); T.append((tag(w), I[j], _unit(Z[j]), V.cow.to_numpy()[i] - 1))
    hit = lambda L, y: float((L.argmax(1) == y).mean()); nll = lambda L, y: float(-L[np.arange(len(y)), y].mean()); best = None
    for k in (1, 4, 8, 16, 32):
        G = {n: _gallery(n, S, k) for n, *_ in T}; a = np.mean([hit(_logp(Z, G[n], .1), y) for n, _, Z, y in T])
        if best is None or a > best[0] + 1e-4: best = (a, k, G)
    _, k, G = best; tau = min((.02, .03, .05, .08, .12, .2), key=lambda q: np.mean([nll(_logp(Z, G[n], q), y) for n, _, Z, y in T]))
    mix = max((.25, .5, .75), key=lambda q: np.mean([hit((1 - q) * I + q * _logp(Z, G[n], tau), y) for n, I, Z, y in T]))
    d = detect(P, tr, val); I, _, Z = infer_net(P, tr, tr, val); i, j = _matched(d, Yv); y = Yv.cow.to_numpy()[i] - 1; L = _logp(_unit(Z), _gallery(tag(tr), S, k), tau); A = dict(head=I, gallery=L, both=_norm((1 - mix) * I + mix * L))
    s = json.loads((RUNS / f"final/fold_{f}/selection.json").read_text()); ts, seg = final.clock(P, val); B = Yv[["t", "cow", *C4]]; r = {}
    for n, X in A.items(): q, p = final.match(associate.run(d, X, ts, seg, WH=WH[P], **s["assoc"]), d, B); r[n] = dict(single_picture=hit(X[j], y), after_tracking=2 * q * p / (q + p))
    return dict(prototypes_per_cow=k, temperature=tau, gallery_weight=mix, **r)


def identity():
    with ProcessPoolExecutor(3) as ex: R = list(ex.map(_identity, range(1, 6)))
    m = lambda n, k: float(np.mean([r[n][k] for r in R])); out = {n: dict(single_picture=m(n, "single_picture"), after_tracking=m(n, "after_tracking")) for n in ("head", "gallery", "both")}
    _save("identity", dict(**out, per_fold=R)); print(json.dumps(out, indent=1)); print([(r["prototypes_per_cow"], r["temperature"], r["gallery_weight"]) for r in R])


def _features(f):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from .score import confusion, f1_from_confusion
    from .stages import WH, plan, tag
    _, tr, val, _ = plan(f); S = store(); E = np.load(D / "frozen.npy", mmap_mode="r"); W, H = WH[P]; w, h = S.x2 - S.x1, S.y2 - S.y1; geo = np.stack([(S.x1 + S.x2) / 2 / W, S.y2 / H, w / W * 5, h / H * 5, np.log(w / h)], 1); ch, cow, y = S.chunk.to_numpy(), S.cow.to_numpy(), S.y.to_numpy(); a, v = np.flatnonzero(np.isin(ch, tr)), np.flatnonzero(ch == val)
    pc = PCA(256, whiten=True, random_state=0).fit(E[a[::3]].astype(np.float32)); Z = {q: pc.transform(E[i].astype(np.float32)) for q, i in (("a", a), ("v", v))}; g0, g1 = geo[a].mean(0), geo[a].std(0); G = {q: np.hstack([Z[q], (geo[i] - g0) / g1 * 2]) for q, i in (("a", a), ("v", v))}
    f1 = lambda t, p: float(f1_from_confusion(confusion(t, p)).mean()); acc = lambda t, p: float((t == p).mean()); wt = np.bincount(y[a], minlength=8)[y[a]] ** -.6 * np.bincount(cow[a])[cow[a]] ** -.3; wt /= wt.mean(); r = {}
    for n, X, t, sc in (("identity", Z, cow, acc), ("behaviour_f1", G, y, f1)):
        h_ = ch[a] == tr[-1]; fit = lambda m, C: LogisticRegression(alpha=1 / C, max_iter=300).fit(X["a"][m], t[a][m], sample_weight=wt[m]); C = max((.0001, .0003, .001, .003, .03, .3, 3.), key=lambda C: sc(t[a][h_], fit(~h_, C).predict(X["a"][h_]))); r[n] = sc(t[v], fit(np.ones(len(a), bool), C).predict(X["v"])); r[n + "_strength"] = C
    z = np.load(D / f"net_{tag(tr)}.npz"); assert (z["val"] == v).all(); return dict(generic=r, fine_tuned=dict(identity=acc(cow[v], z["VI"].argmax(1) + 1), behaviour_f1=f1(y[v], z["VB"].argmax(1) + 1)))


def features():
    with ProcessPoolExecutor(3) as ex: R = list(ex.map(_features, range(1, 6)))
    out = {n: {k: float(np.mean([r[n][k] for r in R])) for k in ("identity", "behaviour_f1")} for n in ("generic", "fine_tuned")}; _save("features", dict(**out, per_fold=R)); print(json.dumps(out, indent=1))


KEY = ["t", "cow", "seg", "visible", "age", "never", "post", "det", "chunk"]


def _table(f):
    """The official causal features for one fold, with the chosen trees' out-of-fold and validation probabilities (LightGBM process)."""
    out = D / f"table_{f}.npz"
    if out.exists(): return
    from . import behave, final
    from .stages import plan
    from .truth import dev
    behave.LGB["num_threads"] = 4; s = json.loads((RUNS / f"final/fold_{f}/selection.json").read_text()); c = s["chosen"]; cross, tr, val, _ = plan(f); Y = pd.concat([dev(f, "train"), dev(f, "val")])
    kt, Xt, cols = final.build(final.outputs(f), P, tr, s["assoc"], {q: None for q in tr}); kv, Xv, _ = final.build(final.outputs(f, ensemble=c["ensemble"]), P, [val], s["assoc"], {val: None}); yt, u = final.rows_for_training(kt, Y); yv, _ = final.rows_for_training(kv, Y)
    m = behave.Booster(**final.MODELS[c["model"]]).fit(Xt[u], yt[u], kt.chunk.to_numpy()[u], cols); oof = np.full((len(yt), 7), np.nan); oof[u] = m.oof
    kt[KEY].to_parquet(D / f"key_train_{f}.parquet"); kv[KEY].to_parquet(D / f"key_val_{f}.parquet")
    np.savez(out, Xt=Xt, Xv=Xv, yt=yt, yv=yv, use=u, cols=np.array(cols), oof=oof, pv=np.mean([b.predict(Xv[:, m.keep]) for b in m.models], 0), power=m.power, timeout=c["timeout"], drop=np.array(m.drop, dtype=str))


def tables():
    D.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as ex: list(ex.map(_table, range(1, 6)))


def _load(f):
    z = np.load(D / f"table_{f}.npz"); return {k: z[k] for k in z.files}, pd.read_parquet(D / f"key_train_{f}.parquet"), pd.read_parquet(D / f"key_val_{f}.parquet")


STEPS = 9            # the current frame and the eight before it: 120 s


def _windows(k):
    """Row numbers of the last STEPS frames of the same cow, oldest first; -1 before a segment starts or across a gap over 60 s."""
    n = len(k) // 16; t = k.t.to_numpy().reshape(n, 16)[:, 0]; seg = k.seg.to_numpy().reshape(n, 16)[:, 0]; row = np.arange(n * 16).reshape(n, 16); W = np.full((n, 16, STEPS), -1); W[:, :, -1] = row; ok = np.ones(n, bool)
    for L in range(1, STEPS):
        ok = ok & (np.arange(n) >= L); a = np.maximum(np.arange(n) - L, 0); b = np.maximum(np.arange(n) - L + 1, 0); ok = ok & (seg[a] == seg) & (t[b] - t[a] <= 60); W[ok, :, STEPS - 1 - L] = row[a[ok]]
    return W.reshape(-1, STEPS)


def _inputs(z):
    """Per-frame inputs: everything the trees get at one instant (their explicit lag columns are what the recurrence replaces)."""
    import re
    c = [str(x) for x in z["cols"]]; keep = [i for i, n in enumerate(c) if not re.search(r"_[1-4]$", n)]; logs = [j for j, i in enumerate(keep) if c[i] in ("age", "prev_age", "nobs", "since_start")]
    def go(X, mu=None, sd=None):
        X = X[:, keep].astype(np.float64); X[:, logs] = np.log1p(X[:, logs])
        if mu is None: mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
        gone = np.isnan(X[:, [j for j, i in enumerate(keep) if c[i] in ("post", "step", "l_cx", "nn_dist")]]); return np.hstack([np.nan_to_num(np.clip((X - mu) / sd, -5, 5)), gone]).astype(np.float32), mu, sd
    A, mu, sd = go(z["Xt"]); return A, go(z["Xv"], mu, sd)[0]


def _gru(a):
    """One small causal GRU. `held` is the training segment left out for an out-of-fold score; None fits on all three."""
    import torch, torch.nn as nn, torch.nn.functional as F
    f, held, seed = a; torch.set_num_threads(3); torch.manual_seed(seed); rng = np.random.default_rng(seed); z, kt, kv = _load(f); A, V = _inputs(z); Wt, Wv = _windows(kt), _windows(kv); ch = kt.chunk.to_numpy(); y = z["yt"]; tr = np.flatnonzero(z["use"] & (ch != held if held else True))
    pad = lambda X: torch.from_numpy(np.vstack([X, np.zeros((1, X.shape[1]), np.float32)])); A, V = pad(A), pad(V); n = np.bincount(y[tr], minlength=8).astype(float); w = torch.tensor(np.where(n[1:] > 0, np.maximum(n[1:], 1) ** -float(z["power"]), 0), dtype=torch.float32); w = w / (w * torch.tensor(n[1:] / n.sum(), dtype=torch.float32)).sum()
    class Net(nn.Module):
        def __init__(s, d, h=96):
            super().__init__(); s.i = nn.Sequential(nn.Linear(d + 1, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(.2)); s.g = nn.GRU(64, h, batch_first=True); s.o = nn.Sequential(nn.Dropout(.3), nn.Linear(h + 64, 64), nn.GELU(), nn.Dropout(.2), nn.Linear(64, 7))
        def forward(s, x, there): e = s.i(torch.cat([x, there[..., None]], -1)); r, _ = s.g(e); return s.o(torch.cat([r[:, -1], e[:, -1]], 1))
    net = Net(A.shape[1]); ep, bs = 10, 1024; steps = ep * (len(tr) // bs); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps + 1, pct_start=.15); Y = torch.from_numpy(y.astype(np.int64)) - 1
    see = lambda X, W, i: net(X[torch.from_numpy(W[i])], torch.from_numpy((W[i] >= 0).astype(np.float32)))
    for _ in range(ep):
        o = rng.permutation(tr)
        for b in range(len(tr) // bs): i = o[b * bs:(b + 1) * bs]; l = F.cross_entropy(see(A, Wt, i), Y[i], weight=w, label_smoothing=.02); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
    net.eval()
    with torch.inference_mode():
        i = np.flatnonzero(z["use"] & (ch == held)) if held else np.arange(len(kv)); X, W = (A, Wt) if held else (V, Wv); return i, np.concatenate([see(X, W, i[b:b + 8192]).softmax(1).numpy() for b in range(0, len(i), 8192)])


def gru(seeds=(0, 1, 2)):
    from .stages import plan
    J = [(f, h, s) for f in range(1, 6) for h, S in [*((c, seeds[:1]) for c in plan(f)[1]), (None, seeds)] for s in S]
    with ProcessPoolExecutor(4) as ex: R = dict(zip(J, ex.map(_gru, J)))
    for f in range(1, 6):
        z = np.load(D / f"table_{f}.npz"); o = np.full(z["oof"].shape, np.nan)
        for h in plan(f)[1]: i, q = R[f, h, seeds[0]]; o[i] = q
        np.savez(D / f"gru_{f}.npz", oof=o, pv=np.mean([R[f, None, s][1] for s in seeds], 0))


def _transition(z, kt, kv):
    """Forward filter over behaviours: transitions and chance of being seen counted on training labels, network output as evidence."""
    from .behave import fit_bias
    c = [str(x) for x in z["cols"]]; pi = [c.index("p_" + n) for n in ("walk", "stand", "fup", "fdn", "lick", "drink", "lie")]; y, u, ch = z["yt"], z["use"], kt.chunk.to_numpy(); n = len(kt) // 16; Y = y.reshape(n, 16); t, seg = kt.t.to_numpy().reshape(n, 16)[:, 0], kt.seg.to_numpy().reshape(n, 16)[:, 0]
    near = (np.diff(t) == 15) & (np.diff(seg) == 0); a, b = Y[:-1][near].ravel(), Y[1:][near].ravel(); m = (a > 0) & (b > 0); A = np.full((7, 7), .2); np.add.at(A, (a[m] - 1, b[m] - 1), 1); A /= A.sum(1, keepdims=True); pr = np.bincount(y[u], minlength=8)[1:] + 1.; pr /= pr.sum(); vis = kt.visible.to_numpy(); s = np.array([(vis[u & (y == k)].sum() + 1) / ((u & (y == k)).sum() + 2) for k in range(1, 8)]); q = np.nanmean(z["Xt"][u][:, pi], 0)
    def run(X, k, kappa):
        n = len(k) // 16; E = X[:, pi].reshape(n, 16, 7); v = k.visible.to_numpy().reshape(n, 16); t, g = k.t.to_numpy().reshape(n, 16)[:, 0], k.seg.to_numpy().reshape(n, 16)[:, 0]; o = np.zeros((n, 16, 7)); al = None
        for i in range(n):
            al = np.tile(pr, (16, 1)) if i == 0 or g[i] != g[i - 1] or t[i] - t[i - 1] > 60 else al @ A; al = al * np.where(v[i][:, None], np.nan_to_num((E[i] + 1e-4) / q, nan=1.) ** kappa * s, 1 - s); al = al / al.sum(1, keepdims=True); o[i] = al
        return o.reshape(-1, 7)
    T = {k: run(z["Xt"], kt, k) for k in (.5, 1., 1.5, 2., 3., 5.)}; k = max(T, key=lambda k: fit_bias(T[k][u], y[u], ch[u])[1]); return T[k], run(z["Xv"], kv, k), k


def _time(f):
    from .behave import decide, fit_bias
    from .score import confusion, f1_from_confusion
    z, kt, kv = _load(f); g = np.load(D / f"gru_{f}.npz"); c = [str(x) for x in z["cols"]]; pi = [c.index("p_" + n) for n in ("walk", "stand", "fup", "fdn", "lick", "drink", "lie")]; u, y, ch, e = z["use"], z["yt"], kt.chunk.to_numpy(), z["yv"] > 0
    one = lambda X: np.where(np.isnan(X[:, pi]), np.eye(7)[6], X[:, pi]); ht, hv, k = _transition(z, kt, kv); M = {"single frames": (one(z["Xt"]), one(z["Xv"])), "transition model": (ht, hv), "GRU": (g["oof"], g["pv"]), "boosted trees (official)": (z["oof"], z["pv"]), "trees and GRU averaged": ((z["oof"] + g["oof"]) / 2, (z["pv"] + g["pv"]) / 2)}; r = {}
    for n, (a, b) in M.items(): bias, _ = fit_bias(a[u], y[u], ch[u]); r[n] = f1_from_confusion(confusion(z["yv"][e], decide(kv, np.exp(np.log(b + 1e-9) + bias), int(z["timeout"])).p.to_numpy()[e])).tolist()
    return r, k


def _fixed():
    """The trees without choosing a setting per fold: one setting for all five, from the saved validation rankings (lowest and highest)."""
    T = {}
    for f in range(1, 6):
        for r in json.loads((RUNS / f"final/fold_{f}/selection.json").read_text())["ranking"]:
            if r["model"] != "frame_only" and 3600 <= r["timeout"] <= 9000: T.setdefault((r["model"], r["ensemble"], r["timeout"]), []).append(r["macro_f1"])
    m = [float(np.mean(v)) for v in T.values() if len(v) == 5]; return dict(settings=len(m), lowest=min(m), median=float(np.median(m)), highest=max(m))


def time():
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(_time, range(1, 6)))
    out = {n: dict(macro_f1=float(np.mean([r[n] for r, _ in R])), per_fold=[float(np.mean(r[n])) for r, _ in R], class_f1=dict(zip(CLASSES, np.mean([r[n] for r, _ in R], 0).tolist()))) for n in R[0][0]}; fx = _fixed(); _save("time", dict(window_seconds=120, evidence_power=[k for _, k in R], models=out, trees_with_one_setting_for_all_folds=fx, note="the official trees had their settings chosen per fold on these same hours, which flatters them here; the single setting is the fair rival")); print("trees, one setting for all folds", fx)
    for n, v in out.items(): print(f"{n:26s} {v['macro_f1']:.4f}", np.round(v["per_fold"], 3), {k[:7]: round(x, 2) for k, x in v["class_f1"].items()})


RATES = {"no history between decisions": (), "1 frame a second": (1, 2, 4), "1 frame every 2 seconds": (2, 4), "1 frame every 4 seconds": (4,)}


def _rate(a):
    from . import behave, final
    from .burst import motion_file
    from .score import confusion, f1_from_confusion
    from .stages import plan, tag
    f, lags, seed = a; behave.LGB["num_threads"] = 3; z, kt, kv = _load(f); cross, tr, val, _ = plan(f); src = {**{q: tag(cross[q]) for q in tr}, val: tag(tr)}; names = []
    def attach(k, X):
        E = []
        for c, g in k.groupby("chunk", sort=False):
            m = np.load(motion_file(src[c], c)); n = [str(x) for x in m["names"]]; keep = [i for i, x in enumerate(n) if x.rsplit("_", 1)[1] in {str(l) for l in lags}]; r = np.stack([m["F"][:, n.index(f"f_rate_{l}")] for l in lags], 1)
            M = np.hstack([m["F"][:, keep], r.min(1, keepdims=True), r.max(1, keepdims=True)]); d = g.det.to_numpy(); e = np.full((len(g), M.shape[1]), np.nan, np.float32); e[d >= 0] = M[d[d >= 0]]; E.append(e); names[:] = [n[i] for i in keep] + ["f_rate_lo", "f_rate_hi"]
        return np.hstack([X, np.concatenate(E)])
    Xt, Xv = (attach(kt, z["Xt"]), attach(kv, z["Xv"])) if lags else (z["Xt"], z["Xv"]); c = json.loads((RUNS / f"final/fold_{f}/selection.json").read_text())["chosen"]; u, e = z["use"], z["yv"] > 0
    m = behave.Booster(**{**final.MODELS[c["model"]], "seeds": (seed,)}).fit(Xt[u], z["yt"][u], kt.chunk.to_numpy()[u], [str(x) for x in z["cols"]] + names)
    return f1_from_confusion(confusion(z["yv"][e], behave.decide(kv, m.proba(Xv), c["timeout"]).p.to_numpy()[e])).tolist()


def rate(seeds=(0, 1)):
    J = [(f, l, s) for f in range(1, 6) for l in RATES.values() for s in seeds]
    with ProcessPoolExecutor(4) as ex: R = dict(zip(J, ex.map(_rate, J)))
    out = {n: np.array([np.mean([R[f, l, s] for s in seeds], 0) for f in range(1, 6)]) for n, l in RATES.items()}; _save("rate", {n: dict(macro_f1=float(v.mean()), per_fold=v.mean(1).tolist(), class_f1=dict(zip(CLASSES, v.mean(0).tolist()))) for n, v in out.items()})
    for n, v in out.items(): print(f"{n:30s} {v.mean():.4f}", np.round(v.mean(1), 3), "walking", round(v[:, 0].mean(), 3), "licking", round(v[:, 4].mean(), 3))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
