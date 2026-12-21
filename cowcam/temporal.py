"""Causal per-cow features and the behaviour decision, including clearly flagged inference for unseen cows."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .associate import iou

BEH = ["walk", "stand", "fup", "fdn", "lick", "drink", "lie"]


def tensorise(det, B, asg, times, seg, WH):
    """Aligned [T,16] arrays from the assignment table."""
    T = len(times); ti = {t: i for i, t in enumerate(times)}; f = lambda *s: np.full((T, 16, *s), np.nan)
    A = dict(post=f(), margin=f(), link=f(), near=f(), conf=f(), box=f(4), beh=f(7), crowd=f(), det=np.full((T, 16), -1))
    i, c = asg.t.map(ti).to_numpy(), asg.cow.to_numpy() - 1; d = asg.det.to_numpy()
    b = det[["x1", "y1", "x2", "y2"]].to_numpy(float); k = det.conf.to_numpy()
    for n in ("post", "margin", "link", "near"): A[n][i, c] = asg[n]
    A["conf"][i, c] = k[d]; A["box"][i, c] = b[d]; A["beh"][i, c] = np.exp(B[d]); A["det"][i, c] = d
    A["times"], A["seg"], A["WH"] = np.asarray(times), np.asarray(seg), WH
    by = det.groupby("t").indices; A["all"] = [b[by[t][k[by[t]] > .25]] if t in by else np.zeros((0, 4)) for t in times]
    P = np.exp(B); A["herd"] = np.stack([P[by[t][k[by[t]] > .25]].mean(0) if t in by and (k[by[t]] > .25).any() else np.full(7, np.nan) for t in times])
    return A


def features(A, lags=4, max_gap=60):
    """Every value at row t uses frames <= t inside the same segment only."""
    T = len(A["times"]); W, H = A["WH"]; vis = ~np.isnan(A["post"]); cols, F = [], []
    def add(n, v): cols.append(n); F.append(np.asarray(v, np.float32))
    b = A["box"]; cx, by = (b[..., 0] + b[..., 2]) / 2 / W, b[..., 3] / H; w, h = (b[..., 2] - b[..., 0]) / W, (b[..., 3] - b[..., 1]) / H
    cur = dict(cx=cx, by=by, w=w, h=h, asp=np.log(w / h)); add("vis", vis)
    for n in ("post", "margin", "link", "near", "conf"): add(n, A[n])
    for n, v in cur.items(): add(n, v)
    for k, n in enumerate(BEH): add("p_" + n, A["beh"][..., k]); add("herd_" + n, np.repeat(A["herd"][:, k:k + 1], 16, 1))
    nn = np.full((T, 16), np.nan)
    for t in range(T):
        o = A["all"][t]; v = vis[t]
        if len(o) > 1 and v.any():
            c = (b[t, v, :2] + b[t, v, 2:]) / 2; oc = (o[:, :2] + o[:, 2:]) / 2; d = np.linalg.norm(c[:, None] - oc[None], axis=2); d[d < 1] = np.inf
            nn[t, v] = d.min(1) / np.sqrt((b[t, v, 2] - b[t, v, 0]) * (b[t, v, 3] - b[t, v, 1]))
    add("nn_dist", nn)
    # causal state sweep
    z = lambda *s: np.full((T, 16, *s), np.nan); last_box, last_p, age, nobs = z(4), z(7), z(), np.zeros((T, 16)); prev_box, prev_age = z(4), z()
    e5, e9, m9, since, occ, vfrac = z(7), z(7), z(), z(), z(), z(); start = np.zeros(T); nv = np.zeros(T)
    S = None
    for t in range(T):
        tt = A["times"][t]
        if t == 0 or A["seg"][t] != A["seg"][t - 1] or tt - A["times"][t - 1] > max_gap:
            S = dict(lb=np.full((16, 4), np.nan), lp=np.full((16, 7), np.nan), lt=np.full(16, np.nan), a=np.full((16, 7), np.nan), c=np.full((16, 7), np.nan), m=np.zeros(16), n=np.zeros(16), run=np.zeros(16), vf=np.zeros(16)); t0 = tt
        start[t] = tt - t0; v = vis[t]; nv[t] = v.sum()
        prev_box[t], prev_age[t] = S["lb"], tt - S["lt"]                     # last observation strictly before now
        d = np.hypot((b[t, :, 0] + b[t, :, 2] - S["lb"][:, 0] - S["lb"][:, 2]) / 2, (b[t, :, 1] + b[t, :, 3] - S["lb"][:, 1] - S["lb"][:, 3]) / 2)
        d = d / np.sqrt((b[t, :, 2] - b[t, :, 0]) * (b[t, :, 3] - b[t, :, 1])); S["m"] = np.where(v & ~np.isnan(d), .8 * S["m"] + .2 * np.minimum(np.nan_to_num(d), 3), S["m"])
        p = A["beh"][t]
        for k, r in (("a", .5), ("c", .9)): S[k] = np.where(v[:, None], np.where(np.isnan(S[k]), p, r * S[k] + (1 - r) * p), S[k])
        S["lb"] = np.where(v[:, None], b[t], S["lb"]); S["lp"] = np.where(v[:, None], p, S["lp"]); S["lt"] = np.where(v, tt, S["lt"]); S["n"] += v
        S["run"] = np.where(v, 0, S["run"] + 1); S["vf"] = .9 * S["vf"] + .1 * v
        last_box[t], last_p[t], age[t], nobs[t], e5[t], e9[t], m9[t], vfrac[t] = S["lb"], S["lp"], tt - S["lt"], S["n"], S["a"], S["c"], S["m"], S["vf"]
        o = A["all"][t]; has = ~np.isnan(S["lb"][:, 0])
        if len(o) and has.any():
            M = iou(S["lb"][has], o); u = np.zeros(16)
            srt = np.sort(M, 1); u[has] = np.where(v[has], srt[:, -2] if M.shape[1] > 1 else 0, srt[:, -1]); occ[t] = u
    step = np.hypot((b[..., 0] + b[..., 2] - prev_box[..., 0] - prev_box[..., 2]) / 2, (b[..., 1] + b[..., 3] - prev_box[..., 1] - prev_box[..., 3]) / 2) / np.sqrt((b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]))
    add("step", step); add("dx", ((b[..., 0] + b[..., 2]) - (prev_box[..., 0] + prev_box[..., 2])) / 2 / W); add("dy", (b[..., 3] - prev_box[..., 3]) / H)
    add("dh", (b[..., 3] - b[..., 1]) / (prev_box[..., 3] - prev_box[..., 1])); add("dw", (b[..., 2] - b[..., 0]) / (prev_box[..., 2] - prev_box[..., 0]))
    add("prev_age", np.minimum(prev_age, 1e4)); add("age", np.minimum(age, 1e4)); add("motion_ema", m9); add("occ", occ); add("vfrac", vfrac)
    add("nobs", np.minimum(nobs, 200)); add("since_start", np.minimum(np.repeat(start[:, None], 16, 1), 3600)); add("n_visible", np.repeat(nv[:, None], 16, 1))
    for n, k in (("l_cx", 0), ("l_by", 3), ("l_w", 2)):
        add(n, {0: (last_box[..., 0] + last_box[..., 2]) / 2 / W, 3: last_box[..., 3] / H, 2: (last_box[..., 2] - last_box[..., 0]) / W}[k])
    for k, n in enumerate(BEH): add("l_" + n, last_p[..., k]); add("e5_" + n, e5[..., k]); add("e9_" + n, e9[..., k])
    ok = np.arange(T)
    for L in range(1, lags + 1):
        src = ok - L; good = (src >= 0) & (A["seg"][np.maximum(src, 0)] == A["seg"]) & (A["times"] - A["times"][np.maximum(src, 0)] <= L * 15 + max_gap); src = np.maximum(src, 0)
        g = lambda v: np.where(good[:, None], v[src], np.nan)
        add(f"vis_{L}", g(vis.astype(float))); add(f"step_{L}", g(step))
        for k, n in enumerate(BEH): add(f"p_{n}_{L}", g(A["beh"][..., k]))
    X = np.stack(F, -1).reshape(T * 16, -1)
    key = pd.DataFrame(dict(t=np.repeat(A["times"], 16), cow=np.tile(np.arange(1, 17), T), seg=np.repeat(A["seg"], 16), visible=vis.ravel(),
                            age=np.where(np.isnan(age), np.repeat(start[:, None], 16, 1), age).ravel(), never=np.isnan(age).ravel(),
                            post=A["post"].ravel(), det=A["det"].ravel()))
    return key, X, cols
