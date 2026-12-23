"""v2 behaviour-over-time model, second opinion: a small causal recurrent network on exactly the features the trees use.

Trees judge each decision time from hand-made summaries of the past; this network keeps its own memory of each cow. Their errors differ, so
their average is better than either. CPU only. PyTorch process; never import LightGBM here.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CFG = dict(hidden=96, drop=0.4, window=64, batch=48, epochs=30, lr=2e-3, wd=0.05, power=0.3, smooth=0.05)


class Memory(nn.Module):
    def __init__(self, d, hidden=96, drop=.4):
        super().__init__(); self.i = nn.Linear(2 * d, hidden); self.g = nn.GRU(hidden, hidden, batch_first=True); self.o = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Dropout(drop), nn.Linear(2 * hidden, 7)); self.d = nn.Dropout(drop)

    def forward(self, x): z = F.gelu(self.i(self.d(x))); return self.o(torch.cat([self.g(self.d(z))[0], z], -1))


def scale(X): return np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6


def prepare(X, mu, sd):
    """Standard units, clipped; a missing value becomes zero with a flag beside it."""
    Z = np.clip((X - mu) / sd, -5, 5); m = ~np.isfinite(Z); return np.concatenate([np.where(m, 0, Z), m], 1).astype(np.float32)


def strips(k):
    """Row numbers of each cow's unbroken run through a segment, in time order. Memory never crosses a break."""
    k = k[["t", "cow", "seg", "chunk"]].reset_index(drop=True); k["r"] = np.arange(len(k)); return [g.r.to_numpy() for _, g in k.sort_values("t").groupby(["chunk", "seg", "cow"])]


def fit_one(Z, y, use, Q, seed=0, cfg=None):
    """Random windows from the training strips; rows not in `use` are context without a lesson."""
    c = {**CFG, **(cfg or {})}; torch.manual_seed(seed); r = np.random.default_rng(seed); L = c["window"]; n = np.bincount(y[use], minlength=8).astype(float); w = np.zeros(8, np.float32); w[1:] = np.maximum(n[1:], 1) ** -c["power"]; w /= w[y[use]].mean(); net = Memory(Z.shape[1] // 2, c["hidden"], c["drop"]); opt = torch.optim.AdamW(net.parameters(), c["lr"], weight_decay=c["wd"]); size = np.array([len(q) for q in Q]); steps = int(c["epochs"] * (size.sum() // (L * c["batch"]) + 1)); sch = torch.optim.lr_scheduler.OneCycleLR(opt, c["lr"], total_steps=steps, pct_start=.1)
    Zt, yt, wt = torch.from_numpy(Z), torch.from_numpy((np.maximum(y, 1) - 1).astype(np.int64)), torch.from_numpy(w[y] * use); net.train()
    def window(q):
        if len(q) < L: return np.r_[np.repeat(q[:1], L - len(q)), q]
        a = r.integers(0, len(q) - L + 1); return q[a:a + L]
    for _ in range(steps):
        B = np.stack([window(Q[j]) for j in r.choice(len(Q), c["batch"], p=size / size.sum())]); o = net(Zt[B]); l = (F.cross_entropy(o.reshape(-1, 7), yt[B].reshape(-1), reduction="none", label_smoothing=c["smooth"]) * wt[B].reshape(-1)).sum() / wt[B].sum().clamp(min=1); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
    return net.eval()


@torch.inference_mode()
def read(net, Z, Q):
    P = np.zeros((len(Z), 7), np.float32)
    for q in Q: P[q] = net(torch.from_numpy(Z[q])[None])[0].softmax(-1).numpy()
    return P


def fit(D, folder, seeds=(0, 1, 2), half=2, threads=4, log=print):
    """D: a fold's table (k, X, y, u). Keeps the averaged networks, the scaling and the out-of-fold answers on the training rows."""
    torch.set_num_threads(threads); k, X, y, u = D["k"], D["X"], D["y"], D["u"]; mu, sd = scale(X[u]); Z = prepare(X, mu, sd); Q = strips(k); ch = k.chunk.to_numpy(); oof = np.zeros((len(y), 7))
    for g in np.unique(ch): a, b = [q for q in Q if ch[q[0]] != g], [q for q in Q if ch[q[0]] == g]; oof[ch == g] = np.mean([read(fit_one(Z, y, u & (ch != g), a, s), Z, b)[ch == g] for s in seeds[:half]], 0); log(f"  held out segment {g}", flush=True)
    torch.save(dict(mu=torch.from_numpy(mu), sd=torch.from_numpy(sd), oof=torch.from_numpy(oof[u]), cfg=CFG, nets=[fit_one(Z, y, u, Q, s).state_dict() for s in seeds]), folder)


def proba(f, k, X):
    """Average of the saved networks on new rows, each cow's strip read from its start to now and never beyond."""
    m = torch.load(f, map_location="cpu", weights_only=True); Z = prepare(X, m["mu"].numpy(), m["sd"].numpy()); Q = strips(k); P = []
    for sd in m["nets"]: n = Memory(Z.shape[1] // 2, m["cfg"]["hidden"], m["cfg"]["drop"]); n.load_state_dict(sd); P.append(read(n.eval(), Z, Q))
    return np.mean(P, 0)
