"""One backbone, two heads: enrolled identity (appearance only) and behaviour (appearance + box geometry)."""
from __future__ import annotations
import json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from .common import device as pick_device
from .crops import WIN, SIDE, stream

CFG = dict(backbone="convnext_tiny.in12k_ft_in1k", res=224, epochs=8, per_epoch=16000, batch=64, lr=1.5e-4, wd=0.05,
           ctx=1.2, jit=0.10, dim=(0.0, 0.7), dim_eval=0.35, smooth=0.05, seed=0, pretrained=True)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def geometry(df, W, H):
    b = df[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    return np.stack([(b[:, 0] + b[:, 2]) / 2 / W, b[:, 3] / H, w / W * 5, h / H * 5, np.log(w / h)], 1).astype(np.float32)


class CowNet(nn.Module):
    def __init__(self, backbone, pretrained=True):
        super().__init__()
        import timm
        self.b = timm.create_model(backbone, pretrained=pretrained, num_classes=0, drop_path_rate=0.1)
        d = self.b.num_features
        self.id_emb = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 256)); self.id_out = nn.Linear(256, 16)
        self.geo = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.beh = nn.Sequential(nn.Dropout(0.2), nn.Linear(d + 64, 256), nn.GELU(), nn.Linear(256, 7))

    def forward(self, x, g):
        f = self.b(x); e = self.id_emb(f)
        return self.id_out(F.gelu(e)), self.beh(torch.cat([f, self.geo(g)], 1)), e


def warp(u8, wh, cfg, train, dev):
    """GPU crop: jittered window, pixels outside the target box dimmed so the network knows which cow is meant."""
    x = torch.from_numpy(u8).to(dev).permute(0, 3, 1, 2).float() / 255
    n = len(x); s = torch.full((n,), cfg["ctx"] / WIN, device=dev); tx = torch.zeros(n, device=dev); ty = torch.zeros(n, device=dev)
    j = cfg["jit"]
    if train:
        s = s * (1 + (torch.rand(n, device=dev) * 2 - 1) * j); tx = (torch.rand(n, device=dev) * 2 - 1) * j; ty = (torch.rand(n, device=dev) * 2 - 1) * j
    a = torch.linspace(-1, 1, cfg["res"], device=dev)
    gx = a[None, None, :] * s[:, None, None] + tx[:, None, None]; gy = a[None, :, None] * s[:, None, None] + ty[:, None, None]
    gx, gy = gx.expand(n, cfg["res"], cfg["res"]), gy.expand(n, cfg["res"], cfg["res"])
    x = F.grid_sample(x, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="zeros", align_corners=False)
    m = wh.max(1).values; hw = (wh[:, 0] / m / WIN)[:, None, None]; hh = (wh[:, 1] / m / WIN)[:, None, None]
    inside = ((gx.abs() <= hw * 1.04) & (gy.abs() <= hh * 1.04)).float()[:, None]
    lo, hi = cfg["dim"]; k = (lo + (hi - lo) * torch.rand(n, 1, 1, 1, device=dev)) if train else cfg["dim_eval"]
    x = x * (inside + (1 - inside) * k)
    if train:
        c = 1 + (torch.rand(n, 1, 1, 1, device=dev) - .5) * .6; b = 1 + (torch.rand(n, 1, 1, 1, device=dev) - .5) * .6
        t = 1 + (torch.rand(n, 3, 1, 1, device=dev) - .5) * .12
        mu = x.mean((1, 2, 3), keepdim=True); x = ((x - mu) * c + mu) * b * t
        if torch.rand(()) < .5:      # random erasing, one rectangle per image
            ex, ey = torch.rand(2, n, 1, 1, device=dev) * 1.6 - .8; r = .1 + .25 * torch.rand(n, 1, 1, device=dev)
            u = a[None, None, :]; v = a[None, :, None]
            x = x * (1 - ((u - ex).abs() < r).float() * ((v - ey).abs() < r).float())[:, None]
        x = x.clamp(0, 1)
    M = torch.tensor(MEAN, device=dev)[None, :, None, None]; S = torch.tensor(STD, device=dev)[None, :, None, None]
    return (x - M) / S


def weights_for(df):
    """Half-power class balancing on behaviour, light balancing on identity."""
    y, c = df.y.to_numpy(), df.cow.to_numpy()
    fy = np.bincount(y, minlength=8)[y]; fc = np.bincount(c, minlength=17)[c]
    return (fy ** -0.6) * (fc ** -0.3)


def train(df, crops, out, WH, cfg=None, device=None, log=print):
    """df: rows of the crop store this model is entitled to (columns y, cow, box, row)."""
    cfg = {**CFG, **(cfg or {})}; f = out / "model.pt"; device = device or pick_device()
    if f.exists():
        return f
    out.mkdir(parents=True, exist_ok=True); torch.manual_seed(cfg["seed"]); rng = np.random.default_rng(cfg["seed"])
    df = df[df.y > 0].reset_index(drop=True); X = np.load(crops, mmap_mode="r"); g = geometry(df, *WH)
    wh = np.stack([df.x2 - df.x1, df.y2 - df.y1], 1).astype(np.float32); p = weights_for(df); p = p / p.sum()
    net = CowNet(cfg["backbone"], cfg["pretrained"]).to(device).to(memory_format=torch.channels_last)
    bb, hd = list(net.b.parameters()), [q for n, q in net.named_parameters() if not n.startswith("b.")]
    opt = torch.optim.AdamW([dict(params=bb, lr=cfg["lr"]), dict(params=hd, lr=cfg["lr"] * 6)], weight_decay=cfg["wd"])
    steps = cfg["epochs"] * cfg["per_epoch"] // cfg["batch"]
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 150) * (0.5 * (1 + np.cos(np.pi * i / steps)) * .98 + .02))
    from concurrent.futures import ThreadPoolExecutor
    order = [rng.choice(len(df), cfg["batch"], p=p, replace=False) for _ in range(steps)]; rows = df.row.to_numpy()

    def load(ix):
        ix = np.sort(ix); return ix, X[rows[ix]]
    ex = ThreadPoolExecutor(6); q = [ex.submit(load, order[i]) for i in range(min(24, steps))]; t0 = time.time(); run = None
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.train()
    for i in range(steps):
        ix, u = q.pop(0).result()
        if i + 24 < steps: q.append(ex.submit(load, order[i + 24]))
        x = warp(u, torch.from_numpy(wh[ix]).to(device), cfg, True, device).to(memory_format=torch.channels_last)
        gg = torch.from_numpy(g[ix]).to(device); gg = gg + torch.randn_like(gg) * .01
        yi = torch.from_numpy(df.cow.to_numpy()[ix] - 1).to(device); yb = torch.from_numpy(df.y.to_numpy()[ix] - 1).to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "mps"):
            a, b, _ = net(x, gg)
        loss = F.cross_entropy(a.float(), yi, label_smoothing=cfg["smooth"]) + F.cross_entropy(b.float(), yb, label_smoothing=cfg["smooth"])
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sch.step()
        if i % 4 == 0:
            d = min(.99, (1 + i) / (10 + i))
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    ema[k].lerp_(v, 1 - d) if v.dtype.is_floating_point else ema[k].copy_(v)
        if i % 200 == 0:
            l = float(loss.detach()); run = l if run is None else .7 * run + .3 * l
            log(f"  step {i}/{steps} loss {run:.3f} {cfg['batch']*(i+1)/(time.time()-t0):.0f} img/s", flush=True)
            if not np.isfinite(l): raise FloatingPointError("loss diverged")
    ex.shutdown()
    torch.save(dict(sd={k: v.half().cpu() if v.dtype.is_floating_point else v.cpu() for k, v in ema.items()}, cfg=cfg, wh=WH), f)
    (out / "meta.json").write_text(json.dumps(dict(cfg=cfg, n=len(df), seconds=time.time() - t0), indent=1))
    return f


def load(f, device=None):
    device = device or pick_device()
    k = torch.load(f, map_location="cpu", weights_only=True)
    n = CowNet(k["cfg"]["backbone"], pretrained=False); n.load_state_dict({a: b.float() if b.dtype.is_floating_point else b for a, b in k["sd"].items()})
    return n.to(device).eval(), k["cfg"], k["wh"]


@torch.inference_mode()
def _fwd(net, cfg, WH, df, u, device):
    wh = torch.from_numpy(np.stack([df.x2 - df.x1, df.y2 - df.y1], 1).astype(np.float32)).to(device)
    a, b, e = net(warp(u, wh, cfg, False, device), torch.from_numpy(geometry(df, *WH)).to(device))
    return a.log_softmax(1).cpu().numpy(), b.log_softmax(1).cpu().numpy(), e.cpu().numpy().astype(np.float16)


def predict(f, det, frames, device=None, WH=None):
    """Appends log-probabilities (id 16, behaviour 7) and the 256-d identity embedding for each detection."""
    device = device or pick_device(); net, cfg, wh0 = load(f, device); WH = WH or wh0; det = det.reset_index(drop=True); n = len(det)
    I, B, Z = np.zeros((n, 16), np.float32), np.zeros((n, 7), np.float32), np.zeros((n, 256), np.float16)
    for ix, u in stream(det, frames):
        for k in range(0, len(ix), 256):
            j = ix[k:k + 256]; I[j], B[j], Z[j] = _fwd(net, cfg, WH, det.iloc[j], u[k:k + 256], device)
    return I, B, Z
