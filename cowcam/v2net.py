"""v2 crop network: v1's backbone and heads, plus three input channels showing what moved over the last 1, 2 and 4 seconds.

It learns from every labelled second (cowcam/seconds.py) and, optionally, from other days labelled by a teacher that had the same
training segments. Crops are cut from the budget frames on the fly, so nothing large is stored.
"""
from __future__ import annotations
import json, os, time
from concurrent.futures import ThreadPoolExecutor
from .common import ROOT, device as pick_device
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/hf")); os.environ.setdefault("HF_HUB_OFFLINE", "1")          # pretrained weights stay inside the project
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from .burst import LAGS, OUT as BURST
from .crops import SIDE, WIN, cut
from .cropnet import MEAN, STD, CowNet, geometry

C = ["x1", "y1", "x2", "y2"]; WH = (1920, 1080); MS = 128          # motion crops are half size
HALF = ("mps", "cuda"); LOADERS = int(os.environ.get("COWCAM_LOADERS", 7))          # devices that compute in half precision; threads that cut crops
CFG = dict(backbone="convnext_tiny.in12k_ft_in1k", res=224, samples=80000, batch=64, lr=1.5e-4, wd=0.05, ctx=1.2, jit=0.10, dim=(0.0, 0.7), dim_eval=0.35,
           smooth=0.05, seed=0, motion=True, no_motion=0.3, no_lag=0.15, by=0.6, bc=0.3, pseudo=0.0, layer_decay=1.0)


class Net(CowNet):
    """v1's backbone and heads with a second, zero-initialised stem for the motion channels. The backbone may also be a vision transformer."""
    def __init__(self, backbone, pretrained=True, motion=True):
        self_vit = backbone.startswith("vit")
        if self_vit:          # same heads as CowNet; class token and mean patch token side by side
            import timm
            nn.Module.__init__(self); self.b = timm.create_model(backbone, pretrained=pretrained, num_classes=0, drop_path_rate=0.1, img_size=224); d = 2 * self.b.num_features; self.id_emb = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 256)); self.id_out = nn.Linear(256, 16); self.geo = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU()); self.beh = nn.Sequential(nn.Dropout(0.2), nn.Linear(d + 64, 256), nn.GELU(), nn.Linear(256, 7)); c = self.b.patch_embed.proj
        else: super().__init__(backbone, pretrained); c = self.b.stem[0]
        self.vit = self_vit; self.mo = nn.Conv2d(3, c.out_channels, c.kernel_size, c.stride) if motion else None
        if motion: nn.init.zeros_(self.mo.weight); nn.init.zeros_(self.mo.bias)          # starts as a pure still-picture network

    def forward(self, x, g, m=None):
        b = self.b; m = self.mo(m) if self.mo is not None and m is not None else None
        if self.vit:
            h = b.patch_embed(x)
            if m is not None: h = h + m.flatten(2).transpose(1, 2)
            h = b.norm(b.blocks(b.norm_pre(b.patch_drop(b._pos_embed(h))))); f = torch.cat([h[:, 0], h[:, b.num_prefix_tokens:].mean(1)], 1)
        else: h = b.stem[0](x); f = b.forward_head(b.norm_pre(b.stages(b.stem[1](h if m is None else h + m))))
        e = self.id_emb(f); return self.id_out(F.gelu(e)), self.beh(torch.cat([f, self.geo(g)], 1)), e


def small(img, box):
    """The same window as crops.cut, from a half-resolution grey frame."""
    x1, y1, x2, y2 = np.asarray(box) / 2; s = WIN * max(x2 - x1, y2 - y1, 4); k = MS / s; return cv2.warpAffine(img, np.float32([[k, 0, MS / 2 - k * (x1 + x2) / 2], [0, k, MS / 2 - k * (y1 + y2) / 2]]), (MS, MS), flags=cv2.INTER_AREA if k < .6 else cv2.INTER_LINEAR)


def read(folder, t, boxes, motion=True, lags=LAGS):
    """Crops for some boxes of one frame: colour at t, and grey change since 1, 2 and 4 s earlier (zero where a frame is missing). Never reads past t.

    folder: where frames are named <second>.jpg, or a {second: path} table (then without motion)."""
    f = folder[t] if isinstance(folder, dict) else folder / f"{t}.jpg"; im = cv2.imread(str(f)); X = np.stack([cut(im, b) for b in boxes]); M = np.zeros((len(boxes), MS, MS, 3), np.int8)
    if motion:
        P = [(k, folder / f"{t - l}.jpg") for k, l in enumerate(lags[1:]) if (folder / f"{t - l}.jpg").exists()]
        if P:
            now = cv2.imread(str(f), cv2.IMREAD_REDUCED_GRAYSCALE_2); a = [small(now, b).astype(np.int16) for b in boxes]
            for k, q in P: g = cv2.imread(str(q), cv2.IMREAD_REDUCED_GRAYSCALE_2); M[..., k] = np.stack([np.clip(u - small(g, b), -127, 127) for u, b in zip(a, boxes)])
    return X, M


def warp(u8, mo, wh, cfg, train, dev):
    """v1's crop and augmentation, applied alike to the picture and to the motion channels."""
    n = len(u8); x = torch.from_numpy(u8).to(dev).permute(0, 3, 1, 2).float() / 255; m = torch.from_numpy(mo).to(dev).permute(0, 3, 1, 2).float() * (4 / 127) if mo is not None else None
    s = torch.full((n,), cfg["ctx"] / WIN, device=dev); tx = torch.zeros(n, device=dev); ty = torch.zeros(n, device=dev); j = cfg["jit"]; r = lambda *a: torch.rand(*a, device=dev)
    if train: s = s * (1 + (r(n) * 2 - 1) * j); tx, ty = (r(n) * 2 - 1) * j, (r(n) * 2 - 1) * j
    a = torch.linspace(-1, 1, cfg["res"], device=dev); gx = (a[None, None] * s[:, None, None] + tx[:, None, None]).expand(n, cfg["res"], cfg["res"]); gy = (a[None, :, None] * s[:, None, None] + ty[:, None, None]).expand(n, cfg["res"], cfg["res"]); G = torch.stack([gx, gy], -1)
    x = F.grid_sample(x, G, mode="bilinear", padding_mode="zeros", align_corners=False); m = F.grid_sample(m, G, mode="bilinear", padding_mode="zeros", align_corners=False) if m is not None else None
    k = wh.max(1).values; inside = ((gx.abs() <= (wh[:, 0] / k / WIN)[:, None, None] * 1.04) & (gy.abs() <= (wh[:, 1] / k / WIN)[:, None, None] * 1.04)).float()[:, None]
    lo, hi = cfg["dim"]; d = inside + (1 - inside) * ((lo + (hi - lo) * r(n, 1, 1, 1)) if train else cfg["dim_eval"]); x = x * d; m = m * d if m is not None else None
    if train:
        c = 1 + (r(n, 1, 1, 1) - .5) * .6; b = 1 + (r(n, 1, 1, 1) - .5) * .6; t = 1 + (r(n, 3, 1, 1) - .5) * .12; mu = x.mean((1, 2, 3), keepdim=True); x = ((x - mu) * c + mu) * b * t
        if torch.rand(()) < .5:
            ex, ey = torch.rand(2, n, 1, 1, device=dev) * 1.6 - .8; q = .1 + .25 * r(n, 1, 1); hole = 1 - (((a[None, None] - ex).abs() < q).float() * ((a[None, :, None] - ey).abs() < q).float())[:, None]; x = x * hole; m = m * hole if m is not None else None
        x = x.clamp(0, 1)
        if m is not None: m = m * c * (r(n, 1, 1, 1) > cfg["no_motion"]) * (r(n, 3, 1, 1) > cfg["no_lag"])
    return (x - torch.tensor(MEAN, device=dev)[None, :, None, None]) / torch.tensor(STD, device=dev)[None, :, None, None], m


def usable(S, chunks):
    """Rows a network trained on these segments may see. Moved boxes must match their cow's coat; both ends of every segment are left out."""
    from .common import segment_ranges
    from .seconds import EDGE
    R = segment_ranges(); a = np.array([R[g, c][0] for g, c in zip(S.group, S.chunk)]); b = np.array([R[g, c][1] for g, c in zip(S.group, S.chunk)]); need = S.lag.map({0: 0, 1: .6, 2: .7, 4: .8}).to_numpy()
    return S[S.chunk.isin(list(chunks)) & (S.match >= need) & (S.t - a >= EDGE) & (b - S.t > EDGE)].reset_index(drop=True)


def onehot(k, n, e): q = np.full((len(k), n), e / n, np.float32); q[np.arange(len(k)), k] += 1 - e; return q


def train(S, out, cfg=None, pseudo=None, init=None, device=None, log=print):
    """S: labelled rows (t, cow, y, box). pseudo: teacher-labelled rows with soft targets in columns i1..i16, b1..b7 and a weight w."""
    from .moredays import OUT as DAYS
    cfg = {**CFG, **(cfg or {})}; f = out / "model.pt"; device = device or pick_device()
    if f.exists(): return f
    out.mkdir(parents=True, exist_ok=True); torch.manual_seed(cfg["seed"]); rng = np.random.default_rng(cfg["seed"]); fy, fc = np.bincount(S.y, minlength=8)[S.y], np.bincount(S.cow, minlength=17)[S.cow]; p = fy ** -float(cfg["by"]) * fc ** -float(cfg["bc"]); p /= p.sum()
    T = [S[["t", *C]].assign(day=False)]; QI, QB, W = [onehot(S.cow.to_numpy() - 1, 16, cfg["smooth"])], [onehot(S.y.to_numpy() - 1, 7, cfg["smooth"])], [np.ones((len(S), 2), np.float32)]; n0 = len(S); k = 0
    if pseudo is not None and cfg["pseudo"] > 0:
        k = round(cfg["batch"] * cfg["pseudo"]); T.append(pseudo[["t", *C]].assign(day=True)); QI.append(pseudo[[f"i{j}" for j in range(1, 17)]].to_numpy(np.float32)); QB.append(pseudo[[f"b{j}" for j in range(1, 8)]].to_numpy(np.float32)); W.append(pseudo[["wi", "wb"]].to_numpy(np.float32)); pp = pseudo.draw.to_numpy(float); pp = pp / pp.sum()
    T = pd.concat(T, ignore_index=True); QI, QB, W = map(np.concatenate, (QI, QB, W)); g = geometry(T, *WH); wh = np.stack([T.x2 - T.x1, T.y2 - T.y1], 1).astype(np.float32); B, ts, day = T[C].to_numpy(float), T.t.to_numpy(), T.day.to_numpy()
    net = Net(cfg["backbone"], True, cfg["motion"]); cuda = device == "cuda"; torch.backends.cudnn.benchmark = cuda; scaler = torch.amp.GradScaler("cuda", init_scale=4096., enabled=cuda)          # NVIDIA cards need loss scaling in half precision; elsewhere it does nothing
    if init is not None: sd = torch.load(init, map_location="cpu", weights_only=True)["sd"]; miss = net.load_state_dict({a: b.float() if b.dtype.is_floating_point else b for a, b in sd.items()}, strict=False); assert not miss.unexpected_keys and all(q.startswith("mo.") for q in miss.missing_keys)
    net = net.to(device).to(memory_format=torch.channels_last); bb, hd = list(net.b.parameters()), [q for n, q in net.named_parameters() if not n.startswith("b.")]
    if cfg["layer_decay"] < 1: from timm.optim import param_groups_layer_decay as pg; body = [{**{k: v for k, v in q.items() if k not in ("lr_scale", "param_names")}, "lr": cfg["lr"] * q["lr_scale"]} for q in pg(net.b, cfg["wd"], layer_decay=cfg["layer_decay"])]          # early layers of a transformer move less
    else: body = [dict(params=bb, lr=cfg["lr"])]
    opt = torch.optim.AdamW([*body, dict(params=hd, lr=cfg["lr"] * 6)], weight_decay=cfg["wd"]); steps = cfg["samples"] // cfg["batch"]; sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 150) * (0.5 * (1 + np.cos(np.pi * i / steps)) * .98 + .02))
    order = [np.r_[rng.choice(n0, cfg["batch"] - k, p=p, replace=False), n0 + rng.choice(len(T) - n0, k, p=pp, replace=False) if k else np.zeros(0, int)].astype(int) for _ in range(steps)]

    def load(ix):
        ix = ix[np.argsort(ts[ix])]; X, M = np.empty((len(ix), SIDE, SIDE, 3), np.uint8), np.zeros((len(ix), MS, MS, 3), np.int8); u = np.flatnonzero(np.r_[True, np.diff(ts[ix]) > 0]); cv2.setNumThreads(1)
        for a, b in zip(u, np.r_[u[1:], len(ix)]): X[a:b], M[a:b] = read(DAYS if day[ix[a]] else BURST, ts[ix[a]], B[ix[a:b]], cfg["motion"] and not day[ix[a]])
        return ix, X, M
    ex = ThreadPoolExecutor(LOADERS); q = [ex.submit(load, order[i]) for i in range(min(16, steps))]; t0 = time.time(); run = None; ema = {a: v.detach().clone() for a, v in net.state_dict().items()}; net.train()
    for i in range(steps):
        ix, u, m = q.pop(0).result()
        if i + 16 < steps: q.append(ex.submit(load, order[i + 16]))
        x, m = warp(u, m if cfg["motion"] else None, torch.from_numpy(wh[ix]).to(device), cfg, True, device); gg = torch.from_numpy(g[ix]).to(device); gg = gg + torch.randn_like(gg) * .01; ti, tb, w = (torch.from_numpy(z[ix]).to(device) for z in (QI, QB, W))
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device in HALF): a, b, _ = net(x.to(memory_format=torch.channels_last), gg, m)
        loss = (-(ti * a.float().log_softmax(1)).sum(1) * w[:, 0]).mean() + (-(tb * b.float().log_softmax(1)).sum(1) * w[:, 1]).mean(); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 2.0); scaler.step(opt); scaler.update(); sch.step()
        if i % 4 == 0:
            d = min(.99, (1 + i) / (10 + i))
            with torch.no_grad():
                for a, v in net.state_dict().items(): ema[a].lerp_(v, 1 - d) if v.dtype.is_floating_point else ema[a].copy_(v)
        if i % 200 == 0:
            l = float(loss.detach()); run = l if run is None else .7 * run + .3 * l; log(f"  step {i}/{steps} loss {run:.3f} {cfg['batch']*(i+1)/(time.time()-t0):.0f} img/s", flush=True)
            if not np.isfinite(l): raise FloatingPointError("loss diverged")
    ex.shutdown(); sd = {a: v.half().cpu() if v.dtype.is_floating_point else v.cpu() for a, v in ema.items()}
    if not all(torch.isfinite(v).all() for v in sd.values() if v.dtype.is_floating_point): raise FloatingPointError("weights are not finite")
    torch.save(dict(sd=sd, cfg=cfg), f.with_suffix(".part")); os.replace(f.with_suffix(".part"), f)          # a run killed while saving leaves no model behind
    (out / "meta.json").write_text(json.dumps(dict(cfg=cfg, device=device, labelled=n0, pseudo=len(T) - n0, init=str(init) if init else None, seconds=time.time() - t0), indent=1)); return f


def load(f, device=None):
    """Loads v2 networks and v1 networks alike; v1's have no motion channels."""
    k = torch.load(f, map_location="cpu", weights_only=True); k["cfg"] = {**k["cfg"], "motion": k["cfg"].get("motion", False)}; n = Net(k["cfg"]["backbone"], False, k["cfg"]["motion"]); n.load_state_dict({a: b.float() if b.dtype.is_floating_point else b for a, b in k["sd"].items()}); return n.to(device or pick_device()).eval().to(memory_format=torch.channels_last), k["cfg"]


@torch.inference_mode()
def predict(f, det, folder=BURST, motion=True, device=None, view=None):
    """Log-probabilities (cow 16, behaviour 7) for each box. Reads frame t and the frames 1, 2 and 4 s before it, nothing later.
    Half precision, so about twice as fast as cropnet.predict on v1 networks; tests/test_v2.py checks that they agree."""
    device = device or pick_device(); net, cfg = load(f, device); cfg = {**cfg, **(view or {})}; det = det.reset_index(drop=True); I, Bh = np.zeros((len(det), 16), np.float32), np.zeros((len(det), 7), np.float32); B = det[C].to_numpy(float); g = geometry(det, *WH); wh = np.stack([det.x2 - det.x1, det.y2 - det.y1], 1).astype(np.float32); mo = motion and cfg["motion"]
    G = list(det.groupby("t").indices.items()); buf = []
    def one(a): cv2.setNumThreads(1); t, ix = a; return ix, *read(folder, t, B[ix], mo)
    def flush():
        ix = np.concatenate([b[0] for b in buf]); X, M = np.concatenate([b[1] for b in buf]), np.concatenate([b[2] for b in buf]); buf.clear()
        for k in range(0, len(ix), 128):
            j = ix[k:k + 128]; x, m = warp(X[k:k + 128], M[k:k + 128] if cfg["motion"] else None, torch.from_numpy(wh[j]).to(device), cfg, False, device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device in HALF): a, b, _ = net(x.to(memory_format=torch.channels_last), torch.from_numpy(g[j]).to(device), m)
            I[j], Bh[j] = a.float().log_softmax(1).cpu().numpy(), b.float().log_softmax(1).cpu().numpy()
    with ThreadPoolExecutor(LOADERS) as ex:
        for s in range(0, len(G), 64):
            buf += list(ex.map(one, G[s:s + 64])); flush()
    return I, Bh
