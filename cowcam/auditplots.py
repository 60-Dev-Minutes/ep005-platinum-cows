"""Pictures of the evidence, from the human labels: who is visible, when, in which view, how big, and doing what.

Writes reports/plots/audit_*.png and docs/AUDIT.md (counts only, shareable) and a sheet of labelled training frames in
reports/local/audit (research footage, local only). Other cameras' label files are counted here and used nowhere else.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .common import CAM, CLASSES, COWS, REPORTS, ROOT, TAGGED, TZ, folds, local, segment_ranges
from .report import BLUE, GRID, INK, MUTE, NICE, ORANGE

RAMP = ["#f4f8fd", "#9dc8f7", "#257de0", "#0e3d7e"]; OFF = "#e4e4e4"; N = [NICE[c].replace(", ", ",\n") for c in CLASSES]


def views():
    """Boxes per camera, frame and cow from the authors' label files."""
    from .truth import LABELS
    R = []
    for c in range(1, 5):
        for p in sorted((LABELS / f"cam_{c}").glob("*.txt")):
            for l in p.read_text().splitlines():
                v = l.split()
                if v: R.append((c, int(p.name[:10]), int(float(v[0])), float(v[3]), float(v[4])))
    return pd.DataFrame(R, columns=["cam", "t", "cow", "w", "h"])


def _plt():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK}); return plt


def _heat(plt, M, rows, cols, fmt, name, title, vmax, w, h):
    from matplotlib.colors import LinearSegmentedColormap
    f, a = plt.subplots(figsize=(w, h), dpi=150); a.imshow(np.nan_to_num(M), cmap=LinearSegmentedColormap.from_list("b", RAMP), vmin=0, vmax=vmax, aspect="auto"); [s.set_visible(False) for s in a.spines.values()]; a.tick_params(length=0, colors=INK)
    a.set_xticks(np.arange(M.shape[1] + 1) - .5, minor=True); a.set_yticks(np.arange(M.shape[0] + 1) - .5, minor=True); a.grid(which="minor", color="white", lw=2); a.tick_params(which="minor", length=0)
    [a.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=9.5, color="white" if np.nan_to_num(M[i, j]) > .5 * vmax else INK) for i in range(M.shape[0]) for j in range(M.shape[1])]
    a.set_xticks(range(M.shape[1]), cols, fontsize=9.5); a.set_yticks(range(M.shape[0]), rows); a.set_title(title, loc="left", fontsize=12.5, pad=10); f.tight_layout(); f.savefig(REPORTS / f"plots/{name}.png"); plt.close(f)


def spells(v, t, seg):
    """Lengths in minutes of the runs where v is False, cut at segment boundaries."""
    out, n = [], 0
    for i in range(len(v)):
        if i and seg[i] != seg[i - 1] and n: out.append(n); n = 0
        if v[i]:
            if n: out.append(n); n = 0
        else: n += 1
    return [x * 15 / 60 for x in out + ([n] if n else [])]


def draw():
    from .truth import grid
    plt = _plt(); (REPORTS / "plots").mkdir(exist_ok=True); G = grid(); E = G[G.y > 0]; V = views(); day = G.group == 2; F = {}
    R = segment_ranges(); d = {g: sorted((a, b) for (q, _), (a, b) in R.items() if q == g) for g in (1, 2)}; noon = {g: np.mean([(a + b) / 2 for a, b in d[g]]) for g in d}; light = min(d, key=lambda g: abs(pd.Timestamp(noon[g], unit="s", tz="UTC").tz_convert(TZ).hour - 12)); day = G.group == light; E = G[G.y > 0]
    # 1. when can camera 1 see each cow
    from matplotlib.colors import ListedColormap
    ts = np.sort(G.t.unique()); M = np.where(G.y == 0, 0, np.where(G.visible, 2, 1)).reshape(len(ts), 16).T; f, a = plt.subplots(figsize=(12, 4.9), dpi=150); a.imshow(M, cmap=ListedColormap(["#ffffff", OFF, BLUE]), vmin=0, vmax=2, aspect="auto", interpolation="nearest", extent=[0, len(ts), 16.5, .5]); [s.set_visible(False) for s in a.spines.values()]; a.tick_params(length=0, colors=INK)
    [a.axhline(k + .5, color="white", lw=2) for k in range(1, 16)]; hrs = [i for i, t in enumerate(ts) if local(t)[3:] in ("00:11", "00:10", "00:12", "00:13", "00:14", "00:00", "00:01", "00:02", "00:03", "00:04", "00:05", "00:06", "00:07", "00:08", "00:09") and int(local(t)[:2]) % 3 == 0]
    a.set_xticks(hrs, [local(ts[i])[:2] + ":00" for i in hrs]); a.set_yticks(COWS, [f"Cow {c}" for c in COWS], fontsize=9.5)
    for (g, c), (x, y) in R.items(): i, j = np.searchsorted(ts, [x, y]); a.plot([i, i], [.5, 16.5], color=INK, lw=.8); a.text((i + j) / 2, .2, str(c), ha="center", va="bottom", fontsize=9.5, color=MUTE)
    a.text(-60, .2, "Segment", ha="right", va="bottom", fontsize=9.5, color=MUTE); a.set_title("When camera 1 can see each cow", loc="left", fontsize=12.5, pad=24)
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=BLUE, label="Visible"), Patch(color=OFF, label="In the pen, out of sight"), Patch(fc="white", ec=OFF, label="Out of the pen or not labelled")], frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1, 1.17), fontsize=9.5); f.tight_layout(); f.savefig(REPORTS / "plots/audit_sight_timeline.png"); plt.close(f)
    # 2. visibility by view and by cow
    key = E[["t", "cow", "y"]]; A = np.zeros((4, 7))
    for c in range(1, 5): q = key.merge(V[V.cam == c][["t", "cow"]].drop_duplicates().assign(v=1), on=["t", "cow"], how="left").v.notna(); A[c - 1] = q.groupby(key.y.to_numpy()).mean().reindex(range(1, 8))
    pct = lambda x: "" if np.isnan(x) else f"{x:.0%}"; _heat(plt, A, [f"Camera {c}" + (" (used)" if c == CAM else "") for c in range(1, 5)], N, pct, "audit_visible_by_view", "Share of each behaviour a view can see", 1, 9, 3.2)
    Q = E.pivot_table(index="cow", columns="y", values="visible", aggfunc="mean").reindex(index=COWS, columns=range(1, 8)).to_numpy(float); _heat(plt, Q, [f"Cow {c}" for c in COWS], N, pct, "audit_visible_by_cow", "Share of each cow's behaviour camera 1 can see", 1, 9, 6.6)
    # 3. minutes by cow, by light
    T = (E.groupby(["cow", "y"]).size().unstack(fill_value=0).reindex(index=COWS, columns=range(1, 8), fill_value=0) * 15 / 60).to_numpy(float); from matplotlib.colors import LogNorm
    _heat(plt, np.sqrt(T), [f"Cow {c}" for c in COWS], N, lambda x: f"{x * x:.0f}", "audit_minutes_by_cow", "Minutes of each behaviour per cow (human labels)", float(np.sqrt(T).max()), 9, 6.6)
    L = pd.crosstab(E.y, day[E.index], normalize="columns"); f, a = plt.subplots(figsize=(8.6, 4.2), dpi=150); y = np.arange(7)[::-1]; [a.spines[s].set_visible(False) for s in ("top", "right", "left")]; a.spines["bottom"].set_color(GRID); a.tick_params(length=0, colors=MUTE)
    for off, k, col, n in ((.19, True, BLUE, "Daylight"), (-.19, False, ORANGE, "Artificial light")): a.barh(y + off, L[k], .34, color=col, label=n); [a.text(v + .006, i + off, f"{v:.1%}", va="center", fontsize=9.5) for i, v in zip(y, L[k])]
    a.set_yticks(y, [NICE[c] for c in CLASSES], color=INK); a.set_xlim(0, L.to_numpy().max() * 1.12); a.set_xticks([]); a.spines["bottom"].set_visible(False); a.set_title("Share of cow-time, by lighting", loc="left", fontsize=12.5, pad=10); a.legend(frameon=False, loc="upper right"); f.tight_layout(); f.savefig(REPORTS / "plots/audit_light.png"); plt.close(f)
    # 4. how big a cow is
    px = lambda d, k=1.: np.percentile(np.maximum(d.w * 1728, d.h * 1080) * k, [10, 50, 90]); W = [(f"Camera {c}" + (" (used)" if c == CAM else ""), px(V[V.cam == c])) for c in range(1, 5)] + [(f"Camera 1 at {p}p", px(V[V.cam == CAM], p / 1080)) for p in (720, 480, 360)]
    f, a = plt.subplots(figsize=(8.6, 3.6), dpi=150); [a.spines[s].set_visible(False) for s in ("top", "right", "left")]; a.spines["bottom"].set_color(GRID); a.tick_params(length=0, colors=MUTE)
    for i, (n, (lo, m, hi)) in enumerate(W): u = BLUE if "Camera 1" in n else "#8a8a8a"; a.plot([lo, hi], [-i, -i], color=u, lw=2, solid_capstyle="round"); a.plot(m, -i, "o", color=u, ms=9, mec="white", mew=2); a.text(hi + 6, -i, f"{m:.0f}", va="center", fontsize=9.5)
    a.set_yticks([-i for i in range(len(W))], [n for n, _ in W], color=INK); a.set_xlim(0); a.set_xlabel("Longest side of the cow's box, pixels: median and middle 80%", color=MUTE); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.set_title("How big a cow is in the picture (1080p unless stated)", loc="left", fontsize=12.5, pad=10); f.tight_layout(); f.savefig(REPORTS / "plots/audit_cow_size.png"); plt.close(f)
    # 5. how long cows stay out of sight
    H = np.array([s for _, g in G.sort_values(["cow", "t"]).groupby("cow") for s in spells((g.visible | (g.y == 0)).to_numpy(), g.t.to_numpy(), (g.group * 10 + g.chunk).to_numpy())]); edges = [0, 1.01, 5.01, 15.01, 30.01, 60.01, 1e9]; names = ["Up to 1 min", "1 to 5 min", "5 to 15 min", "15 to 30 min", "30 to 60 min", "Over 60 min"]; b = np.digitize(H, edges) - 1; share = np.array([H[b == i].sum() for i in range(6)]) / H.sum(); cnt = np.bincount(b, minlength=6)
    f, a = plt.subplots(figsize=(8.6, 3.6), dpi=150); y = np.arange(6)[::-1]; a.barh(y, share, .6, color=BLUE); [a.text(v + .004, i, f"{v:.0%}  ({n:,} times)", va="center", fontsize=9.5) for i, v, n in zip(y, share, cnt)]; [s.set_visible(False) for s in a.spines.values()]; a.tick_params(length=0, colors=INK); a.set_xticks([]); a.set_yticks(y, names); a.set_xlim(0, share.max() * 1.25); a.set_title("Share of all out-of-sight time, by how long the cow stayed hidden", loc="left", fontsize=12.5, pad=10); f.tight_layout(); f.savefig(REPORTS / "plots/audit_hidden.png"); plt.close(f)
    # facts
    Z = G[G.y == 0].sort_values(["cow", "t"]); Z["run"] = (Z.t.diff().ne(15) | Z.cow.diff().ne(0)).cumsum(); I = Z.groupby("run").agg(cow=("cow", "first"), a=("t", "min"), b=("t", "max"), n=("t", "size")); from .wearable import load
    S = E[E.cow.isin(TAGGED)].merge(load(), on=["t", "cow"], how="left"); miss = (S.coord_x_cm.isna() | S.roll.isna()).groupby(S.cow.to_numpy()).sum()
    F = dict(frames=len(ts), missing_frames=int((np.diff(ts) != 15).sum()), first=local(ts[0]), last=local(ts[-1]), cow_times=len(E), unlabelled=len(Z), visible=float(E.visible.mean()), visible_day=float(E.visible[day[E.index]].mean()), visible_night=float(E.visible[~day[E.index]].mean()), by_view={int(c): float(key.merge(V[V.cam == c][["t", "cow"]].drop_duplicates().assign(v=1), on=["t", "cow"], how="left").v.notna().mean()) for c in range(1, 5)},
             hidden_share=dict(zip(names, share.tolist())), hidden_longest_min=float(H.max()), size_px={n: [float(x) for x in v] for n, v in W}, sensor_missing_by_tag={int(k): int(v) for k, v in miss.items()}, off_intervals=[dict(cow=int(r.cow), start=local(r.a), end=local(r.b), minutes=round(r.n * 15 / 60, 1)) for r in I.itertuples()])
    (REPORTS / "audit_plots.json").write_text(json.dumps(F, indent=1) + "\n"); write(F); return F


def write(F):
    I = pd.DataFrame(F["off_intervals"]); h = I.start.str[:2].astype(int); trips = [g for _, g in I.groupby(h > 12)]; A = json.loads((REPORTS / "audit.json").read_text()); v = A["visibility"]; low = F["hidden_share"]["30 to 60 min"] + F["hidden_share"]["Over 60 min"]
    T = ". ".join(f"{'All 16' if len(g) == 16 else len(g)} cows between {g.start.min()[:5]} and {g.end.max()[:5]}, {g.minutes.min():.0f} to {g.minutes.max():.0f} minutes each" for g in trips)
    L = ["# What the evidence looks like", "", "Counts from the human labels, no footage. The checks in `reports/audit.json` ran before any training; these pictures were drawn after the verdict from the same files (`python -m cowcam.auditplots`).", "",
         "## Coverage", "", f"- **Frames:** {F['frames']:,}, one every 15 seconds from {F['first']} to {F['last']} farm time. Missing frames: {F['missing_frames']}.", f"- **Cow-times:** {F['cow_times']:,} labelled with one of the seven behaviours. Another {F['unlabelled']:,} carry label 0 and are not scored.", f"- **Label 0:** two absences from the pen. {T}. Nothing else is unlabelled.", f"- **Collar sensor:** a reading is missing for {A['sensor_missing']['rows']} of {A['sensor_missing']['of']:,} cow-times of the ten tagged cows, {min(F['sensor_missing_by_tag'].values())} to {max(F['sensor_missing_by_tag'].values())} per tag. Those rows leave both sides of the paired comparison.", "", "![When camera 1 can see each cow](../reports/plots/audit_sight_timeline.png)", "",
         "## What one camera can see", "", f"- Camera 1 sees a cow in {F['visible']:.0%} of cow-times ({F['visible_day']:.0%} in daylight, {F['visible_night']:.0%} under lights). The other views manage {min(x for k, x in F['by_view'].items() if k != 1):.0%} to {max(x for k, x in F['by_view'].items() if k != 1):.0%}. Those labels are counted here and used nowhere else.", f"- Lying is the hard one: only {v['classes']['lying']['visible']:.0%} of it is in view, against over 90% for every other behaviour.", f"- A camera that answered perfectly but only for cows in view could score at most {v['mean_ceiling']:.3f}. That is a diagnostic, not a ceiling for a system that remembers.", f"- {low:.0%} of out-of-sight time comes from stretches longer than half an hour. The longest is {F['hidden_longest_min']:.0f} minutes. Bridging a few missed frames is not enough; the system has to remember.", "",
         "![By view](../reports/plots/audit_visible_by_view.png)", "", "![By cow](../reports/plots/audit_visible_by_cow.png)", "", "Blank cells: that cow never did it.", "", "![Hidden stretches](../reports/plots/audit_hidden.png)", "",
         "## Behaviours and size", "", "- Licking is rare and uneven: some cows never lick, and it happens mostly under artificial light. Its score rests on few examples.", f"- A cow's box is {F['size_px']['Camera 1 (used)'][1]:.0f} pixels long at the median in the 1080p picture and {F['size_px']['Camera 1 at 360p'][1]:.0f} at 360p.", "", "![Minutes per cow](../reports/plots/audit_minutes_by_cow.png)", "", "![By lighting](../reports/plots/audit_light.png)", "", "![Cow size](../reports/plots/audit_cow_size.png)", "",
         "Labelled example frames are drawn to `reports/local/audit/` (research footage, local only).", ""]
    (ROOT / "docs/AUDIT.md").write_text("\n".join(L))


def overlays(n=8):
    """Training frames of fold 1 with the human boxes, cow numbers and behaviours drawn on. Research footage: stays in reports/local."""
    import cv2
    from .crops import label_boxes
    from .degrade import frame_dir
    from .truth import dev
    d = REPORTS / "local/audit"; d.mkdir(parents=True, exist_ok=True); V = label_boxes(dev(1, "train"), "budget1080"); K = V.groupby(["group", "chunk"]).t.unique(); rng = np.random.default_rng(3); T = [int(rng.choice(v)) for v in K] + [int(x) for x in rng.choice(V[V.y.isin([1, 5, 6])].t.unique(), max(0, n - len(K)), replace=False)]; I = []
    P = {int(p.name[:10]): p for p in frame_dir("budget1080").glob("*.jpg")}; short = ["?", "walk", "stand", "feed up", "feed down", "lick", "drink", "lie"]; col = [(200, 200, 200), (114, 27, 216), (240, 240, 240), (0, 166, 255), (0, 120, 220), (60, 143, 138), (211, 227, 102), (219, 111, 42)]
    for t in T[:n]:
        im = cv2.imread(str(P[t]))
        for r in V[V.t == t].itertuples(): c = col[r.y]; cv2.rectangle(im, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), c, 2); s = f"{r.cow} {short[r.y]}"; (w, h), _ = cv2.getTextSize(s, 0, .62, 2); cv2.rectangle(im, (int(r.x1), int(r.y1) - h - 8), (int(r.x1) + w + 6, int(r.y1)), c, -1); cv2.putText(im, s, (int(r.x1) + 3, int(r.y1) - 5), 0, .62, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(im, local(t), (1500, 1040), 0, 1.4, (255, 255, 255), 3, cv2.LINE_AA); I.append(cv2.resize(im[:1080, 90:1830], (1160, 720), interpolation=cv2.INTER_AREA))
    s = np.vstack([np.hstack(I[i:i + 2]) for i in range(0, len(I), 2)]); cv2.imwrite(str(d / "labelled_training_frames.jpg"), s, [cv2.IMWRITE_JPEG_QUALITY, 88]); return d / "labelled_training_frames.jpg"


if __name__ == "__main__":
    print(json.dumps({k: v for k, v in draw().items() if k != "off_intervals"}, indent=1)); print(overlays())
