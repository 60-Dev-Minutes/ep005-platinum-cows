"""Is this computer ready, and does it read pictures the way the Mac did? Run once by 1_setup.bat. Uses practice hours only."""
from __future__ import annotations
import json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from windows.run import HERE, PLAN, ROOT, environment, left
os.environ.update(environment()); G, bad = {}, []


def main():
    import numpy as np, torch
    from cowcam import detect, seconds, v2, v2net
    from cowcam.associate import iou
    from cowcam.stages import frames_for
    dev = v2net.pick_device(); G.update(torch=torch.__version__, device=dev, free_gb=round(shutil.disk_usage(ROOT).free / 1e9), processors=os.cpu_count())
    if dev == "cuda": p = torch.cuda.get_device_properties(0); G.update(card=p.name, card_memory_gb=round(p.total_memory / 1e9, 1), card_supported=f"sm_{p.major}{p.minor}" in torch.cuda.get_arch_list(), driver=subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
    elif os.name == "nt": bad.append("PyTorch can't use the graphics card. Update the NVIDIA driver to version 580 or newer (https://www.nvidia.com/drivers), restart the PC, and run 1_setup.bat again")
    if G["free_gb"] < 12: bad.append(f"only {G['free_gb']} GB free on this drive; 12 GB are needed")
    if dev == "cuda" and not G["card_supported"]: bad.append(f"this PyTorch does not support {G['card']}")
    if bad: return
    print(json.dumps(G, indent=1)); w, x = [1, 2, 3], 4; b = v2.boxes(w, x); m = (b.t <= np.sort(b.t.unique())[59]).to_numpy(); d = b[m].reset_index(drop=True); a = [np.load(v2.HOME / "read/days_123_d123_4.npz")[k][m] for k in "IB"]; i, j = v2.look("days", "123", d); G.update(boxes_compared=len(d), same_name=float((i.argmax(1) == a[0].argmax(1)).mean()), same_behaviour=float((j.argmax(1) == a[1].argmax(1)).mean()), largest_change=float(np.abs(np.exp(i) - np.exp(a[0])).max()))
    if min(G["same_name"], G["same_behaviour"]) < .99: bad.append(f"this computer reads pictures differently from the Mac: {G['same_name']:.1%} same names, {G['same_behaviour']:.1%} same behaviours")
    F = list(frames_for(v2.P, [x]).values())[:16]; q = detect.predict(v2.RUNS / "det/123/best.pt", F).sort_values(["t", "x1"], ignore_index=True); C = v2.C; e = d[d.t.isin(q.t.unique())]; G["same_boxes"] = float(np.mean(np.concatenate([iou(e[e.t == t][C].to_numpy(), q[q.t == t][C].to_numpy()).max(1) for t in q.t.unique()]) > .95))
    if G["same_boxes"] < .97: bad.append(f"the detector draws different boxes here: only {G['same_boxes']:.1%} match")
    S = v2net.usable(seconds.build(log=lambda *_: None), w); L = v2.lessons("days", w)
    with tempfile.TemporaryDirectory(dir=HERE, ignore_cleanup_errors=True) as t:
        for k in ("vit", "days"): f = v2net.train(S, Path(t) / k, {**v2.NEW[k], "samples": 64 * 60}, pseudo=L, log=lambda *a, **q: None); s = json.loads((f.parent / "meta.json").read_text())["seconds"]; G[f"{k}_pictures_per_second"] = round(64 * 60 / s); G[f"{k}_minutes"] = round(v2.NEW[k].get("samples", v2net.CFG["samples"]) / (64 * 60 / s) / 60, 1)
    r = subprocess.run([sys.executable, "-c", "import numpy as np, lightgbm as l; x = np.random.rand(500, 5); l.train(dict(verbose=-1, num_threads=1), l.Dataset(x, x[:, 0] > .5), 5); print('ok')"], capture_output=True, text=True)
    if r.stdout.strip() != "ok": bad.append("LightGBM does not start: " + r.stderr.strip()[-300:])


if __name__ == "__main__":
    t = time.time()
    try: main()
    except (OSError, ImportError) as e: bad.append(f"a library or file could not be opened: {e}. If it names a .dll, install https://aka.ms/vs/17/release/vc_redist.x64.exe and run 1_setup.bat again")
    (HERE / "check.json").write_text(json.dumps(dict(**G, problems=bad), indent=1)); print(json.dumps(G, indent=1))
    if bad: print("\nNot ready:\n- " + "\n- ".join(bad)); sys.exit(1)
    print(f"\nEverything works. This computer reads pictures like the Mac did ({G['same_name']:.1%} same names).\nThe whole job should take {left([s for s in PLAN if not s[2]()], {})}. ({time.time() - t:.0f} s for this check)")
