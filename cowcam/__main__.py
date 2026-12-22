"""python -m cowcam <command>. Every stage is resumable; finished work is skipped."""
from __future__ import annotations
import argparse, json, os, platform, shutil, subprocess, sys, time
from .common import DATA, HOME, REPORTS, ROOT, RUNS, SYNTHETIC, folds

PY = sys.executable
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/hf")); os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))


def sub(*a, env=None, check=True): return subprocess.run([PY, "-m", *a], cwd=ROOT, env={**os.environ, **(env or {})}, check=check)


def doctor():
    import torch
    r = dict(os=platform.platform(), python=platform.python_version(), cpu=os.cpu_count(), ram_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30), free_gb=round(shutil.disk_usage(ROOT).free / 1e9), torch=torch.__version__, mps=torch.backends.mps.is_available(), cuda=torch.cuda.is_available())
    if sys.platform == "darwin": r["chip"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    from .sandbox import self_test
    r["label_blind_sandbox"] = self_test()[0] if sys.platform == "darwin" else "unavailable"; REPORTS.mkdir(exist_ok=True, parents=True); (REPORTS / "machine.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))


def vision_train():
    from . import crops, stages, truth
    from .jobs import gpu
    if not (DATA / "crops/budget1080.parquet").exists(): crops.store(truth.grid())
    for f in folds():
        with gpu(f"budget_fold{f}"): stages.dev_fold(f)


def predict(run="budget1080", out="final", frames=None, dest="oof"):
    """Two sandboxed processes per fold. Refuses to touch test segments until the recipe is frozen."""
    from .evaluate import frozen_state
    from .jobs import gpu
    from .sandbox import run as box, self_test
    if not SYNTHETIC:
        ok, why = frozen_state()
        if not ok: raise SystemExit(f"recipe not frozen or changed since freezing: {why}")
    ok, note = self_test()
    if not ok: raise SystemExit(f"sandbox leak: {note}")
    ex = ["--out", out, "--run", run, "--dest", dest] + (["--frames", frames] if frames else [])
    have = [f for f in folds() if (RUNS / out / f"fold_{f}/model.joblib").exists()]
    with gpu(f"predict_{run}"):
        for f in have: box([PY, "-m", "cowcam.final", "vision", str(f), *ex], check=True)
    for f in have: box([PY, "-m", "cowcam.final", "infer", str(f), *ex], check=True)


def freeze():
    from .common import sha
    from . import behave, cropnet, detect, final
    f = ROOT / "configs/frozen.json"
    if f.exists(): raise SystemExit("already frozen; amendments must be explicit (see PROTOCOL.md)")
    if (RUNS / "oof/budget1080").exists() and any((RUNS / "oof/budget1080").glob("fold_*.parquet")): raise SystemExit("test predictions already exist")
    code = ["common", "degrade", "score", "crops", "cropnet", "detect", "associate", "temporal", "behave", "final", "stages", "truth", "wearable", "sandbox"]
    z = dict(frozen_at=time.strftime("%Y-%m-%d %H:%M:%S %Z"), camera=1, profile="budget1080", recipe=dict(detector=detect.CFG, crop_net=cropnet.CFG, association_grid=final.ASSOC, behaviour_candidates=final.MODELS, timeouts=behave.TIMEOUTS, selection="max validation macro F1, then coverage, then shorter timeout"),
             files={f"cowcam/{c}.py": sha(ROOT / f"cowcam/{c}.py") for c in code} | {"configs/official_split_s2.json": sha(ROOT / "configs/official_split_s2.json")}, selections={k: sha(RUNS / f"final/fold_{k}/selection.json") for k in folds()})
    z["hash"] = sha(z); f.write_text(json.dumps(z, indent=1)); print("frozen", z["hash"])


def status():
    S = [("fetch: labels, sensors, camera 1", (DATA / "manifests/cam1.csv").exists() or SYNTHETIC), ("fetch: dense pilot", (DATA / "manifests/pilot.csv").exists()), ("audit", (REPORTS / "audit.json").exists())]
    for f, r in folds().items():
        t = "".join(map(str, sorted(r["train"]))); S += [(f"fold {f}: detector {t}", (RUNS / f"det/{t}/best.pt").exists()), (f"fold {f}: crop network {t}", (RUNS / f"net/{t}/model.pt").exists()), (f"fold {f}: selection", (RUNS / f"final/fold_{f}/model.joblib").exists()), (f"fold {f}: blind test predictions", (RUNS / f"oof/budget1080/fold_{f}.parquet").exists())]
    S += [("frozen recipe", (ROOT / "configs/frozen.json").exists()), ("metrics", (REPORTS / "metrics.json").exists()), ("replay export", (REPORTS / "local/demo/data.json").exists())]
    for n, d in S: print(("done " if d else "TODO ") + n)
    print("\nresume with: python -m cowcam resume")
    from .extra import gpu_hours
    t, idle = gpu_hours()
    if t: print(f"accelerator hours used: {t - idle:.2f}" + (f" (ledger {t:.2f}, less {idle:.2f} paused)" if idle > .1 else ""))


def synthetic_home():
    h = ROOT / "runs/synthetic"; return h, {"COWCAM_HOME": str(h), "COWCAM_DEVICE": "cpu"}


def smoke():
    """Synthetic world through the real pipeline on CPU, ending in a dashboard export. Refuses to yield a tier."""
    h, env = synthetic_home(); from .synthetic import make
    if not (h / "SYNTHETIC").exists(): make(h)
    sub("cowcam.smoke", env=env); sub("cowcam.smoke", "select", env=env); sub("cowcam.smoke", "finish", env=env)


def main():
    p = argparse.ArgumentParser(prog="cowcam"); s = p.add_subparsers(dest="cmd", required=True)
    for n, h in dict(doctor="machine and sandbox check", audit="verify data and clocks", smoke="synthetic CPU run, end to end", train="all fold networks and selection", freeze="hash the recipe before test inference", predict="label-blind test inference", evaluate="open the truth and score", report="regenerate plots and VERDICT.md, no GPU", status="what is done", resume="continue everything unfinished", all="one command, end to end", test="automated checks", extras="after the verdict: native control, diagnostics, stress, pilot, reel, episode").items(): s.add_parser(n, help=h)
    q = s.add_parser("fetch", help="pinned, resumable download"); q.add_argument("--set", action="append"); q.add_argument("--budget-gb", type=float, default=60)
    q = s.add_parser("demo", help="local replay"); q.add_argument("--synthetic", action="store_true"); q.add_argument("--port", type=int, default=8765)
    a = p.parse_args(); c = a.cmd
    def fetch():
        from .fetch import fetch as F
        from .degrade import build
        F(getattr(a, "set", None), budget_gb=getattr(a, "budget_gb", 60)); build("budget1080")
        from .digest import check
        if not check(): raise SystemExit("the download differs from the data these results were built on")
    def aud():
        from .audit import audit
        if not audit(): raise SystemExit("audit failed")
    def train():
        vision_train()
        for f in folds(): subprocess.run([PY, "-c", f"from cowcam.final import select; select({f})"], cwd=ROOT, check=True)
    def ev():
        from .evaluate import evaluate
        evaluate()
    def rep():
        from .report import report
        report()
    def test(): sub("pytest", "-q"); from .audit import record; record(leakage=True)
    def demo():
        if a.synthetic:
            h, env = synthetic_home()
            if not (h / "reports/local/demo/data.json").exists(): smoke()
            return sub("cowcam", "demo", "--port", str(a.port), env=env, check=False)
        from . import demo as d
        if not (d.OUT / "data.json").exists(): d.export()
        d.serve(a.port)
    def resume():
        if not SYNTHETIC: fetch()
        aud(); test(); train()
        if not (ROOT / "configs/frozen.json").exists(): freeze()
        predict(); ev(); rep(); status()
    def extras():
        from .evaluate import frozen_state
        if not (REPORTS / "metrics.json").exists(): raise SystemExit("verdict first: python -m cowcam evaluate")
        for m in (["cowcam.native", "train"], ["cowcam.native", "compare"], ["cowcam.diagnose"], ["cowcam.stress"], ["cowcam.pilot"], ["cowcam.reel"]): sub(*m, check=False)
        from .extra import write; write(); from .episode import write as ep; ep(); rep()
    dict(doctor=doctor, extras=extras, fetch=fetch, audit=aud, smoke=smoke, train=train, freeze=freeze, predict=predict, evaluate=ev, report=rep, demo=demo, status=status, resume=resume, all=resume, test=test)[c]()


if __name__ == "__main__":
    main()
