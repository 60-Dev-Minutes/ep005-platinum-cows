"""Works through the rest of the second attempt's training on another computer, such as a Windows PC with an NVIDIA card.

Stop it whenever you like and start it again: finished work is kept, and a half-trained network starts over. Nothing here touches a fold's own
test segment. The locked final test is not part of it, because its blindfold (cowcam/v2.py) is built on macOS.

    python windows/run.py          everything that is still missing, then ep005-results.zip
    python windows/run.py pack     only the zip, with whatever is finished
"""
from __future__ import annotations
import hashlib, json, os, platform, subprocess, sys, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; HERE = ROOT / "windows"; RUNS = ROOT / "runs"; V2 = RUNS / "v2"; LOG = HERE / "log.txt"; TIMES = HERE / "times.json"; ZIP = ROOT / "ep005-results.zip"
THREE, FOUR, CONTROL = ("125", "135", "145", "235", "245", "345"), ("1234", "1235", "1245", "1345", "2345"), ("123", "124", "134", "234")
have = lambda *names: lambda: all((V2 / n).exists() for n in names); five = lambda name: have(*(name.format(f) for f in range(1, 6))); count = lambda kind, n: lambda: len(list((V2 / "read").glob(f"{kind}_*.npz"))) >= n
v2 = lambda *a: ["-m", "cowcam.v2", *a]; net = lambda kind, w: (f"train {kind} {w}", v2("train", kind, w), have(f"{kind}/{w}/model.pt"), kind)
# what to do, how, how to tell that it is done, and what kind of work it is (for the time estimate)
PLAN = [*(net(k, w) for w in THREE for k in ("vit", "days")),
        ("read the practice hours", v2("outputs"), lambda: count("vit", 20)() and count("days", 20)(), "outputs"),
        *(net(k, w) for w in FOUR for k in ("vit", "days")),
        ("choose the networks for each fold", v2("choose"), five("choice_{}.json"), "choose"), ("build the tables", v2("tables"), five("rows_{}.joblib"), "tables"), ("fit the trees", v2("trees"), five("time_{}.joblib"), "trees"),
        ("fit the recurrent network", v2("memory"), five("memory_{}.pt"), "memory"), ("fit the thresholds", v2("thresholds"), five("thresholds_{}.json"), "thresholds"), ("try out every new network", v2("try_out"), lambda: len(json.loads((V2 / "tried_out.json").read_text())) >= 10 if (V2 / "tried_out.json").exists() else False, "try_out"),
        ("measure what each change was worth", ["-m", "cowcam.v2report", "steps"], lambda: (ROOT / "reports/v2_design.json").exists(), "design"),
        *(net("plain", w) for w in CONTROL), ("read the control's practice hours", v2("outputs", "plain", "1"), count("plain", 4), "control"), ("measure how sure the differences are", ["scripts/how_sure.py"], lambda: (ROOT / "reports/v2_how_sure.json").exists(), "sure")]
EXTRAS = ("design", "plain", "control", "sure")          # explain the result, decide nothing: if one fails, the rest goes on
MINUTES = dict(vit=16, days=13, plain=10, outputs=25, choose=40, tables=8, trees=40, memory=40, thresholds=1, try_out=4, design=25, control=4, sure=30)          # first guesses; replaced by this computer's own times


def environment():
    cpu = os.cpu_count() or 8; c = ROOT / ".cache"
    return {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "PYTHONNOUSERSITE": "1", "HF_HOME": str(c / "hf"), "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1", "YOLO_CONFIG_DIR": str(c / "ultralytics"), "MPLCONFIGDIR": str(c / "matplotlib"), "COWCAM_LOADERS": str(max(4, cpu - 2))}


def stay_awake():
    """Asks Windows not to go to sleep while this program runs. Changes no setting."""
    if os.name == "nt": import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def alone():
    """Keeps a second window from doing the same work. The returned file must stay open: closing it lets go."""
    f = (HERE / "run.lock").open("a")
    try:
        if os.name == "nt": import msvcrt; f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else: import fcntl; fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError: return None


def say(*a):
    s = " ".join(map(str, a)); print(s, flush=True)
    with LOG.open("a", encoding="utf-8") as f: f.write(s + "\n")


def run(args):
    p = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=environment(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    try:
        for line in p.stdout: say("   ", line.rstrip())
        return p.wait()
    except KeyboardInterrupt: p.kill(); raise


def left(todo, T):
    """Time still needed, from this computer's own times, else from the speeds check.py measured, else a guess."""
    f = HERE / "check.json"; c = json.loads(f.read_text()) if f.exists() else {}; G = {**MINUTES, **{k: c[f"{q}_minutes"] + e for k, q, e in (("vit", "vit", 4), ("days", "days", 4), ("plain", "days", 0)) if c.get(f"{q}_minutes")}}
    m = sum(sum(T[k]) / len(T[k]) if T.get(k) else G[k] for *_, k in todo); return f"about {m / 60:.1f} hours" if m > 90 else f"about {max(1, round(m))} minutes"


def go():
    stay_awake(); LOG.parent.mkdir(exist_ok=True); T = json.loads(TIMES.read_text()) if TIMES.exists() else {}; say(f"\n=== started {time.strftime('%d %b %H:%M')} on {platform.platform()}")
    gave_up = set()
    while todo := [s for s in PLAN if not s[2]() and s[0] not in gave_up]:
        name, args, done, kind = todo[0]; say(f"\n[{time.strftime('%H:%M')}] {len(PLAN) - len(todo)} of {len(PLAN)} steps done, {left(todo, T)} left. Now: {name}")
        for again in (False, True):
            t = time.monotonic(); code = run(args)
            if code == 0 and done(): break
            if again and kind in EXTRAS: say(f"    Failed twice: {name}. It is only an extra, so the rest goes on."); gave_up.add(name); break
            if again: say(f"\nThis step failed twice: {name}. The lines above say why.\nPlease copy the file below to the Mac and show it to Claude. Everything finished so far is kept."); pack(); return 1
            say("    That didn't work. Trying once more in 20 seconds."); time.sleep(20)
        if name not in gave_up: T.setdefault(kind, []).append((time.monotonic() - t) / 60); TIMES.write_text(json.dumps(T))
    pack(); return 0


def pack():
    """Everything made on this computer, with a checksum for each file. The package's own files stay out."""
    came = set(json.loads((HERE / "package.json").read_text(encoding="utf-8"))["runs"]); new = [p for p in sorted(RUNS.rglob("*")) if p.is_file() and p.suffix not in (".part", ".lock") and p.relative_to(ROOT).as_posix() not in came]
    new += [p for p in (ROOT / "reports/v2_design.json", ROOT / "reports/v2_how_sure.json", LOG, TIMES, HERE / "check.json") if p.exists()]; S = {}; part = ZIP.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in new: n = p.relative_to(ROOT).as_posix(); S[n] = hashlib.sha256(p.read_bytes()).hexdigest(); z.write(p, n)
        z.writestr("results.json", json.dumps(dict(made=time.strftime("%Y-%m-%d %H:%M"), finished=[s[0] for s in PLAN if s[2]()], missing=[s[0] for s in PLAN if not s[2]()], files=S), indent=1))
    os.replace(part, ZIP); miss = [s[0] for s in PLAN if not s[2]()]
    say(f"\n{'Finished.' if not miss else 'Finished, except for: ' + ', '.join(miss) + '.' if len(miss) < 8 else f'Not finished yet: {len(miss)} steps are missing.'} {len(new)} files, {ZIP.stat().st_size / 1e9:.1f} GB, are in\n  {ZIP}\nCopy that file to the home folder of your Mac and tell Claude it is there.")


if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]: sys.exit(pack())
    if (only := alone()) is None: sys.exit("The training is already running in another window. You can close this one.")
    try: sys.exit(go())
    except KeyboardInterrupt: say("\nStopped. Everything finished so far is kept; start 2_train.bat again to carry on.")
