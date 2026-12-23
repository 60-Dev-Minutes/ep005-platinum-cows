"""The second attempt, end to end. Exploratory: it was designed after v1's test scores were known, and cannot change v1's Silver.
Stopped on 23 December 2026 before `freeze`. The final test was never run, so it has no result (docs/EXPERIMENTS.md).

Same camera, pictures, decision times, scorer and one-answer-per-cow rule. It differs from v1 in ways chosen on validation hours only
(PROTOCOL.md, "Second attempt"). Every fold uses all four of its non-test segments, as the collar method always did: networks for the
test segment train on all four, and each of the four is read by networks that never saw it, to teach the behaviour-over-time model.

    python -m cowcam.v2 train | outputs | choose | tables | trees | memory | thresholds | rehearse | try_out | freeze | predict | evaluate | status
"""
from __future__ import annotations
import itertools, json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from .common import CAM, REPORTS, ROOT, RUNS, folds, sha
from .jobs import whole
from .selftrain import inside
from .stages import tag

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))          # whatever loads the detector library first: its settings stay in the project
HOME = RUNS / os.environ.get("COWCAM_V2", "v2"); FROZEN = ROOT / "configs/frozen_v2.json"; P = "budget1080"; C = ["x1", "y1", "x2", "y2"]
NEW = {"vit": dict(pseudo=0.5, backbone="vit_small_patch14_reg4_dinov2.lvd142m", lr=1e-4, layer_decay=0.8, samples=120000), "days": dict(pseudo=0.5)}          # a small vision transformer, then v1's kind of network; both learn from every labelled second and from twelve unlabelled days. The rest is v2net.CFG
TESTED = {"eyes": dict(pseudo=0.5), "plain": dict(pseudo=0.0)}          # trained on fold 1's segments only, to compare with "days", and never part of the system: licking on the unlabelled days checked by eye (cowcam/eyes.py), and no unlabelled days at all
SECOND = ("days", "eyes")          # kinds whose self-made labels come from the transformer of the same segments: a second round
LOOKS = dict(name=dict(ctx=1.08), behaviour=dict(dim_eval=0.65))          # crop size; brightness of what lies outside the box
KINDS = ("first", *NEW)          # v1's networks, then the new kinds
EVERY, TEACHERS = 180, 2          # seconds between the frames used from unlabelled days; how many of v1's networks label them, those trained on most footage first
ORDER = ["123", "124", "134", "234"]          # one complete fold first, so that the design can be judged early
CODE = ["common", "degrade", "score", "crops", "cropnet", "detect", "associate", "temporal", "behave", "final", "stages", "truth", "sandbox", "burst", "moredays", "seconds", "selftrain", "v2net", "v2time", "v2seq", "v2", "evaluate", "wearable", "v2eval"]


def four(fold): r = folds()[fold]; return sorted(r["train"] + r["val"]), r["test"][0]
def sets(): return [list(q) for q in itertools.combinations(range(1, 6), 3)] + [four(f)[0] for f in folds()]
def drawer(w):
    """The v1 detector that draws the boxes: the largest one trained inside these segments (for four segments, the fold's own)."""
    own = [tag(r["train"]) for f, r in folds().items() if four(f)[0] == sorted(w)]; return own[0] if own else inside(w, "det", "best.pt")[0]


# --- PyTorch processes ---
def lessons(kind, w, log=print):
    """Self-made labels for the unlabelled days. Every network that helps to write them was trained inside the same segments."""
    from .selftrain import teach, teach_again
    if {**NEW, **TESTED}[kind]["pseudo"] == 0: return None
    d = teach(w, every=EVERY, most=TEACHERS, log=log)
    if kind not in SECOND: return d
    if not (HOME / f"vit/{tag(w)}/model.pt").exists(): raise SystemExit(f"{kind} {tag(w)} learns from the transformer {tag(w)}, which is not trained yet")
    again = teach_again(w, lambda b, folder: look("vit", tag(w), b, folder), every=EVERY, most=TEACHERS, log=log)
    if kind != "eyes": return again
    from . import eyes
    return eyes.apply(w, d, again, log=log)


def train(kinds=None, only=None, log=print):
    """Fifteen networks of each new kind: ten on three segments, five on four. Resumable."""
    from . import seconds, v2net
    from .jobs import gpu
    S = seconds.build(log=lambda *_: None)
    for w in sorted(sets(), key=lambda w: (len(w), tag(w) not in ORDER, tag(w))):
        for k in kinds or NEW:
            d = HOME / f"{k}/{tag(w)}"
            if (d / "model.pt").exists() or (only and tag(w) not in only): continue
            with gpu(f"v2_{k}_{tag(w)}"): log(f"[v2] {k} network {tag(w)} {time.strftime('%X')}", flush=True); v2net.train(v2net.usable(S, w), d, {**NEW, **TESTED}[k], pseudo=lessons(k, w, log), log=log)


def cross(w): return [x for x in range(1, 6) if x not in w]


def boxes(w, x):
    """Boxes on segment x from a detector that learned only inside w. v1's own files are read, never added to."""
    n = drawer(w); old, f = RUNS / f"det/{n}/boxes_{P}_{x}.parquet", HOME / f"boxes/{n}_{x}.parquet"
    if old.exists() or f.exists(): return pd.read_parquet(old if old.exists() else f)
    from . import detect as D
    from .stages import frames_for
    f.parent.mkdir(parents=True, exist_ok=True); d = D.predict(RUNS / f"det/{n}/best.pt", list(frames_for(P, [x]).values())).sort_values(["t", "x1"], ignore_index=True); whole(f, d.to_parquet); return d


def look(kind, n, det, folder=None):
    """A new network's two looks at each box. The name comes from a tight crop of the still picture: motion and neighbours say nothing about
    a coat. The behaviour comes from picture and motion with the surroundings left visible."""
    from . import v2net
    f, src = HOME / f"{kind}/{n}/model.pt", dict(folder=folder) if folder else {}; return v2net.predict(f, det, motion=False, view=LOOKS["name"], **src)[0], v2net.predict(f, det, view=LOOKS["behaviour"], **src)[1]


def reading(kind, n, w, x, make=False):
    """One network's view of those boxes: log-probabilities for the 16 names and the 7 behaviours. kind: first (v1's networks) or a folder of new ones.
    Only `outputs` makes them; anywhere else a missing reading is an error, because LightGBM processes must never start PyTorch."""
    old, f = RUNS / f"net/{n}/pred_{P}_d{drawer(w)}_{x}.npz", HOME / f"read/{kind}_{n}_d{drawer(w)}_{x}.npz"
    if kind == "first" and old.exists(): z = np.load(old); return z["I"], z["B"]
    if not f.exists():
        if not make: raise FileNotFoundError(f"{f.name}: run `outputs` first")
        from . import v2net
        from .stages import frames_for
        f.parent.mkdir(parents=True, exist_ok=True); I, B = v2net.predict(RUNS / f"net/{n}/model.pt", boxes(w, x), frames_for(P, [x])) if kind == "first" else look(kind, n, boxes(w, x)); whole(f, lambda h: np.savez(h, I=I, B=B))
    z = np.load(f); return z["I"], z["B"]


def movement(w, x):
    """Where the motion of those boxes is stored: v1's development file if there is one, else our own."""
    from .burst import motion_file
    old = motion_file(drawer(w), x); return old if old.exists() else HOME / f"motion/{drawer(w)}_{x}.npz"


def blend(w, x, kinds=KINDS):
    """v1's networks inside w averaged first; then every kind counts the same."""
    mean = lambda Z: tuple(np.mean([z[k] for z in Z], 0) for k in (0, 1)); return mean([mean([reading("first", n, w, x) for n in inside(w)]) if k == "first" else reading(k, tag(w), w, x) for k in kinds])


def outputs(kinds=None, only=None, log=print):
    """Each training segment read by networks that never saw it. No test segment of the same fold is involved. only: folds; default all."""
    from .jobs import gpu
    for w in sets()[:10]:
        for x in cross(w):
            if only and not any(sorted([*w, x]) == four(f)[0] for f in only): continue
            with gpu(f"v2_read_{tag(w)}_{x}"): d = boxes(w, x); [reading("first", n, w, x, True) for n in inside(w)] if "first" in (kinds or KINDS) else None; [reading(k, tag(w), w, x, True) for k in (kinds or KINDS) if k != "first"]
            log(f"[v2] {tag(w)} read segment {x}: {len(d)} boxes {time.strftime('%X')}", flush=True)


# --- nothing stale: every step notes which files it was made from ---
STEPS = ("choose", "tables", "trees", "memory", "thresholds")


def _made(f, step, inputs): g = HOME / f"lineage/{step}_{f}.json"; g.parent.mkdir(exist_ok=True); g.write_text(json.dumps({p.relative_to(HOME).as_posix(): sha(p) for p in inputs}, indent=1))


def stale(f):
    """Steps of this fold that were never noted, or whose inputs have changed since. Must be empty before the freeze."""
    R = []
    for n in STEPS:
        g = HOME / f"lineage/{n}_{f}.json"
        if not g.exists() or any(not (HOME / p).exists() or sha(HOME / p) != h for p, h in json.loads(g.read_text()).items()): R.append(n)
    return R


def _readings(f, kinds):
    """Our own reading files behind a fold's tables."""
    R = []
    for x in four(f)[0]: w = [q for q in four(f)[0] if q != x]; R += [p for k in kinds for n in (inside(w) if k == "first" else [tag(w)]) if (p := HOME / f"read/{k}_{n}_d{drawer(w)}_{x}.npz").exists()]
    return R


# --- LightGBM processes ---
def table(fold, kinds=KINDS, assoc=None):
    """Training rows of the behaviour-over-time model: the fold's four non-test segments, each read out of sample. With human labels attached."""
    from . import final, v2time
    from .truth import chunks
    K = []
    for x in four(fold)[0]: w = [q for q in four(fold)[0] if q != x]; det = boxes(w, x); K.append(v2time.rows(P, x, det, *blend(w, x, kinds), *v2time.motion(det, file=movement(w, x)), assoc or v2time.ASSOC))
    k = pd.concat([q[0] for q in K], ignore_index=True); y, u = final.rows_for_training(k, chunks(four(fold)[0])); return dict(k=k, X=np.concatenate([q[1] for q in K]).astype(np.float32), y=y, u=u, cols=K[0][2])


def held_out(D, Pr, timeout=None):
    """Macro F1 on each of the four segments, every eligible cow-time, from answers and thresholds that never used that segment."""
    from . import behave, v2time
    from .score import confusion, f1_from_confusion
    k, y, u = D["k"], D["y"], D["u"]; ch = k.chunk.to_numpy(); lost = ~k.visible.to_numpy() & (k.age.to_numpy() > (timeout or v2time.TIMEOUT)); R = {}
    for g in np.unique(ch): o = u & (ch != g); b, _ = behave.fit_bias(Pr[o], y[o], ch[o]); e = (ch == g) & (y > 0); p = (np.log(Pr[e] + 1e-9) + b).argmax(1) + 1; p[lost[e]] = 0; R[int(g)] = f1_from_confusion(confusion(y[e], p))
    return R


MIXES = {"first": ("first",), "first + days": ("first", "days"), "first + vit": ("first", "vit"), "days + vit": ("days", "vit"), "all": ("first", "days", "vit")}
NAMING = {f"conf {c}, tau {t}": dict(conf=c, tau=t) for c in (.15, .25, .4) for t in (.1, .2, .35)}; START = "conf 0.25, tau 0.2"


def _judge(a):
    """One setting for one fold: a single tree model, each of the four segments judged by a model fitted on the other three. LightGBM process."""
    from . import v2time
    f, m, n = a; D = table(f, MIXES[m], {**v2time.ASSOC, **NAMING[n]}); ch = D["k"].chunk.to_numpy(); Pr = np.zeros((len(ch), 7))
    for g in np.unique(ch): o = D["u"] & (ch != g); Pr[ch == g] = v2time._fit(("lgbm_p3", 0, D["X"][o], D["y"][o], D["X"][ch == g]))
    R = held_out(D, Pr); return dict(fold=f, mix=m, naming=n, f1=float(np.mean([v.mean() for v in R.values()])), by_segment={str(g): float(v.mean()) for g, v in R.items()}, by_class=np.mean(list(R.values()), 0).tolist(), named=float((D["k"].visible & (D["y"] > 0)).sum() / (D["y"] > 0).sum()))


def choose(only=None, workers=4, log=print):
    """Which networks are averaged, then how freely a box may be given a name. The same rule in every fold: the best held-out score on that fold's own four segments."""
    from concurrent.futures import ProcessPoolExecutor
    fs = only or list(folds()); best = lambda R, c: {k: g.sort_values(["f1", c], ascending=[False, True])[c].iloc[0] for k, g in pd.DataFrame(R).groupby("fold")}; show = lambda R, c: log(pd.DataFrame(R).pivot(index=c, columns="fold", values="f1").assign(mean=lambda d: d.mean(1)).round(4).to_string(), flush=True)
    done = [k for k in fs if (HOME / f"choice_{k}.json").exists()]; fs = [k for k in fs if k not in done]
    if fs:
        with ProcessPoolExecutor(workers) as ex: A = list(ex.map(_judge, [(k, m, START) for k in fs for m in MIXES])); mix = best(A, "mix"); show(A, "mix"); B = list(ex.map(_judge, [(k, mix[k], n) for k in fs for n in NAMING])); nam = best(B, "naming"); show(B, "naming")
        for k in fs: _made(k, "choose", _readings(k, KINDS)); whole(HOME / f"choice_{k}.json", lambda h: h.write(json.dumps(dict(mix=mix[k], naming=nam[k], tried=[r for r in A + B if r["fold"] == k]), indent=1).encode()))
    return {k: json.loads((HOME / f"choice_{k}.json").read_text()) for k in (only or folds())}


def chosen(fold):
    from . import v2time
    z = json.loads((HOME / f"choice_{fold}.json").read_text()); return MIXES[z["mix"]], {**v2time.ASSOC, **NAMING[z["naming"]]}


def tables(only=None, log=print):
    import joblib
    choose(only, log=log)
    for f in only or folds():
        g = HOME / f"rows_{f}.joblib"
        if not g.exists(): m, n = chosen(f); D = table(f, m, n); _made(f, "tables", [HOME / f"choice_{f}.json", *_readings(f, m)]); whole(g, lambda h: joblib.dump(D, h)); log(f"[v2] fold {f}: {len(D['y'])} rows, {int(D['u'].sum())} usable, networks {m}, naming {n} {time.strftime('%X')}", flush=True)


def trees(only=None, log=print):
    """LightGBM process."""
    import joblib
    from . import v2time
    for f in only or folds():
        g = HOME / f"time_{f}.joblib"
        if not g.exists(): D = joblib.load(HOME / f"rows_{f}.joblib"); u = D["u"]; m = v2time.Family().fit(D["X"][u], D["y"][u], D["k"].chunk.to_numpy()[u], D["cols"], seeds=(0, 1, 2)); _made(f, "trees", [HOME / f"rows_{f}.joblib"]); whole(g, lambda h: joblib.dump(m, h, compress=3)); log(f"[v2] fold {f}: trees, out-of-fold {m.oof_score:.4f} {time.strftime('%X')}", flush=True)


def memory(only=None, log=print):
    """PyTorch process, CPU."""
    import joblib
    from . import v2seq
    for f in only or folds():
        g = HOME / f"memory_{f}.pt"; q = g.with_suffix(".part")
        if not g.exists(): v2seq.fit(joblib.load(HOME / f"rows_{f}.joblib"), q, log=lambda *a, **k: None); o = v2seq.torch.load(q, weights_only=True)["oof"].numpy(); whole(HOME / f"memory_oof_{f}.npy", lambda h: np.save(h, o)); _made(f, "memory", [HOME / f"rows_{f}.joblib"]); os.replace(q, g); log(f"[v2] fold {f}: memory {time.strftime('%X')}", flush=True)


def pool(trees, memory):
    """Both behaviour models count the same. Their log-probabilities are averaged, which is also the scale the class thresholds work on."""
    L = (np.log(trees + 1e-6) + np.log(memory + 1e-6)) / 2; Q = np.exp(L - L.max(1, keepdims=True)); return Q / Q.sum(1, keepdims=True)


def thresholds(only=None, log=print):
    """One additive bias per behaviour, fitted on the out-of-fold answers of both models together. Training segments only."""
    import joblib
    from . import behave
    for f in only or folds():
        D = joblib.load(HOME / f"rows_{f}.joblib"); u = D["u"]; P = pool(joblib.load(HOME / f"time_{f}.joblib").oof, np.load(HOME / f"memory_oof_{f}.npy")); b, s = behave.fit_bias(P, D["y"][u], D["k"].chunk.to_numpy()[u]); _made(f, "thresholds", [HOME / f"{n}_{f}.{t}" for n, t in (("rows", "joblib"), ("time", "joblib"), ("memory", "pt"), ("memory_oof", "npy"))]); whole(HOME / f"thresholds_{f}.json", lambda h: h.write(json.dumps(dict(bias=b.tolist(), out_of_fold=float(s))).encode())); log(f"[v2] fold {f}: out-of-fold {s:.4f}", flush=True)


# --- freeze, blind test, score ---
def _borrowed():
    """v1's detectors and networks that the test pass uses: {name: file}."""
    return {f"det/{drawer(four(f)[0])}": RUNS / f"det/{drawer(four(f)[0])}/best.pt" for f in folds()} | {f"net/{n}": RUNS / f"net/{n}/model.pt" for f in folds() for n in inside(four(f)[0])}


def freeze():
    """Hashes of code, recipe, choices and every weight file. Needs a current rehearsal of every fold, and every network tried out."""
    from . import v2net, v2seq, v2time
    if FROZEN.exists(): raise SystemExit("already frozen")
    if (old := {f: b for f in folds() if (b := stale(f))}): raise SystemExit(f"made from files that have changed since: {old}")
    R = {f: json.loads(p.read_text()) if (p := HOME / f"rehearsal_{f}.json").exists() else {} for f in folds()}; bad = [f for f, r in R.items() if r.get("stamp") != _stamp(f) or (r["features_equal"] or 0) < .999 or (r["same_name"] or 0) < .999]
    if bad: raise SystemExit(f"folds {bad}: no rehearsal of the current code and models, or it did not read pictures the way the behaviour models were taught")
    if (HOME / "oof").exists(): raise SystemExit("test predictions already exist")
    W = {f"{k}/{tag(w)}": HOME / f"{k}/{tag(w)}/model.pt" for k in KINDS if k != "first" for w in sets()}; T = {f"{n}_{f}": HOME / f"{n}_{f}.{x}" for n, x in MODELS for f in folds()}; miss = [str(p) for p in [*W.values(), *T.values()] if not p.exists()]
    if miss: raise SystemExit(f"not trained yet: {miss}")
    tried = json.loads((HOME / "tried_out.json").read_text()) if (HOME / "tried_out.json").exists() else {}; bad = [f"{k}/{tag(four(f)[0])}" for f in folds() for k in NEW if (r := tried.get(f"{k}/{tag(four(f)[0])}", {})).get("sha") != sha(HOME / f"{k}/{tag(four(f)[0])}/model.pt") or not r["finite"] or min(r["same_name"], r["same_behaviour"]) < .7]
    if bad: raise SystemExit(f"not tried out, or answers do not make sense: {bad}")
    z = dict(frozen_at=time.strftime("%Y-%m-%d %H:%M:%S %Z"), status="exploratory: designed after v1's test scores were known", camera=CAM, profile=P, recipe=dict(networks={k: "v1's networks inside the allowed segments" if k == "first" else {**v2net.CFG, **NEW[k]} for k in KINDS}, unlabelled_seconds_between_frames=EVERY, first_teachers=TEACHERS, second_round=SECOND, looks=LOOKS, memory=v2seq.CFG, chosen_per_fold={f: dict(zip(("networks", "naming"), chosen(f))) for f in folds()}, family=v2time.FAMILY, longest_guess_s=v2time.TIMEOUT, fitted_on="all four non-test segments"),
             files={f"cowcam/{c}.py": sha(ROOT / f"cowcam/{c}.py") for c in CODE} | {"configs/official_split_s2.json": sha(ROOT / "configs/official_split_s2.json")}, networks={k: sha(p) for k, p in W.items()}, behaviour_models={str(k): sha(p) for k, p in T.items()}, first_run_weights={k: sha(p) for k, p in _borrowed().items()}, rehearsal=R, tried_out=tried)
    z["hash"] = sha(z); FROZEN.write_text(json.dumps(z, indent=1, default=str) + "\n"); print("frozen", z["hash"])


def frozen_state():
    if not FROZEN.exists(): return False, ["not frozen"]
    z = json.loads(FROZEN.read_text()); bad = [f for f, h in z["files"].items() if sha(ROOT / f) != h] + [f"network {k}" for k, h in z["networks"].items() if sha(HOME / f"{k}/model.pt") != h] + [f"behaviour model {k}" for k, h in z["behaviour_models"].items() if sha(next(HOME.glob(f"{k}.*"))) != h] + [f"first run's {k}" for k, h in z["first_run_weights"].items() if sha(_borrowed()[k]) != h]; return not bad, bad


MODELS = (("time", "joblib"), ("memory", "pt"), ("thresholds", "json"), ("choice", "json"))


def parts(fold, x=None):
    """Segments learned from, segment to answer, where this fold's answers go. With x: a rehearsal on one of the fold's own non-test segments, read by networks that never saw it."""
    w, e = four(fold)
    if x is None: return w, e, HOME / f"oof/{fold}"
    if x not in w: raise SystemExit(f"segment {x} is fold {fold}'s test segment: no rehearsing on it")
    return [q for q in w if q != x], x, HOME / f"rehearsal/{fold}"


def needed(fold, x=None):
    """All that blind inference may open under runs/ and data/: the pictures, this fold's own networks and behaviour models, and its own output folder."""
    from .burst import OUT
    from .degrade import frame_dir
    w, _, d = parts(fold, x); K = chosen(fold)[0]
    return [frame_dir(P), OUT, RUNS / f"det/{drawer(w)}/best.pt", *[RUNS / f"net/{n}/model.pt" for n in inside(w) if "first" in K], *[HOME / f"{k}/{tag(w)}/model.pt" for k in K if k != "first"], *[HOME / f"{n}_{fold}.{t}" for n, t in MODELS], d]


GIT = (("literal", "HEAD"), ("literal", "commondir"), ("literal", "packed-refs"), ("subpath", "refs/heads"))          # the detector library notes the current commit when it loads. The history itself stays closed


def blind(args, fold, x=None, **kw):
    """v1's blindfold (labels, sensors, native pictures, other cameras, reports, network), and beyond it the whole home folder and /tmp are closed, except this
    project's code and Python, and under runs/ and data/ what `needed` lists. So neither forgotten label files, nor copies of this project, nor networks that
    have seen the test hours can be read. (The names of the network folders may be listed, not what is in them.) Nothing can be written there either, except answers."""
    from .common import DATA
    from .sandbox import profile
    w = lambda p: f'({"literal" if p.suffix else "subpath"} "{p}")'; N = needed(fold, x); own = [ROOT / n for n in ("cowcam", "configs", "tests", ".venv/lib", ".venv/bin", ".python", ".cache/ultralytics", ".cache/hf")]
    rules = f'(deny file-read-data file-write* (subpath "{Path.home()}") (subpath "/private/tmp"))\n(allow file-read-data (literal "{ROOT}") (literal "{ROOT}/.venv/pyvenv.cfg") {" ".join(f'(subpath "{p}")' for p in own)} {" ".join(f'({k} "{ROOT}/.git/{n}")' for k, n in GIT)})\n(deny file-read-data file-write* (subpath "{RUNS}") (subpath "{DATA}"))\n(allow file-read-data (regex #"^{re.escape(str(RUNS))}/(net|det)(/[0-9]+)?$") {" ".join(map(w, N))})\n(allow file-write* {w(N[-1])})\n'
    return subprocess.run(["/usr/bin/sandbox-exec", "-p", profile() + rules, *args], cwd=ROOT, **kw)


def blind_test(fold, x=None, thin=1):
    """Tries to open every file under runs/, data/ and reports/, and to list the folders around the project, from behind the blindfold. Exactly the listed files may open,
    and no folder outside the project. Writing must fail everywhere but in the output folder. thin: for a quick check, only every so many pictures."""
    from .common import DATA
    N = needed(fold, x); every = [p for r in (RUNS, DATA, REPORTS) for d, _, fs in os.walk(r) for p in (os.path.join(d, f) for f in fs) if not os.path.islink(p)]; every = [p for i, p in enumerate(every) if i % thin == 0 or not p.endswith(".jpg")]; around = [str(Path.home()), str(ROOT.parent), "/private/tmp"]
    code = "import os,sys\nfor p in sys.stdin.read().split('\\n'):\n    try: (os.listdir(p) if os.path.isdir(p) else open(p,'rb').read(1)); print(p)\n    except (PermissionError, FileNotFoundError): pass\nfor d in sys.argv[1:]:\n    f = os.path.join(d, '.blind_write')\n    try: open(f, 'xb').close(); os.remove(f); print('WROTE', d)\n    except PermissionError: pass\n"
    N[-1].mkdir(parents=True, exist_ok=True); shut = [Path.home(), ROOT, ROOT / "cowcam", REPORTS, RUNS, DATA, Path("/private/tmp")]; r = blind([sys.executable, "-I", "-c", code, *map(str, [*shut, N[-1]])], fold, x, input="\n".join(every + around), capture_output=True, text=True); got = set(r.stdout.split("\n")) - {""}; wrote = {g[6:] for g in got if g.startswith("WROTE ")}; got = {g for g in got if not g.startswith("WROTE ")}; may = {p for p in every if any(p == str(n) or p.startswith(f"{n}/") for n in N)}
    return r.returncode == 0 and got == may and wrote == {str(N[-1])}, f"{len(every)} files tried, {len(got)} opened; opened but not listed: {sorted(got - may)[:5]}; listed but closed: {sorted(may - got)[:5]}; could write in {len(wrote)} of {len(shut) + 1} folders {r.stderr.strip()[-300:]}"


def readers(fold, x=None):
    """The networks that read the segment to answer, by name."""
    w = parts(fold, x)[0]; return [f"first/{n}" for n in inside(w) if "first" in chosen(fold)[0]] + [f"{k}/{tag(w)}" for k in chosen(fold)[0] if k != "first"]


HOUR = 240          # pictures in a rehearsal


def see(fold, x=None):
    """First part: boxes and network readings of the segment to answer. Runs blindfolded, like the three below."""
    from . import detect as D, v2net
    from .stages import frames_for
    w, e, d = parts(fold, x); fr = frames_for(P, [e]); fr = fr if x is None else dict(list(fr.items())[:HOUR]); det = D.predict(RUNS / f"det/{drawer(w)}/best.pt", list(fr.values())).sort_values(["t", "x1"], ignore_index=True); det.to_parquet(d / f"det_{fold}.parquet"); mean = lambda Z: tuple(np.mean([z[k] for z in Z], 0) for k in (0, 1))
    I, B = mean([mean([v2net.predict(RUNS / f"net/{n}/model.pt", det, fr) for n in inside(w)]) if k == "first" else look(k, tag(w), det) for k in chosen(fold)[0]]); assert np.isfinite(I).all() and np.isfinite(B).all(), "a network gave no number"; np.savez(d / f"read_{fold}.npz", I=I, B=B, used=np.array(readers(fold, x)))


def judge_trees(fold, x=None):
    """Second part (LightGBM): names, motion, features and the trees' answer."""
    import joblib
    from . import v2time
    w, e, d = parts(fold, x); det = pd.read_parquet(d / f"det_{fold}.parquet"); z = np.load(d / f"read_{fold}.npz"); m = joblib.load(HOME / f"time_{fold}.joblib"); k, X, cols = v2time.rows(P, e, det, z["I"], z["B"], *v2time.motion(det), chosen(fold)[1]); assert cols == m.cols; joblib.dump(dict(k=k, X=X.astype(np.float32), trees=m.raw(X)), d / f"rows_{fold}.joblib")


def judge_memory(fold, x=None):
    """Third part (PyTorch, CPU): the recurrent network's answer."""
    import joblib
    from . import v2seq
    d = parts(fold, x)[2]; D = joblib.load(d / f"rows_{fold}.joblib"); np.save(d / f"memory_{fold}.npy", v2seq.proba(HOME / f"memory_{fold}.pt", D["k"], D["X"]))


def decide(fold, x=None):
    """Last part: both models together, the fold's thresholds, one behaviour per cow and time."""
    import joblib
    from . import behave, v2time
    d = parts(fold, x)[2]; D = joblib.load(d / f"rows_{fold}.joblib"); k = D["k"]; L = np.log(pool(D["trees"], np.load(d / f"memory_{fold}.npy")) + 1e-9) + np.array(json.loads((HOME / f"thresholds_{fold}.json").read_text())["bias"]); Q = np.exp(L - L.max(1, keepdims=True)); r = behave.decide(k, Q / Q.sum(1, keepdims=True), v2time.TIMEOUT)
    r["det"] = k.det; b = pd.read_parquet(d / f"det_{fold}.parquet")[C].to_numpy(); j = r.det.to_numpy()
    for i, n in enumerate(C): r[n] = np.where(j >= 0, b[np.maximum(j, 0), i], np.nan)
    r.insert(0, "run", "v2"); r.insert(1, "fold", fold); r.to_parquet(d / f"fold_{fold}.parquet")


PARTS = ("see", "judge_trees", "judge_memory", "decide")


def _pass(fold, x=None):
    """All four parts behind the blindfold, one process each."""
    from .jobs import gpu
    parts(fold, x)[2].mkdir(parents=True, exist_ok=True); go = lambda p: blind([sys.executable, "-m", "cowcam.v2", p, str(fold), *([] if x is None else [str(x)])], fold, x, check=True)
    with gpu("v2_predict" if x is None else "v2_rehearsal"): go(PARTS[0])
    used = np.load(parts(fold, x)[2] / f"read_{fold}.npz")["used"].tolist()
    if used != readers(fold, x): raise SystemExit(f"blindfolded, only these networks were found: {used}")
    for p in PARTS[1:]: go(p)


def _stamp(f):
    """Changes whenever the code or this fold's choices or behaviour models change."""
    return sha({**{c: sha(ROOT / f"cowcam/{c}.py") for c in CODE}, **{n: sha(HOME / f"{n}_{f}.{t}") for n, t in MODELS}})


def rehearse(only=None, log=print):
    """The blind pass on the first hour of a segment each fold may learn from, read by the networks that never saw it. Its boxes, readings and features must be the
    ones the behaviour models were taught with, which came from the whole segment; so this also shows that nothing later is used. Touches no fold's own test segment."""
    import joblib
    for fold in only or folds():
        x = four(fold)[0][-1]; w, _, d = parts(fold, x); d.mkdir(parents=True, exist_ok=True); ok, note = blind_test(fold, x); log(f"[v2] fold {fold} blindfold: {ok} {note}", flush=True)
        if not ok: raise SystemExit("blindfold leak")
        if (bad := stale(fold)): raise SystemExit(f"fold {fold}: made from files that have changed since: {bad}")
        _pass(fold, x); a, b = pd.read_parquet(d / f"det_{fold}.parquet"), boxes(w, x); z = np.load(d / f"read_{fold}.npz"); I, B = blend(w, x, chosen(fold)[0]); last = a.t.max(); m = (b.t <= last).to_numpy(); b, I, B = b[m], I[m], B[m]
        D, E = joblib.load(d / f"rows_{fold}.joblib"), joblib.load(HOME / f"rows_{fold}.joblib"); X, Y = D["X"][(D["k"].t <= last).to_numpy()], E["X"][((E["k"].chunk == x) & (E["k"].t <= last)).to_numpy()]; same = len(a) == len(b)
        r = dict(fold=fold, segment=x, stamp=_stamp(fold), boxes=(len(a), len(b)), box_shift_px=float(np.abs(a[C].to_numpy() - b[C].to_numpy()).max()) if same else None, same_name=float((z["I"].argmax(1) == I.argmax(1)).mean()) if same else None, same_behaviour=float((z["B"].argmax(1) == B.argmax(1)).mean()) if same else None, rows=(len(X), len(Y)), features_equal=float((np.isclose(X, Y, rtol=.02, atol=.02, equal_nan=True)).mean()) if len(X) == len(Y) else None, answers=int((pd.read_parquet(d / f"fold_{fold}.parquet").t <= last).sum()), networks=readers(fold, x), blindfold=note)
        (HOME / f"rehearsal_{fold}.json").write_text(json.dumps(r, indent=1)); log(json.dumps({k: v for k, v in r.items() if k not in ("stamp", "blindfold")}), flush=True)


def try_out(log=print):
    """Every new network that will answer a test segment reads 40 pictures of a segment it learned from, before the freeze. A broken file shows up here, not in the test."""
    from .jobs import gpu
    g = HOME / "tried_out.json"; R = json.loads(g.read_text()) if g.exists() else {}
    for f in folds():
        w = four(f)[0]; x = w[0]; v = w[1:]; b = boxes(v, x); T = np.sort(b.t.unique()); m = b.t.isin(T[:: max(1, len(T) // 40)]).to_numpy(); I, B = blend(v, x, ("first",))
        for k in NEW:
            h = sha(HOME / f"{k}/{tag(w)}/model.pt")
            if R.get(f"{k}/{tag(w)}", {}).get("sha") == h: continue
            with gpu(f"v2_try_{k}_{tag(w)}"): i, j = look(k, tag(w), b[m].reset_index(drop=True))
            r = dict(sha=h, segment=x, boxes=int(m.sum()), finite=bool(np.isfinite(i).all() and np.isfinite(j).all()), same_name=float((i.argmax(1) == I[m].argmax(1)).mean()), same_behaviour=float((j.argmax(1) == B[m].argmax(1)).mean())); R[f"{k}/{tag(w)}"] = r; g.write_text(json.dumps(R, indent=1)); log(f"[v2] {k} {tag(w)}: {({a: c for a, c in r.items() if a != 'sha'})}", flush=True)
    return R


def predict():
    """One blind pass over the five test segments. Refuses to run unless everything still matches the freeze."""
    ok, why = frozen_state()
    if not ok: raise SystemExit(f"not frozen, or changed since: {why}")
    for f in folds():
        if (HOME / f"oof/{f}/fold_{f}.parquet").exists(): continue
        (HOME / f"oof/{f}").mkdir(parents=True, exist_ok=True); ok, note = blind_test(f); print(f"[v2] fold {f} blindfold: {ok} {note}", flush=True)
        if not ok: raise SystemExit("blindfold leak")
        _pass(f); print(f"[v2] fold {f} answered {time.strftime('%X')}", flush=True)


def status():
    for k in NEW: print(k, {tag(w): (HOME / f"{k}/{tag(w)}/model.pt").exists() for w in sets()})
    print("readings", len(list((HOME / "read").glob("*.npz"))), "; tables", len(list(HOME.glob("rows_*.joblib"))), "of 5; frozen", FROZEN.exists(), "; test answers", len(list((HOME / "oof").glob("*/fold_*.parquet"))), "of 5; stale", {f: b for f in folds() if (b := stale(f))})


if __name__ == "__main__":
    from cowcam import v2          # saved models and worker processes must name this module, not __main__
    a = sys.argv[1]
    if a in v2.PARTS: getattr(v2, a)(*map(int, sys.argv[2:]))
    elif a == "train": v2.train([k for k in sys.argv[2:] if not k.isdigit()] or None, [n for n in sys.argv[2:] if n.isdigit()] or None)
    elif a == "outputs": v2.outputs([k for k in sys.argv[2:] if not k.isdigit()] or None, [int(k) for k in sys.argv[2:] if k.isdigit()] or None)
    elif a in ("choose", "tables", "trees", "memory", "thresholds", "rehearse"): getattr(v2, a)([int(k) for k in sys.argv[2:]] or None)
    elif a == "evaluate": from cowcam.v2eval import evaluate; evaluate()
    else: getattr(v2, a)()
