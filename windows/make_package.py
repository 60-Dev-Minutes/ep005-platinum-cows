"""Mac side: puts code, practice footage, labels and unfinished models into one zip for the other computer. No sensor data, no first-run test answers, no private notes."""
from __future__ import annotations
import json, os, sys, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; TOP = ("1_setup.bat", "2_train.bat", "START_HERE.txt")
CODE = ["cowcam/*.py", "configs/*.json", "scripts/*.py", "tests/*.py", "docs/*.md", "reports/*.json", "windows/*.py", "windows/*.md", "windows/requirements.txt", "*.md", "requirements.lock", "pytest.ini"]
DATA = ["data/frames/budget1080/*.jpg", "data/frames/burst1080/*.jpg", "data/frames/days1080/*.jpg", "data/truth_grid.parquet", "data/boxes_raw.parquet", "data/crops/seconds.parquet"]
MODELS = ["runs/det/*/best.pt", "runs/det/*/boxes_budget1080_*.parquet", "runs/net/*/model.pt", "runs/net/*/pred_budget1080_*.npz", "runs/burst/motion_*.npz", "runs/selftrain/*_every180*", "runs/v2/vit/*/*", "runs/v2/days/*/*", "runs/v2/boxes/*", "runs/v2/motion/*", "runs/v2/read/*"]
HUBS = ("models--timm--convnext_tiny.in12k_ft_in1k", "models--timm--vit_small_patch14_reg4_dinov2.lvd142m")
SETTINGS = dict(settings_version="0.0.8", datasets_dir="data", weights_dir=".cache/weights", runs_dir="runs", uuid="0" * 64, sync=False, api_key="", openai_api_key="", clearml=False, comet=False, dvc=False, mlflow=False, raytune=False, tensorboard=False, wandb=False, vscode_msg=False, openvino_msg=False)          # the detector library: sends nothing


def files():
    """{name in the package: file here}"""
    F = {p.relative_to(ROOT).as_posix(): p for g in CODE + DATA + MODELS for p in sorted(ROOT.glob(g)) if p.is_file() and not p.name.startswith(".") and not (p.parent.name == "days1080" and int(p.stem) % 180)}          # only every third minute is used
    for h in HUBS: b = ROOT / ".cache/hf/hub" / h; F |= {p.relative_to(ROOT).as_posix(): p.resolve() for g in ("refs/*", "snapshots/*/*") for p in b.glob(g)}          # links become real files: Windows has none
    return F


def main(out, uv):
    F = files(); part = Path(out).with_suffix(".part"); n = lambda g: sum(k.startswith(g) for k in F); assert n("runs/v2/vit/") >= 10 and n("runs/v2/days/") >= 8 and n("data/frames/burst1080/") > 20000 and n("data/frames/days1080/") > 5000 and n("data/frames/budget1080/") > 5000 and n(".cache/hf") >= 4, "something is missing"
    assert not any("sensor" in k or "/oof/" in k or "local" in k or "eyes/" in k for k in F), "this must not leave the Mac"
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED, allowZip64=True, strict_timestamps=False) as z:
        for t in TOP: z.write(ROOT / "windows" / t, t, zipfile.ZIP_DEFLATED)
        z.write(uv, "windows/uv.exe"); z.writestr("windows/package.json", json.dumps(dict(made=time.strftime("%Y-%m-%d %H:%M"), runs=[k for k in F if k.startswith("runs/")]))); z.writestr(".cache/ultralytics/Ultralytics/settings.json", json.dumps(SETTINGS, indent=1))
        for k, p in F.items(): z.write(p, k, zipfile.ZIP_DEFLATED if p.suffix in (".py", ".json", ".md", ".txt") else zipfile.ZIP_STORED)
    os.replace(part, out); print(f"{len(F) + 6} files, {Path(out).stat().st_size / 1e9:.2f} GB: {out}")


if __name__ == "__main__": main(*sys.argv[1:3])
