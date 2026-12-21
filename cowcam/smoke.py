"""Steps of the synthetic CPU run. Separate processes because PyTorch and LightGBM must not share one on macOS."""
import json, sys, time
from .common import REPORTS, RUNS, SYNTHETIC

CFG = dict(backbone="resnet10t", pretrained=False, epochs=1, per_epoch=1600, batch=32, res=96, lr=2e-3)

if __name__ == "__main__":
    assert SYNTHETIC, "smoke only runs in a synthetic home"
    step = sys.argv[1] if len(sys.argv) > 1 else "vision"; t = time.time()
    if step == "vision":
        from . import crops, degrade, stages, truth
        degrade.build("budget1080"); crops.store(truth.build_index()); stages.dev_fold(1, cfg=CFG)
    elif step == "select":
        from . import final
        s = final.select(1, assoc_grid=final.ASSOC[:2], models={"lgbm_p5": dict(power=.5, rounds=40, seeds=(0,))}); print("selected", s["chosen"]["model"])
    else:
        from .__main__ import predict
        from . import demo, evaluate
        predict(); v = evaluate.evaluate(); assert v["tier"] == "None" and v["platinum"] == "unverified", v
        demo.export(); d = json.loads((demo.OUT / "data.json").read_text()); assert d["synthetic"] and d["score"] is None; print("synthetic run finished; tier refused:", v["blockers"])
    print(f"[smoke] {step} {time.time()-t:.0f}s")
