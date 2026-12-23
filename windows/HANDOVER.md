# For a Claude Code session on this PC

Only needed if the owner opens this folder in Claude Code here. Otherwise `START_HERE.txt` is enough.

**What this is.** The second, exploratory attempt of the project in `README.md` and `EP005_Platinum_Cow_Camera_Codex_Prompt.md`. The first run's result, Silver, is final and
official. The owner moved the remaining training here on 23 December 2026 because it was slowing down the Mac.

**What to do.** `1_setup.bat`, then `2_train.bat` (the same as `.venv\Scripts\python.exe windows\run.py`). The plan is the list `PLAN` in `windows/run.py`; every step skips what
exists. When it is finished, `ep005-results.zip` goes back to the Mac.

**What not to do.**
- Don't run `rehearse`, `freeze`, `predict` or `evaluate`. The final test needs the blindfold in `cowcam/v2.py`, which only works on macOS, and it runs once.
- Don't look at how anything scores on a fold's own test segment. Don't change recipes, settings or choices after seeing results. Fixing a crash is fine; write down what changed.
- Don't edit the first run's files: `common, degrade, score, crops, cropnet, detect, associate, temporal, behave, final, stages, truth, wearable, sandbox` in `cowcam/`, and `configs/official_split_s2.json`.
- No cloud, no uploads, no publishing. Footage, labels and weights stay on this PC and the Mac.
- PyTorch and LightGBM never run in one process.

**How each network depends on another.** `days` for some segments learns from labels corrected by `vit` for the same segments, so `vit` comes first. `plain` is a control for the
article: `days` without the unlabelled footage, fold 1 only, never part of the system.

**If the card runs out of memory,** close other programs that use it. Don't lower the batch size without noting it, because that changes the recipe.
