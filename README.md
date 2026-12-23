# EP005: can a NZ$50 camera replace a smart cow collar?

A **simulation** on public research footage: one fixed camera above a dairy pen, degraded to a budget 1080p
profile, against neck-mounted UWB location and head-direction sensors. It answers *which cow did what, and when*,
scored against human labels.
The dataset is [MmCows](https://huggingface.co/datasets/neis-lab/mmcows) (CC BY-NC-SA 4.0): one barn in Wisconsin,
25 July 2023, 16 cows. NZ$50 is a price hypothesis for the camera only. No real budget camera was tested.

**Level reached: Silver.** That result is final. A second attempt with more footage was started and stopped before its final test, so it has no
score ([what it tried](docs/EXPERIMENTS.md)).

One page: [`docs/SUMMARY.md`](docs/SUMMARY.md). Full results: [`reports/VERDICT.md`](reports/VERDICT.md). What the data looks like:
[`docs/AUDIT.md`](docs/AUDIT.md). Everything tried: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md). Rules: [`PROTOCOL.md`](PROTOCOL.md). Log: [`RUN_LOG.md`](RUN_LOG.md).
Licences: [`SOURCES.md`](SOURCES.md). Episode material: [`docs/EPISODE.md`](docs/EPISODE.md).

## Quick start (macOS, Apple Silicon; CPU works but is slow)

```bash
python3 -m venv .bootstrap && .bootstrap/bin/pip install uv
.bootstrap/bin/uv venv --python 3.12 .venv && .bootstrap/bin/uv pip install --python .venv/bin/python -r requirements.lock
.venv/bin/python -m cowcam doctor      # machine, accelerator, label-blind sandbox
.venv/bin/python -m cowcam smoke       # synthetic world through the real pipeline on CPU, about 2 min
.venv/bin/python -m cowcam all         # fetch (~13 GB), audit, test, train, freeze, blind predict, evaluate, report
.venv/bin/python -m cowcam status      # what is finished; `resume` continues where it stopped
.venv/bin/python -m cowcam demo        # local replay at http://127.0.0.1:8765 (no network exposure)
.venv/bin/python -m cowcam demo --synthetic --port 8766   # licence-safe demo with drawn shapes
```

| Command | Does |
|---|---|
| `doctor` | records OS, chip, RAM, disk, torch, MPS/CUDA; checks that the sandbox hides labels |
| `fetch` | pinned, resumable range download, checked per file by CRC32, then against the fingerprints in `configs/data_digest.json`; builds budget frames |
| `audit` | clocks, cadence, segments, duplicates, boxes, sensor alignment, visibility ceilings |
| `test` | scorer fixtures, time and split rules, causality, medal refusal (`pytest`) |
| `train` | detector and crop network per fold plus cross-fitted pairs; automated validation selection |
| `freeze` | hashes code, recipe and selections in `configs/frozen.json`; prediction refuses to run without it |
| `predict` | test inference in a macOS sandbox that cannot read labels, sensors, native frames or other cameras |
| `evaluate` / `report` | opens the truth, writes `reports/` and `docs/SUMMARY.md` (no GPU needed) |
| `extras` | after the verdict: full-resolution control, diagnostics, picture stress tests, pilot, demo reel, episode outline |

Outside the main command:
- `python scripts/independent_score.py` recomputes the headline scores without any `cowcam` code.
- `python scripts/parameter_search.py` collects every setting each fold tried and what each part was worth. It needs the trained networks, not a GPU.
- `python scripts/how_much_data.py footage` measures how much labelled footage Silver needs. After `all`, run `python -m cowcam.burst`
  (another 12.8 GB) and `python -m cowcam.v2 outputs first` before it.
- `python -m cowcam.promo` renders the before-and-now video: a local cut with research footage and a shareable cut with drawn cows.
- `python -m cowcam.v2 status` shows the unfinished second attempt (`cowcam/v2*.py`). Its rules are in [`PROTOCOL.md`](PROTOCOL.md).

Retraining on another machine gives similar models, not identical ones: GPU training here is not deterministic. The hashes in
`configs/frozen.json` therefore identify the code, recipe and selections of this run. They cannot confirm retrained weights.

Large data, frames, labels, weights and the replay export stay under `data/`, `runs/` and `reports/local/`, all git-ignored.
