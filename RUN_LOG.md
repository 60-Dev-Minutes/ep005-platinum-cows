# Run log

Machine time and human time are tracked separately. Agent wall-clock times are local (NZDT).
Accelerator time is logged automatically in `runs/gpu_ledger.jsonl` (`python -m cowcam status` sums it).

## Human time (Martin fills this in; nothing here is estimated by the agent)

| Date | Activity (planning, prompting, intervening, testing) | Minutes |
|---|---|---|
| 2026-12-22 | | |
| **Total (cap 60)** | | |

Cost of the run: not recorded by the agent. Fill in if known. Compute used local hardware only; no paid services.

## Machine log

**2026-12-22 09:22.** Workspace held only the brief. Machine: Apple M4 Max, 14 cores, 36 GB RAM, MPS available, no CUDA.
About 94 GB free disk, with a 20 GB floor kept free. Project-local Python 3.12 via uv; versions pinned in `requirements.lock`.
Git remote `60-Dev-Minutes/ep005-platinum-cows` is **public**, so only code and aggregate results are committed.

**09:24 Evidence.** Authors' code pinned at `ccb44ba`, dataset at `3106670`. The zips store files uncompressed, so only the
needed members were range-fetched and CRC-checked: labels, authors' predictions, UWB + head direction for 25 July,
camera 1 (5,040 frames), and the camera-1 dense pilot (10,801 frames). Total transfer **12.9 GB** of a 60 GB budget.
Not fetched: other cameras' imagery, the gallery, crops, vision weights, other days, ankle data.

**09:29 Paper reproduction.** The authors' own scorers on their own outputs:
- RGBs (published predictions): **0.554**, identical to Table 3 in every class.
- UWB+HD retrained with the authors' code: **0.758** under scikit-learn 1.10, **0.737** under their 1.3.2.
  The authors' saved forests also give **0.737**. The 0.021 gap is a library-version effect, almost all in walking
  (0.211 against 0.074). The published reference is therefore verified, and the stronger 0.758 is reported alongside it.
- My reimplementation of UWB+HD on the paired grid reproduces both numbers (0.7367 and 0.7577 on 46,821 rows).

**09:30 Audit.** 5,040 frames at exactly 15 s, 02:57:26 to 23:57:11 CDT, every frame in one segment, file clock equals
farm clock, no duplicate frames. UWB lands on every frame time; walking-versus-standing UWB motion peaks at zero lag.
Camera 1 has a box for 70% of eligible cow-times, but only for **50% of lying cows**: lying cows in the far stalls are
hidden. A camera that stayed silent off-screen could reach at most 0.928 mean F1, and only 0.666 for lying. 90% of
hidden cow-times are lying (fold 1 training data), so inference while a cow is out of view matters.

**09:35 Decision: camera 1.** It is the lowest-numbered camera with both the annotated day and the pilot. Fixed for the whole run.

**09:43 Incident.** A watcher command failed to see the first detector job and started a second copy in the same
folder. Both were killed and the run was restarted clean. All GPU jobs now take an exclusive lock.

**10:00 Detector, fold 1.** Recall at confidence 0.25 is 99.3% on its own training segment but **90.5%** on validation.
Decision: cross-fit the detectors as well as the crop networks, so the temporal model learns from realistic misses.

**10:05 Dense pilot.** Degraded with the same budget profile. Its clock matches the 15 s frames at zero offset.

**10:10 Throughput.** The crop network trains at 93 img/s (about 23 min per network). The full plan needs 15
detectors and 15 networks, which would take about 9 accelerator-hours, so the recipe is being made cheaper before it is frozen.

**10:25 Recipe fixed before any other fold trained.** Detector: YOLO11s, 960 px, 12 epochs, every second frame.
Crop network: ConvNeXt-T, 224 px, 80k samples (down from 128k for time; the 128k fold 1 network is kept only as
exploration). Benchmarks on MPS: ConvNeXt-T 97 img/s, EfficientNet-B2 200, ResNet-50 173. ConvNeXt-T was kept for quality.
Fold 1 validation, exploration network: identity 93.5% for standing cows, 63% for lying cows. Single-frame behaviour
macro F1 on matched visible cows is 0.715 (walking 0.31). A lighting-swap check of the temporal model inside segment 4
gives about 0.60 end to end. That is a development estimate, not a result.

**10:32 Place prior rejected.** Each cow's favourite places, learned from training labels, lowered identity F1 on
fold 1 validation at every weight (0.824 to 0.734). Weight fixed at 0. A stickier tracklet setting was added to the grid.

**11:57 Fold 1 development (train 1-3, validation 4 only).** The validation selection reaches 0.656 with one network.
Temporal LightGBM adds about 0.024 over single frames; inference for unseen cows adds about 0.05.
Errors: feeding head-up versus head-down (about 680 confusions), licking (97 cow-times), hidden standing cows inferred as lying.
Walking is 0.44 (collar: 0.07).
**12:10 Ensemble option added.** Averaging the fold's full network with its three cross-fit pair networks (all trained only
on the fold's training segments) raises fold 1 validation to 0.676. It becomes a selection option (single or four-network
average), chosen per fold on validation like everything else. Lighter class weighting scored best, so the candidate set is
now powers 0.15 / 0.3 / 0.5, a 31-leaf variant and a no-history variant. Differences of about 0.01 are noise at this sample size.
**Bug avoided.** PyTorch and LightGBM crash when loaded in one process on macOS (duplicate OpenMP). Vision and
temporal stages always run in separate processes.

**14:42 Paused at Martin's request** (he needs to move; battery at 6% and falling on an underpowered charger).
Folds 1-2 complete; fold 3 cross-fit pair [4,5] was about 80% through its crop network. Processes suspended (SIGSTOP), not killed.
`scripts/finish.sh` is waiting to run test, freeze, blind predict, evaluate, report and extras once training ends.
No test segment has been scored. Logged accelerator time so far: about 2.4 h under the GPU lock, plus about 3 h for
folds 2-3 in progress (the ledger records a fold when it completes).
