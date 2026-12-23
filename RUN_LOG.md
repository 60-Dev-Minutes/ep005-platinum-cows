# Run log

Machine time and human time are tracked separately. Agent wall-clock times are local (NZDT).
Accelerator time is logged automatically in `runs/gpu_ledger.jsonl` (`python -m cowcam status` sums it).

## Human time (from the project owner; nothing here is estimated by the agent)

| Date | Activity (planning, prompting, intervening, testing) | Minutes |
|---|---|---|
| 2026-12-22 | All involvement up to about 22:00, as reported by the project owner in chat | about 20 |
| **Total (cap 60)** | reported so far | about 20 |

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

**14:42 Paused at the project owner's request** (they needed to move; battery at 6% and falling on an underpowered charger).
Folds 1-2 complete; fold 3 cross-fit pair [4,5] was about 80% through its crop network. Processes suspended (SIGSTOP), not killed.
`scripts/finish.sh` is waiting to run test, freeze, blind predict, evaluate, report and extras once training ends.
No test segment has been scored. Logged accelerator time so far: about 2.4 h under the GPU lock, plus about 3 h for
folds 2-3 in progress (the ledger records a fold when it completes).

**17:45 Resumed** after about 3 hours. The suspended network's clock kept running, so the GPU ledger overstates by 3.05 h.
`status` and the reports now subtract it.

**20:32 Training finished. 20:36 to 20:56 selection** on validation segments, automated and identical in every fold.
**20:58 Frozen. 21:00 first test prediction. 21:09 scored: Silver.** All 16 cows 0.6957 (95% interval 0.674 to 0.713). Same ten cows:
camera 0.7007, collar 0.7367, difference -0.0360 (-0.055 to -0.017). Coverage 100%, of which a third inferred.

**21:30 to 22:50 Audit of the whole run**, at the project owner's request. Nothing in it changed the frozen result.
- Scores recomputed from the raw labels without this codebase: identical in every figure. Selection, freeze and test happened in that order.
- Missing from the report and now added: trivial baselines, calibration, per-fold reproduction, speed, largest error source, next
  experiment, and what the evidence can replace.
- `configs/frozen.json` had never been committed. It is now, with fingerprints of the inputs in `configs/data_digest.json`.
- Two early descriptions of the errors were wrong. Hidden lying cows do not cap the score (lying is 0.947). Walking, licking and
  drinking cost the most; against the collar it is licking.

**Second attempt, development only.** Validation hours; nothing below was run on a test segment.
- *Idea:* a few seconds of history before each decision, from the dataset's full-day 1 Hz archive of the same camera (12.8 GB).
  Motion separates walking from standing with AUC 0.91, against 0.83 for a single frame.
- *Result:* 0.695 to 0.704 over five folds and two seeds. Walking rises 0.42 to 0.50, licking falls 0.52 to 0.48, fold 4 gets worse.
  Real but small. Averaging identity over the same seconds added nothing.
- *Idea:* train on other days. Three were fetched at one frame a minute (3.0 GB; 28.8 GB in total). The network's own labels are right
  92% of the time on the 63% of cows it is surest about; pooling along tracks made them worse (88%). Not trained. This is the
  recommended next experiment, to be frozen separately.

**Video.** `cowcam/promo.py` renders a 56-second before-and-now film in two cuts. The half hour and the freeze-frame are picked by
rule; the first freeze-frame rule was dropped because it selected for mistakes. The footage cut stays local (CC BY-NC-SA).

**22:55 to 00:11 Last checks finished** (23 December), with no failures. All use the frozen models; none can change the level.
- *Worse pictures, no retraining:* 720p 0.681, 480p 0.641, 360p 0.585, heavier compression 0.681, soft focus 0.568, sensor noise 0.669,
  low light 0.636, dirty lens 0.501. Each was rescored from the raw labels without this codebase: identical.
- *Dense pilot,* fold 4, 12:00 to 13:12, 31 walking bouts: 0.616 with 15 s inputs, 0.636 with 1 s history (walking 0.444 to 0.561).
  No cow licked in that window, so licking counts as zero in both averages. A direction, not a result.
- *Speed:* 50 ms a frame at the median on the M4 Max. The first attempt crashed on a frame with no cows in it; fixed.
- `scripts/finish.sh` waited on any process that mentioned the training command, including a shell. It now matches the process itself.

**00:12 to 00:35 Comparisons the brief asks for that had not been run.** Validation hours, frozen files untouched, 8 minutes of GPU.
- *Naming cows:* the trained head names 84.3% of sightings, a gallery of example views 83.6%, both together 83.9%. Head kept.
- *Generic image features with a light classifier:* 24% of cows named against 83%; behaviour 0.575 against 0.725.
- *Memory over time:* single frames 0.668, transition model 0.669, a small recurrent network 0.664. The trees first looked far better
  at 0.701, but their settings had been picked on these same hours. With one setting for all folds they score 0.676 to 0.686.
- *Frame rate:* one frame every one or two seconds before a decision adds 0.006 to 0.009. One every four seconds adds nothing.
- *Data pictures* are in `docs/AUDIT.md`, the full list of ideas in `docs/EXPERIMENTS.md`, picture quality in `reports/picture_quality.json`.
- *Still not done:* retraining on degraded pictures, and the optional multi-day replay.
- Correction: the low-light setting leaves about a quarter of the brightness, not a third as first written.

### 23 December: second attempt (exploratory, stopped before its test)

The project owner approved training on the unlabelled days, knowing it would be a separate second attempt and that Silver stays the
official result. Its rules are in `PROTOCOL.md`. Everything here used hours that are not the fold's own test hours.

**08:30 to 10:25 Choosing the design.** Every idea is in `docs/EXPERIMENTS.md`. Kept: every labelled second, motion, unlabelled days,
a small vision transformer, two looks per box, freer naming, and a small recurrent network beside the trees. Dropped: averaging several
crops or several seconds, remembering vanished boxes, looking at the other cows, softer labels, nine changes to the trees, carrying the
last answer forward.
- *Data:* nine more unlabelled days at one frame every three minutes (3.1 GB; 32.1 GB in total). The camera did not move on any of the
  twelve days.
- *Where the score is lost:* perfect answers for cows in view would lift 0.698 to 0.939; for cows out of view, only to 0.761.
- *Machine:* too many tests at once drove the laptop into swap at one point. They were stopped and rerun two at a time.

**10:25 Final training starts.** The transformer trained on twelve days instead of three, and for longer, names 85.5% of sightings on
segment 4, against 80.8% for the trial version and 83.3% for the first run's four networks together.
- *Blindfold turned round.* It used to hide a list of files. That list missed two that hold labels: the second attempt's training
  tables, and a diagnostic written after the first run's test. No test has read either. Now nothing under `data/` or `runs/` opens
  except what a fold needs. Trying all 158,045 files opened exactly the 27,371 listed.
- *Rehearsal* of the blind pass on a segment the fold may learn from: same boxes, names and features as the training side.
- *Second round of self-training:* the ConvNeXt learns the unlabelled days from labels corrected by the transformer of the same segments.

**12:04 Paused at the project owner's request: the battery was at 7%.** The laptop was on a 65 W charger, and training draws more than that. One
network was stopped a third of the way through and started again later; its 16 minutes stay on the GPU ledger.

**13:00 to 15:43 Could a large vision model label the twelve unlabelled days?** The project owner's idea. Claude Opus 5.6 was tested blind
against people's labels on fold 1's non-test hours. It read those pictures as a cloud service, not on the laptop.
- *One picture per cow, 303 cows:* its labels added nothing to our networks. Part of that was our mistake: the guide marked an orange
  tub as the far mineral block. The paper's pen map puts the block outside the pen, past the end of the feed barrier.
- *Five moments per cow, 168 other cows, corrected guide, pass mark written down first (+0.03 AUC):* near trough +0.066, far trough
  +0.029, mineral corner +0.033.
- *Scored too early once:* the labeller for the far places had not handed in yet. It then changed nine labels, still blind, and the
  mineral corner went from +0.012 to +0.033. The final answers count, but it is a narrow pass.
- *The job:* 750 unsure cows at the mineral corner, with 41 people-labelled ones hidden among them. Of the hidden cows it found 81% of
  the licking ones, with 24% false alarms. Eight of the 750 boxes held no cow (people, machines, empty posts).
- *A fault found by rehearsing:* with the home folder closed, the detector library stopped at the project's Git folder. The test pass
  would have failed. It may now read the current commit's name and nothing else there, and can write only into its own results folder.

**15:12 to 18:14 First networks finished, two answers.** Four networks of each new kind for fold 1, and one more transformer.
- *Labels by the vision model: out.* The rule, written before training, asked for better single pictures and a better whole system.
  Single pictures improved: average precision for licking 0.829 to 0.852 (95% interval of the gain -0.006 to +0.070). The whole system
  got worse in all nine paired runs, 0.701 to 0.680 on average. With only the first run's networks beside it, 0.704 to 0.685 (-0.035 to
  +0.000). Most of the loss is licking (0.43 to 0.33) and drinking (0.67 to 0.63).
- *The new ConvNeXt: promising.* Averaged with the first run's networks it scores 0.704 on fold 1's practice hours, against 0.674
  without it, and higher on all four segments. The transformer added almost nothing. Both learned from the unlabelled days, so this
  does not show that unlabelled footage helps. A control without it was planned and not trained.
- *Tried and dropped:* letting pictures of a cow that has not moved count less towards her name. Long mix-ups are nearly all cows lying
  still, but naming went from 0.785 to 0.787 at best over five folds.

**18:12 Training moved off the laptop at the project owner's request: it used too much of the machine.** The rest was packed for a
Windows PC (`windows/`). Code changes for that: a file lock Windows has, half precision with loss scaling on NVIDIA cards, and saves
that are all or nothing. On the laptop the same boxes give bit-identical readings before and after.

**20:20 Stopped for good. The project owner chose to skip the remaining training.** The second attempt ends with 13 networks trained and
25 not, no freeze, no test and no score. It used 6.4 GPU-hours, which makes 17.0 for the whole project. **Silver stands.**

**20:50 A second look at the parameter search, while writing it up.** Practice hours only. It changes no result (`scripts/parameter_search.py`).
- *Correction:* each fold tried 96 behaviour settings. This repository said 128.
- *Two ideas did not hold up over five folds.* The four-network average added 0.021 on fold 1, where it was designed, and nothing overall (0.683 both ways).
  The 50 history features in the trees added 0.001. The other 49 do the work: single frames 0.664, trees without history 0.681.
- *The naming filter mostly keeps names steady.* Naming F1 goes from 0.828 to 0.837; name changes fall from 1,667 to 911.
- *The naming grid was slightly too narrow.* All five folds picked the highest value on offer for three settings. Reaching further gives
  0.842 against 0.837.
