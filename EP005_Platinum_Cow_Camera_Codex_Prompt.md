# 60 Dev Minutes · EP005 | Can a $50 Camera Replace a Smart Cow Collar?

You are my local Codex engineering and research lead. Treat this entire document as the build prompt. Start executing in the current workspace. Build, train, evaluate, test and demonstrate the experiment. A plan alone is incomplete. Leave me with runnable software, an auditable verdict and material for a compelling episode, including if the camera loses. Work independently, keep decisions reversible and explain material assumptions in the run log.

## Premise

I'm Martin Kambla, a computer vision engineer in New Zealand. In 60 Dev Minutes I cap my own planning, prompting, intervention and testing at 60 minutes. Agent time, unattended downloads and local training can take longer. Track machine time separately. Give me a simple human-time log to fill in. Never invent my time or the cost of the run.

Imagine one fixed security camera overlooking a dairy pen. Can it tell me **which cow did what and for how long**, well enough to rival the behaviour monitoring from neck-mounted research sensors? Can we close the gap by watching how a cow moves through time? I want to reach Platinum. Optimise aggressively on development data. Preserve the scientific value of the result even if the answer is no.

The $50 is a camera-only price hypothesis. Use NZD as the working currency and label it. We have research imagery, no verified $50 hardware. Call the main experiment a simulation everywhere. Measure compute separately. This is one indoor barn with enrolled animals. The experiment cannot establish outdoor NZ performance, disease detection, GPS replacement, virtual fencing, or parity with a named commercial product. No deployment on live animals is required.

## Begin here

1. Read local project instructions, inspect the repository and preserve unrelated changes. Create an isolated project directory if appropriate. Record OS, RAM, CPU, free space, GPU/VRAM, Apple Silicon/MPS or CUDA support and tool versions. Prefer a reproducible Python environment, PyTorch, OpenCV/FFmpeg, Parquet, scikit-learn and a lightweight local viewer. Use the best available backend, with a CPU smoke path. Pin versions and seeds.
2. Write PLAN.md, RUN_LOG.md, a machine-readable experiment config and an idempotent status/resume command. Prioritise a real baseline and a correct scorer ahead of polish. Run small deterministic offline tests while data downloads. Checkpoint every stage. Report completed work and remaining work separately.
3. Use public downloads and local resources. No paid services, cloud training, external uploads, publication, purchases, or changes to system-wide settings. Keep all excluded datasets, credentials, model caches and generated large files out of Git. Use project-local dependencies. Inspect external scripts before use.
4. Default to a 60 GB network transfer budget including retries and weights, preserve at least 20 GB free disk plus planned working space, and budget 24 local accelerator-hours initially. These are configurable operational defaults for this run. Estimate throughput after the smoke run and reserve enough compute for all five final folds. Stage or stream archives as appropriate. If a limit blocks progress, finish independent work and provide the exact resume command with estimated additional resources. Never silently download terabytes. Avoid requiring me to babysit jobs.

## Retrieve the evidence

- Paper, especially sections 3, 4.1 and Table 3, plus supplement via proceedings
  https://papers.nips.cc/paper/2024/hash/6d8f3f71b22f9d2e9320d7bdb73acea7-Abstract-Datasets_and_Benchmarks_Track.html
- Authors' code, split definitions, RGB and wearable evaluation scripts
  https://github.com/neis-lab/mmcows
- Dataset card and file manifest
  https://huggingface.co/datasets/neis-lab/mmcows
  https://huggingface.co/datasets/neis-lab/mmcows/tree/main

Pin repository commit and dataset revision. Inspect actual files before assuming paths, schemas or timestamps. Use a resumable Hugging Face client or verified HTTP downloads. Save revision, source URL, bytes, checksum, licence and role per file. Verify against published digests when available, test archive integrity and extract safely. The dataset card lists CC BY-NC-SA 4.0. Keep data and derived media local for research. Record attribution, changes and restrictions in SOURCES.md. Check code, weights and data separately. Flag any permissions needed before monetised reuse. Produce a shareable schematic or synthetic demo without research imagery as an alternative.

Start with the small behaviour label archive if available, then visual_data.zip (~21.2 GB, July 25, four views sampled about every 15 seconds with IDs and boxes) and sensor_data.zip (~18.1 GB). Inspect the annotated date and actual usable hours. The deployment spans about 14 days, but dense human behaviour labels cover only one day. Sixteen cows have visual data, ten have wearables. Confirm T01–T10 mapping and exclude stationary reference tags. Do not confuse vendor predictions with human annotations.

If budget permits, use the July 25 noon–3 pm 1-second subset for the **selected camera only** (~7.5 GB, verify availability). This is a separate temporal pilot. Never represent sparse 15-second imagery as 1 FPS or interpolate it to manufacture observations. Skip the full ~3 TB collection. If the selected view's complete annotated-day 1 Hz archive later becomes affordable, plan a separately frozen replication. No gallery, unrelated cow datasets, pre-cropped images or published task weights in headline training unless provenance and split isolation are demonstrably safe. Published weights are useful for a separate reproduction check.

### Audit before fitting

Build a canonical index keyed by camera, UTC timestamp and cow ID where applicable. Preserve raw timestamps and farm-local time with explicit timezone. Check seconds versus milliseconds, camera clock drift, UWB sync, daylight boundaries, duplicate frames, missing spans, boxes, class IDs and tag mappings. Plot counts, gaps, visibility, pixels per cow and class durations by view, animal and lighting. Inspect training examples with overlaid labels. Document ambiguous, excluded and unlabelled intervals. Use only documented clock corrections or ones inferred on training data and frozen. Never optimise alignment against held-out answers.

Read the scorer code itself. In PROTOCOL.md record exact source paths, commit, split boundaries, view aggregation, how missed IDs, duplicates, occlusion and zero-support classes are handled, sample frequency, time matching, fold aggregation and deviations from the paper. Verify with a tiny hand-computed fixture. If the paper and code disagree, show both interpretations and identify which you ran. Never guess the official metric or label an approximation a reproduction.

## Freeze the challenge before looking at test performance

Seven mutually exclusive behaviours in the paper's order are walking, standing, feeding head up, feeding head down, licking, drinking and lying. Verify the raw encoding. Keep both feeding classes separate. Human labels are the reference for both predictions.

Published temporal-split mean F1 reference points from Table 3

| Tier | Requirement |
|---|---|
| Bronze | One fixed camera exceeds 0.554, the single-view RGB result |
| Silver | One fixed camera exceeds 0.632, the four-view RGB result |
| Gold | One fixed camera exceeds 0.737, the neck location plus head-direction result |
| Platinum | Exceed 0.737 with one fixed simulated budget camera at or below 1920 × 1080 and satisfy the paired comparison below |

Compare unrounded scores using strict greater-than. Show these as published reference thresholds on the dashboard. The paper used 16 cows for RGB and 10 for wearables. A numerical threshold alone cannot establish a head-to-head victory. Report three distinct results.

**A. Paper reproduction.** Reconstruct the official temporal benchmark for RGBs and UWB+HD with authors' code or a verified equivalent. Keep all official settings, including any pooling across views, separate from the fixed-camera experiment. Report per-fold results and differences from Table 3. Use authors' fold-specific weights only when validated. If unverified, label the published numbers as references. Do not imply equivalence across different populations, inputs or metrics.

**B. Episode challenge.** Select one physical view for the entire experiment. Default to the lowest numbered functioning camera with both annotated-day and pilot files. If no pilot exists use the lowest numbered functioning annotated camera. Record the choice before modelling. No view switching, multi-view training, sensor distillation, or other cameras for identification, calibration, tracking or recovery. Use only the fixed view at training and inference for the challenge, plus its training annotations and generic pretrained models. Score end to end on all 16 enrolled animals at the annotated frame times. Report results on the ten tagged cows separately. Use a fixed single-view native control and the frozen budget profile.

**C. Paired comparison.** Use the same ten tagged cows, time folds, eligible human labels and decision instants for both methods. Train the paper's UWB location + head-direction random forest per fold, verifying actual features and preprocessing. No ankle data. Verify the baseline against official code or fold predictions before trusting a win. Flag a failed or materially degraded reproduction and investigate. Report sensor availability and any interpolation or future dependence. Exclude unusable sensor rows from both paired scores under a prespecified missingness rule, publish counts and additionally show full-grid reliability including outages. Do not filter on camera visibility, prediction confidence or correctness. Include a visible-only diagnostic separately.

**Platinum decision for this episode.** Require the budget camera's five-fold mean seven-class macro F1 to exceed 0.737 on both B (all 16) and C (paired ten), and its paired mean to beat the verified UWB+HD mean on C. Require complete folds, frozen configuration, audited alignment and passing leakage tests. These are my episode rules, distinct from the paper. If a requirement is unverified, mark Platinum unverified. Show threshold cleared, paired win and uncertainty as independent fields. If the paired 95% interval crosses zero, describe a numerical lead as inconclusive. If evidence is missing do not award a medal based on a pilot, oracle boxes or an easier subset.

### Split, scoring and leakage rules

- Reproduce the authors' five temporal folds. The paper describes artificial light 03:00–06:00 and 18:00–24:00, natural light 06:00–18:00 local time, five segments per lighting group and 3 train / 1 validation / 1 test segment per group, rotating once through every test segment. Use exact released boundaries and check midnight and gaps. No random neighbouring-frame splits.
- Freeze the candidate family, validation selection algorithm, camera, degradation, seeds and scorer in a hashed protocol. Use only fold-local training and validation for fitting, thresholds, early stopping and selection. Never inspect outer test performance to choose a recipe. Cross-validation reuses segments in other folds, so automate the same selection rule in every fold. Keep any exploratory pilot inside development boundaries or defer it until the main verdict is locked. Write predictions before opening the final scorecard. Label any later test-informed iterations exploratory.
- Reset trackers, temporal buffers and smoothers at split and discontinuity boundaries. Purge overlapping training windows by at least the longest feature horizon. Fit normalisation, identity galleries, spatial zones and transitions only on the fold's training portion. No future frames in headline inference. Use random-access test clips only for post-verdict analysis. Never pass test boxes, IDs, human labels, sensor position, other viewpoints, filenames encoding answers or ground-truth crops to the vision model. Inference must run with the sensor and annotation directories unmounted.
- For B/C construct the evaluation roster from eligible ground truth independently of detections. Emit at most one class per enrolled cow per decision time. Resolve conflicts using a frozen one-to-one association policy. Missing, out-of-view, unknown ID or abstained predictions count as false negatives for the true class. A wrong class gives a false positive and a false negative. Score by predicted identity, never rematch predictions to true IDs for behaviour scoring. Report extra detections, duplicate IDs and identity swaps separately. Track coverage as answered eligible cow-times divided by all eligible cow-times.
- Per class use F1 = 2TP / (2TP + FP + FN). For B/C use zero for zero denominator and flag absent classes. Average equally over seven classes per fold, then equally across five folds. Show class supports, confusion matrix with missing column, pooled scores, fold dispersion and per-cow breakdown. Quantify paired uncertainty by resampling contiguous time blocks with all cows kept together, retaining both predictions and fold structure, recomputing delta over at least 2,000 replicates. Report block size rationale and sensitivity, e.g. 15/30/60 min, plus leave-one-cow-out sensitivity. One day cannot establish generalisation to a new farm.

## How to pursue Platinum

### 1. Find the limiting factor early

On development partitions, measure the fraction of each behaviour observable from the chosen view, using training annotations only. Plot it by class and cow. If class c is visible for fraction v, a system that always abstains off-screen and is otherwise perfect can score at most 2v/(1+v) for that class. Average those bounds as a diagnostic, not a universal ceiling for temporal inference. Verify that missing boxes really mean invisibility. Inspect ambiguous cases. If occlusion dominates, prioritise identity continuity and bounded short-gap prediction over a bigger classifier.

Run three diagnostic models on validation data: known boxes and IDs, predicted boxes with matched IDs, then the full detector and identity pipeline. This distinguishes failure to see the cow, recognise the cow and classify its behaviour. Keep oracle results off the medal board.

### 2. Enforce the camera budget at the input

Freeze a reproducible primary profile. Downsample the entire 4480 × 2800 image to fit 1920 × 1080 with preserved aspect ratio (1728 × 1080 active pixels for that source). Pad horizontally, then JPEG encode/decode once at quality 75 using a pinned codec. Transform training labels accordingly. Store a pixel hash and example frame. This is a transparent proxy for lost detail, not a calibrated security camera. Run it **before** detection, cropping, embedding and gallery creation. No high-resolution shortcuts, including during training of the budget model. Keep the native control isolated.

Secondary stress tests use 1280 × 720, 854 × 480 and 640 × 360 plus independent compression, blur, noise, low-light and partial lens obstruction. Save exact parameters and deterministic seeds. Compare identical timestamps. Separate zero-shot degradation from retraining. Use 1, 0.5 and 0.1 FPS only on verified dense sequences. Log pixels per cow, image quality, system latency, throughput, memory and actual compute. Price, optics, night vision and field of view remain untested.

### 3. Build in increasing order of complexity

- **Baseline.** Majority class, then a simple spatial prior on predicted positions, then a compact generic pretrained detector fine-tuned for cows and a single-frame classifier. Cache fold-specific detections, embeddings and crop transforms. Train using jittered boxes and predicted training crops to avoid depending on perfect crops. Benchmark detection recall, ID accuracy conditional on a match, end-to-end correctly identified fraction, ID switches, and seven-class F1.
- **Identity.** Compare a supervised enrolled-ID head with a multi-prototype embedding gallery for different poses and lighting. Use foreground crops to reduce background shortcuts. Combine appearance, elapsed time and plausible motion in Hungarian assignment. Enforce one cow per ID per frame and allow unknown IDs. At 15-second spacing avoid assuming smooth video tracking. Check whether visible tag numbers or coloured collars serve as shortcuts. Test masking these cues and report if the purported collar-free result depends on them.
- **Behaviour.** Fuse a tight animal crop with a wider context crop, normalised box geometry, orientation and distance to feed, water and stalls. Derive zones from training images only. Compare frozen generic visual embeddings plus a light classifier with a fine-tuned head. Use class weighting or balanced sampling, then calibrate on validation. Focus on walking versus standing, both feeding postures, licking and drinking. Examine rare-class support before claiming gains.
- **Time.** Compare independent frames, a causal transition model and a small causal TCN or GRU over 30–120 seconds. Include missingness masks, time deltas, movement normalised by body size, zone changes, posture history and confidence. Use previous model outputs rather than true past labels at inference. Explicitly log any extrapolation with its age and expire it at a validation-selected finite timeout. Show observed, inferred and unknown durations separately. Avoid smoothing brief behaviours away.
- **Dense pilot.** On identical eligible timestamps compare 15-second inputs against 1-second history from the same view, same split and same targets. Use motion features only where temporal density supports them. Report whether walking improves, how many bouts support the conclusion and what it costs. A three-hour result does not qualify for Platinum.
- **Optimise.** Reserve the final folds first. Choose a small fixed validation search over context, identity association, class weighting, temporal horizon and confidence cutoffs. Prefer cached features and early stopping. Rank by validation end-to-end macro F1 with coverage then latency as tie-breakers. Predeclare the search budget and candidate selection per fold. Maintain an experiment ledger with hypotheses, failures, timings and config hashes. Always keep a working baseline.

### 4. Answer the farmer's question

Report per-cow feeding, drinking, lying and walking minutes over observed evaluation windows, absolute error versus human annotations, time unaccounted for and longest blind spot. Use interval-weighted accounting with no interpolation over gaps. Compare sampled-label estimates with dense human durations to quantify sampling error. Do not extrapolate partial coverage into a 24-hour total. Show where the sensor wins and where the camera wins.

Optional after the verdict: run a separate longitudinal replay on affordable additional footage, flag changes against each animal's time-of-day history with a robust rolling median and median absolute deviation, suppress low-coverage periods, and label this exploratory. If data are insufficient, disable anomaly alerts. Never present them as diagnoses.

## Deliver a watchable local demo

Build a local-only replay UI that reads exported predictions. It must run without retraining. Design for a 16:9 screen recording. Put the camera view first. Show a timestamp, source cadence, cow IDs, activity, confidence and clear indicators for inferred or lost tracks. Let me scrub, pause, pick a cow, switch native/budget views and jump to disagreements. Show aligned camera, wearable and human timelines with gaps. A reveal control should let the viewer guess before seeing the reference. No implied live feed. Include a keyboard-accessible scorecard with seven per-class bars, coverage, uncertainty, comparison cohort and verdict. Label simulated data and research footage unmistakably.

Generate a 45–60 second local demo reel or deterministic screen-recording script, a poster frame, and a concise episode outline. Open with a real disagreement, reveal the human label, explain the one-camera constraint, show a failure and finish with the measured score. Select examples after scoring by documented rules. Supply timestamps and a representative ordinary case. Include a privacy- and licence-safe synthetic demo mode, visually distinct and incapable of producing research scores. Do not post anything.

## Required handoff and acceptance tests

Provide a README with copy-paste commands and implement a single entry point such as python -m cowcam with subcommands doctor, fetch, audit, smoke, train, evaluate, report, demo, status and resume. Include a one-command end-to-end run. Persist manifests, fold assignments, model checkpoints, source revisions, environment lock, run hashes, logs, model card, out-of-fold predictions, per-class and per-cow CSVs, plots, metrics.json and a plain-English VERDICT.md. Each prediction must identify run, fold, camera, timestamp, cow, predicted class or unknown, confidence, source and last observation age. Keep truth in the evaluator. Reports must regenerate without GPU access from saved outputs.

Automate and run at least these checks.

1. Known confusion matrix, absent class, missing prediction, wrong ID, duplicate and exact-threshold tie. Perfect synthetic predictions score 1 with all classes present. All missing score 0. Removing hard examples cannot shrink the eligibility grid.
2. Timestamp units, midnight, dropped frames, one-to-one alignment, non-overlapping folds, identical paired keys and no temporal buffer crossing a boundary. A shuffled-time control should expose suspiciously strong shortcuts.
3. Changing future frames cannot change earlier outputs. Hiding all labels and sensor files leaves camera inference identical. Only one camera is read. No pre-degradation pixels enter the budget model.
4. A synthetic CPU run from ingestion through dashboard, a real-data smoke run and a resumability check. Test sample seek, timeline sync, missing data and scorecard in a browser if available. Confirm report and UI numbers match exported files.
5. Refuse a Platinum verdict with missing folds, unverified comparator, synthetic results, oracle inputs or protocol violations. Test this automatically.

End with a short factual handoff giving the best valid tier, two camera scores, matched sensor score, delta and interval, coverage, time and resources consumed, largest error source and one next experiment. If blocked, say precisely what ran, what is unverified and how to resume. Include a field-test plan for a real NZ$50 camera, its installation and compute costs, matched wearable logs, independent human review and new days on a second farm. The closing line should answer what the evidence lets us replace today.

Start now. Make the first milestone a working scorer, audited data manifest and reproducible baseline. Keep going through the final evaluation and demo whenever the resources allow.
