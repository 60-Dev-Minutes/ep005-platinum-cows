# Protocol

Everything here is a **simulation** on research footage: one barn, one day (25 July 2023), 16 enrolled cows.
The frozen recipe and its hash live in `configs/frozen.json`; amendments are listed at the end.

## What the official scorers actually do (commit `ccb44ba`)

| Question | RGBs: `benchmarks/1_behavior_cls/rgb/eval/{eval_srgb_s2,srgb_proc}.py` | UWB+HD: `benchmarks/1_behavior_cls/uwb_hd/*.py` |
|---|---|---|
| Who is scored | each cow with a human box **in that view**; all four views pooled into one list | cows 1-10 where UWB and head direction both exist (`dropna`) |
| Missed ID | predicted class 0: a false negative for the true class | not possible |
| Out of view | **not scored at all** | not applicable |
| Duplicate ID | every matching row is appended, so a duplicate counts twice | not applicable |
| Extra IDs | ignored unless the cow has a box in that view | not applicable |
| Label 0 | scored as class "0" within a fold, then deleted before averaging | rows removed |
| Classes averaged | classes present in the fold's truth; mean over folds per class, then over classes | same |
| Cadence and matching | frame every 15 s, exact match to the 1 s label | UWB time, exact match; head direction averaged over the same second |
| Fitting data | 3 train segments, 1 validation | **train + validation** (`val=False`) |

Boundaries: `configs/official_split_s2.json`, half-open, America/Chicago. **Paper versus code:** the text says artificial
light starts at 03:00 and ends at 24:00; the code uses 02:57:18 to 23:57:16. We use the code. Every one of the
5,040 camera-1 frames falls in exactly one segment.

## Challenge B: one fixed camera, all 16 cows
- **Camera 1**, chosen before modelling: lowest-numbered camera with both the annotated day and the 1 s pilot.
- Roster: every (frame, cow) whose human label is 1-7, whether or not the camera can see her: 75,984 cow-times.
  This is **harder than the paper's RGB metric**, which never scores out-of-view cows.
- One answer at most per cow and time, scored under the predicted identity. No answer is a false negative.
- F1 = 2TP/(2TP+FP+FN), zero on a zero denominator; mean of seven classes per fold; mean of five folds.

## Challenge C: paired with the wearable
- Cows 1-10, same instants, same labels. Rows where the sensor has no usable reading are removed from **both**
  methods (rule fixed in advance: any of x, y, z, roll, pitch, yaw missing). Camera visibility never filters rows.
- Comparator: the authors' forest on their preprocessing with their scikit-learn 1.3.2, which reproduces 0.737.
  The same code under scikit-learn 1.10 scores 0.758, so that stronger number is always shown as well.
- The comparator is fit on train + validation (official). The camera networks are fit on train only.
- Neither method interpolates. The head-direction average uses readings from the decision second itself (up to 0.9 s later).

## Leakage controls
- Networks see only their fold's training segments. The temporal model trains on network outputs for segments
  those networks never saw (nested cross-fitting inside the training segments).
- Selection is automatic and uses only the fold's validation segments.
- Recipe design used **fold 1 only** (train 1-3, validation 4). Segment 4 is fold 5's test segment. That is inherent
  to rotating folds and is a small optimistic risk for fold 5.
- State resets at segment starts and at gaps over 60 s. 120 s is purged from both ends of each training segment.
- Test inference runs as a separate process under a macOS sandbox profile that denies reads of every label and
  sensor directory, the native images and other cameras.
- Clock time, file names and cow number are not model inputs.

## Inference for cows the camera cannot see
A cow with no box gets a class only while the time since she was last identified (or since the segment began, if
never) is within a validation-selected finite timeout. Such answers are marked `inferred`, never `observed`.

## Medal rules
Implemented and tested in `cowcam/score.py::verdict`: strict inequalities on unrounded scores, and any failed
precondition blocks the award.

## The recipe, fixed before any test segment was touched (hashes in `configs/frozen.json`)
- **Input.** Budget profile `budget1080` (`cowcam/degrade.py`). Native pixels never reach the budget models.
- **Per fold, on the three training segments only.** YOLO11s detector (960 px, 12 epochs, every second frame, no early stopping);
  ConvNeXt-T crop network with identity and behaviour heads (224 px, 80k samples, EMA weights, fixed length).
- **Cross-fitting.** For each training segment, a detector and network trained on the other two training segments produce
  its outputs. The temporal model therefore learns from realistic misses and errors (detector recall was 99% in-sample
  against 90-92% out of sample).
- **Selection, automated and identical in every fold, using the validation segment only:**
  1. Identity filter: 32 settings, ranked by identity F1 against validation human boxes.
  2. Behaviour model: frame-only, or causal LightGBM {class-weight power 0.15, 0.3, 0.5; 31 leaves; no history}, with
     per-class biases fit on out-of-fold training predictions.
  3. Network outputs: the fold's network alone, or the average with its three cross-fit pair networks.
  4. Extrapolation timeout: {0, 1, 5, 15, 30, 60, 90, 150} min.
  Rank by validation macro F1 (to 4 decimals), then coverage, then shorter timeout, then single network.
- **Seeds.** Networks 0; LightGBM 0, 1, 2; detector 0 (non-deterministic MPS kernels, so reruns can differ slightly).
- **Design history.** Choices were explored on fold 1 only (see `RUN_LOG.md`). Rejected: place prior (it lowered identity).
  Added: herd context features, nearest-neighbour distance, the four-network average option.

## Amendments after freezing
None so far. Any later change is listed here with its reason and labelled exploratory.
