# Model card: cowcam budget-camera behaviour monitor (research simulation)

**What it does.** It watches one fixed camera view of an indoor pen, with 16 enrolled Holstein cows, every 15 s. For each
enrolled cow and each frame it answers one of: walking, standing, feeding head up, feeding head down, licking, drinking,
lying, or *no answer*. Each answer is marked *observed* (a box in this frame) or *inferred* (the cow is not identified now;
the answer carries the time since she was last identified and expires after a validation-chosen timeout).

**Pipeline.**
1. Frame degraded to 1080p JPEG 75.
2. YOLO11s cow detector (COCO start, one class).
3. ConvNeXt-Tiny crop network (ImageNet-12k start) with an identity head (16 cows) and a behaviour head (7 classes plus box geometry).
4. Causal identity filter: tracklet evidence plus a motion prior, soft one-to-one normalisation, then Hungarian assignment.
5. Causal LightGBM over the cow's last 60 s of outputs and motion, plus her last-seen state.

**Training data.** MmCows camera 1, 25 July 2023, fold-specific training segments only (about 3,000 frames per fold).
Five temporal folds as released by the authors.

**Intended use.** Research on whether vision can match wearable sensors in this barn. **Not** for welfare or health
decisions, disease detection, outdoor or NZ pasture conditions, other farms, or unenrolled animals.

**Results.** On unseen hours of the same day: 0.696 macro F1 on all 16 cows; 0.701 on the ten tagged cows, where the collar
method scores 0.737. Weakest on walking (0.41), licking (0.60) and drinking (0.63).

**Known limits.**
- Identity is learned for these 16 cows on one day. A new herd needs new enrolment.
- About half of all lying time is out of this camera's sight, so lying answers there are inferences.
- Rare behaviours (licking, drinking) have little training support.
- Brief walking is hard to see at a 15 s cadence.
- Lying cows are the hardest to name: 60% of visible cow-times, against 83% or more otherwise.
- A dirty or out-of-focus lens costs far more than lower resolution. It was not retrained for either.
- The budget profile is a transparent proxy, not a calibrated camera; night vision, lens, mounting and real compression are untested.

**Licences.** Weights are derived from CC BY-NC-SA data (non-commercial) and use AGPL Ultralytics code. See `SOURCES.md`.
Results: `reports/VERDICT.md`.
