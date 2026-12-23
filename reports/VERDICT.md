# Verdict

**Tier: Silver.** Platinum: not met.

Simulated budget camera (camera 1, 1080p, JPEG 75) on research footage from one barn on one day.

| Question | Camera | Collar sensor |
|---|---|---|
| All 16 cows, five-fold macro F1 | **0.6957** (95% interval 0.674 to 0.713) | not measurable, ten tags |
| Same ten cows and instants | **0.7007** | **0.7367** |
| Same, sensor method under scikit-learn 1.10 | 0.7007 | 0.7577 (difference interval -0.073 to -0.040) |
| Ten cows including sensor outages | 0.7019 | 0.7307 |

## Three separate answers

- **Threshold cleared** (over 0.737): all 16 cows no, paired ten no.
- **Paired win:** no, difference -0.0360.
- **Uncertainty:** conclusive. 95% interval -0.055 to -0.017 (30-minute blocks; 15 min -0.056 to -0.018, 60 min -0.053 to -0.014).
- **Spread:** the five folds run from 0.622 to 0.743 on all 16 cows. Pooling every hour gives 0.695.
- **Leaving out any one cow** gives a difference between -0.048 and -0.030.

## Behaviour by behaviour (paired ten cows)

| Behaviour | Camera F1 | Sensor F1 | Cow-times |
|---|---|---|---|
| Walking | 0.411 | 0.074 | 694 |
| Standing | 0.870 | 0.917 | 12,547 |
| Feeding, head up | 0.678 | 0.766 | 3,370 |
| Feeding, head down | 0.771 | 0.853 | 5,323 |
| Licking | 0.615 | 0.863 | 390 |
| Drinking | 0.607 | 0.699 | 556 |
| Lying | 0.953 | 0.986 | 23,941 |

## How much is seen, how much is inferred

- The camera answered 100.0% of cow-times: 66.8% from a box in that frame, 33.1% inferred while the cow was not identified, 0.0% left unknown.
- Scoring only directly observed answers gives 0.644. On visible cows only (diagnostic) it is 0.713.
- It found 93.9% of visible cows and named 87.4% of matched ones correctly: 79.6% correctly identified end to end, with 829 identity switches and 2,123 boxes on no labelled cow.
- Naming is hardest while a cow is lying: 60% of visible cow-times, against 83% to 94% for the other behaviours. The hardest cow is number 14, at 52%.

## The farmer's question: minutes per cow

Evaluation window: about 19.8 hours per cow. No extrapolation to 24 hours.

| Activity | Human, mean min (ten cows) | Camera error | Sensor error | Camera error, all 16 | 15 s sampling error |
|---|---|---|---|---|---|
| Feeding | 221 | 16.0 | 5.5 | 14.1 | 0.58 |
| Drinking | 14 | 8.3 | 3.1 | 6.8 | 0.38 |
| Lying | 606 | 25.0 | 15.2 | 30.6 | 0.19 |
| Walking | 18 | 8.1 | 15.4 | 7.9 | 0.88 |

Longest stretch without a direct sighting: median 39 min per cow, worst 84 min.

## Where the score is lost

- **All 16 cows.** Walking costs the most, 0.084 of the average, then licking (0.057) and drinking (0.054).
- **Against the collar sensor, same ten cows.** Licking is the biggest deficit, 0.035 of the average. The camera wins back 0.048 on walking.

## Next experiment

Train on other days from the same camera. The dataset holds 14 more days of camera 1 that nobody labelled.
On validation hours, networks trained on three segments instead of two name 84% of cows correctly instead of 78%, so more footage is the clearest lead.
The model would have to label those days itself. On validation hours its surest labels are right 92% of the time and cover 63% of cows, so a gain is plausible but not certain.
Adding a few seconds of motion before each decision was also tried on validation hours: 0.695 to 0.704. Useful, mostly for walking, but not enough for Gold on its own. It has not been run on the test hours.

A second attempt along these lines was started on 23 December 2026 and stopped before its final test. On one fold's practice hours it went from 0.674 to 0.704. It has no result; what it tried is in [`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md).

## What this lets us replace today

No collar yet. On the same ten cows the collar method scores 0.737 and the camera 0.701. What the camera adds is an answer for the six cows that wear no tag, and far better detection of walking (0.41 against 0.07).

Plots: `reports/plots/`. Numbers: `reports/metrics.json`, `per_class.csv`, `per_cow.csv`, `farmer_minutes.csv`.

## Result A: the paper's benchmark, reproduced

Authors' code and scorers. This is *their* question (cows visible in a view, four cameras pooled; ten tagged cows for the sensor), not the one-camera challenge.

| Method | Table 3 | Here | Fold 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|
| RGBs | 0.554 | **0.554** | 0.575 | 0.489 | 0.530 | 0.614 | 0.562 |
| UWB+HD | 0.737 | **0.737** | 0.741 | 0.719 | 0.767 | 0.725 | 0.731 |
| UWB+HD retrained, scikit-learn 1.3.2 | 0.737 | **0.737** | - | - | - | - | - |
| UWB+HD retrained, scikit-learn 1.10 | 0.737 | **0.758** | 0.769 | 0.736 | 0.767 | 0.766 | 0.751 |
| RGBm, four views | 0.632 | not run | - | - | - | - | - |

RGBs and UWB+HD match Table 3 in every class to three decimals. A current scikit-learn makes the same sensor method stronger (0.758), almost entirely on walking, so both are shown wherever the camera is compared.


## After the verdict (exploratory and diagnostic; none of this can change the tier)

**Where errors come from.** Oracle inputs on test segments; single frames; hidden cows count as no answer:
human boxes and identities 0.658; detector boxes with identities copied from humans 0.654; full single-frame pipeline 0.617.

**Native control.** Identical test cow-times, human boxes: identity 0.832 native against 0.831 budget; behaviour macro F1 0.726 against 0.721 (visible cows, classification stage only).

**Simple rivals,** same cow-times, all 16 cows. Always answering lying: 0.098. Guessing from where the cow stands: 0.266. The network on single frames, no memory: 0.679.

**Stated confidence.** When the camera has identified the cow it claims 88% and is right 86% of the time. When it guesses for a cow out of sight it claims 92% and is right 89%.

**Does it recognise the cow or her hardware?** Validation hours, 7,976 crops. Cows wearing research sensors are named correctly 84% of the time, cows without them 82%. With ear tags painted out: 83%, against 83% as seen. Without colour: 81%. With fine detail blurred: 55%. Hiding a sixteenth of the cow at the most damaging place: 67%.
So it does not depend on the sensors or the tags. A small hardware cue cannot be ruled out, though: when it is wrong, it picks a cow with the same equipment 64% of the time, where chance would give 49%.

**Zero-shot stress tests.** Budget-trained models, no retraining, identical test timestamps, all 16 cows:

| Input | Macro F1 | Coverage | Cow, pixels | Likeness |
|---|---|---|---|---|
| Budget camera, 1080p (the official run) | 0.696 | 100.0% | 181 | 0.97 |
| 720p | 0.681 | 99.7% | 121 | 0.93 |
| 480p | 0.641 | 99.8% | 80 | 0.87 |
| 360p | 0.585 | 99.7% | 60 | 0.80 |
| Heavier compression (JPEG 30) | 0.681 | 100.0% | 181 | 0.92 |
| Soft focus | 0.568 | 99.9% | 181 | 0.79 |
| Sensor noise | 0.669 | 100.0% | 181 | 0.78 |
| Low light, about a quarter of the brightness | 0.636 | 100.0% | 181 | 0.36 |
| Dirty lens, 15% covered | 0.501 | 99.2% | 181 | 0.87 |

Likeness is structural similarity to the clean 1080p picture inside the pen, 1.00 being identical. It does not predict the score well: the dirty lens keeps most of the picture but hides one busy corner. Retraining on worse pictures was not tried.

**Dense pilot.** Fold 4 only, 4,608 test cow-times between 12:00 and 13:12, 31 walking bouts. 15 s inputs 0.616 (walking 0.444); plus 1 s history 0.636 (walking 0.561); plus 2 s history 0.640 (walking 0.635); plus 10 s history 0.627 (walking 0.537). No cow licked in that window, so licking counts as zero in every average. Too small to claim more than a direction.

**Other designs,** validation hours, five folds, settings fitted on training hours. None beat the one used:

| Choice | Used | Tried instead |
|---|---|---|
| Naming a cow in one picture | trained identity head, 84.3% right | gallery of example views per cow 83.6%; both together 83.9% |
| What the pictures are read by | network trained on these cows: names 83%, behaviour 0.725 | generic image features with a light classifier: 24%, 0.575 |
| Memory over time | boosted trees, 0.676 to 0.686 with one setting for all folds | single frames 0.668; transition model 0.669; small recurrent network over 120 s 0.664 |

The trees lead by only 0.01 to 0.02. With settings chosen per fold on these same hours they reach 0.701, which flatters them. Averaging them with the recurrent network gives 0.686. Only one recurrent design was tried.

**How often to look before deciding,** validation hours, five folds, two seeds, history from the same camera's 1 Hz archive:

| Frames before each decision | Macro F1 | Walking | Licking |
|---|---|---|---|
| No history between decisions | 0.695 | 0.42 | 0.52 |
| 1 frame a second | 0.704 | 0.50 | 0.48 |
| 1 frame every 2 seconds | 0.701 | 0.49 | 0.48 |
| 1 frame every 4 seconds | 0.693 | 0.48 | 0.44 |

**Speed.** 50 ms per frame at the median, 77 ms at the 95th percentile, for about 16 boxes, against one frame every 15 seconds. 76 MB of weights, 1.3 GB of GPU memory. Measured on an Apple M4 Max while other jobs ran, not on a farm device.

**Compute.** 17.0 accelerator-hours used of a 24-hour budget: 10.6 for this result and the checks on it, 6.4 for the second attempt (the ledger shows 20.1; 3.1 h of that is a pause with the clock still running). Apple M4 Max GPU, no cloud.

