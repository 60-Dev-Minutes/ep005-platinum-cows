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

