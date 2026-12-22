## After the verdict (exploratory and diagnostic; none of this can change the tier)

**Where errors come from.** Oracle inputs on test segments; single frames; hidden cows count as no answer:
human boxes and identities 0.658; detector boxes with identities copied from humans 0.654; full single-frame pipeline 0.617.

**Native control.** Identical test cow-times, human boxes: identity 0.832 native against 0.831 budget; behaviour macro F1 0.726 against 0.721 (visible cows, classification stage only).

**Simple rivals,** same cow-times, all 16 cows. Always answering lying: 0.098. Guessing from where the cow stands: 0.266. The network on single frames, no memory: 0.679.

**Stated confidence.** When the camera has identified the cow it claims 88% and is right 86% of the time. When it guesses for a cow out of sight it claims 92% and is right 89%.

**Does it recognise the cow or her hardware?** Validation hours, 7,976 crops. Cows wearing research sensors are named correctly 84% of the time, cows without them 82%. With ear tags painted out: 83%, against 83% as seen. Without colour: 81%. With fine detail blurred: 55%. Hiding a sixteenth of the cow at the most damaging place: 67%.
So it does not depend on the sensors or the tags. A small hardware cue cannot be ruled out, though: when it is wrong, it picks a cow with the same equipment 64% of the time, where chance would give 49%.

**Zero-shot stress tests.** Budget-trained models, no retraining, identical test timestamps, all 16 cows:

| Input | Macro F1 | Coverage |
|---|---|---|
| Budget camera, 1080p (the official run) | 0.696 | 100.0% |
| 720p | 0.681 | 99.7% |
| 480p | 0.641 | 99.8% |
| 360p | 0.585 | 99.7% |
| Heavier compression (JPEG 30) | 0.681 | 100.0% |
| Soft focus | 0.568 | 99.9% |
| Sensor noise | 0.669 | 100.0% |
| Low light, about a third of the brightness | 0.636 | 100.0% |
| Dirty lens, 15% covered | 0.501 | 99.2% |

**Dense pilot.** Fold 4 only, 4,608 test cow-times between 12:00 and 13:12, 31 walking bouts. 15 s inputs: 0.616 (walking 0.444); plus 1 s history: 0.636 (walking 0.561). No cow licked in that window, so licking counts as zero in both averages. Too small to claim more than a direction.

**Speed.** 50 ms per frame at the median, 77 ms at the 95th percentile, for about 16 boxes, against one frame every 15 seconds. 76 MB of weights, 1.3 GB of GPU memory. Measured on an Apple M4 Max while other jobs ran, not on a farm device.

**Compute.** 10.4 accelerator-hours used of a 24-hour budget (the ledger shows 13.5; 3.1 h of that is a pause with the clock still running). Apple M4 Max GPU, no cloud.

