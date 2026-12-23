# What was done and what level it reached

**Level reached: Silver.** One simulated budget camera scores **0.696** across all 16 cows, where 1.00 would match the human labels perfectly. Silver starts above 0.632 and Gold above 0.737. Platinum, the aim, was not met.

This is a simulation: research footage from one barn on one day (25 July 2023), cut down to the quality of a cheap 1080p camera. No real NZ$50 camera was tested.

## Before and now

| | Before | Now |
|---|---|---|
| Score from one camera view | 0.554 (published) | **0.696** |
| Score from four camera views | 0.632 (published) | not needed |
| Same ten cows, against the collar sensor | 0.737 (collar) | 0.701 (camera, still behind) |
| Spotting a walking cow | 0.07 (collar) | **0.41** (camera) |
| Cows covered | the ten that wear a sensor | all 16 |
| A cow out of sight | no camera answer | a marked guess, right 89% of the time |

The published scores come from the MmCows paper under its own test rules, and its single-view score counts only cows that camera can see. The new score counts every cow at every moment, so the comparison is a guide, not a like-for-like race.

## What was done

1. **Data.** 5,040 frames from one camera, one every 15 seconds, with human labels and collar data. The camera was fixed before any modelling.
2. **Reproduction first.** The paper's single-view and collar results were reproduced to three decimals before anything new was built.
3. **Training.** 15 detectors and 15 recognition networks, arranged so that every hour is judged only by models that never saw it.
4. **One test.** The recipe was frozen, then run once on the test hours, with the labels and collar data locked away from the program.
5. **Second opinion.** Separate code, using only the raw labels, gives the same scores (`scripts/independent_score.py`).
6. **Checks after the result.** Listed below. None of them can change the level.

## What the checks showed

- **Picture quality is not the limit.** On the same cows, full-resolution images name 83.2% correctly and budget images 83.1%.
- **Worse cameras,** with no retraining:

| Picture | Score |
|---|---|
| Budget camera, 1080p (the official run) | 0.696 |
| 720p | 0.681 |
| 480p | 0.641 |
| 360p | 0.585 |
| Heavier compression (JPEG 30) | 0.681 |
| Soft focus | 0.568 |
| Sensor noise | 0.669 |
| Low light, about a quarter of the brightness | 0.636 |
| Dirty lens, 15% covered | 0.501 |

  Still above the Silver line of 0.632: 720p; 480p; heavier compression (JPEG 30); sensor noise; low light. Below it: 360p; soft focus; dirty lens. Keeping the lens clean and in focus matters more than resolution.

- **It mostly recognises the cow, not her hardware.** Cows without research sensors are named correctly 82% of the time, cows with them 84%. With the ear tags painted out, accuracy is 83%, against 83% untouched. One caution: when it is wrong, it picks a cow with the same equipment 64% of the time, where chance would give 49%.
- **Its confidence is roughly honest.** For cows it has identified it claims 88% and is right 86% of the time.
- **Simple tricks do not get there.** Guessing from where a cow stands scores 0.266. Single frames with no memory score 0.679.
- **Other designs did no better** on development hours: matching cows to example photos, generic image features, a transition model and a small recurrent network. All are in [`docs/EXPERIMENTS.md`](EXPERIMENTS.md).
- **It needs a lot of labelled footage.** Trained on 8.4 labelled hours, the average score is 0.631 and 8 of 20 runs beat the Silver line. With 12.6 hours it is 0.684 and 10 of 10 do (`scripts/how_much_data.py`).
- **It is fast enough.** About 50 ms per frame on an M4 Max laptop, with a frame due every 15 seconds.

## Where it falls short

- Weakest on walking (0.41), licking (0.60) and drinking (0.63).
- The gap to the collar is real: -0.036, with a 95% interval of -0.055 to -0.017.
- Feeding time is off by 16.0 minutes per cow on average over about 20 hours; the collar is off by 5.5.
- It fails to name the right cow in about one in 8 sightings, and a cow can go 39 minutes without a direct sighting (worst case 84).

## What could move it up

- **A few seconds of motion** before each decision: 0.695 to 0.704 on validation hours. A small gain, mostly in walking. Gold needs about 5 times as much.
- **More footage** is the clearest lead. Networks trained on three segments instead of two name 84% of cows correctly instead of 78%. The dataset has 14 more days from this camera, all unlabelled; labels the model makes for itself are right 92% of the time on the 63% of cows it is surest about.

## Second attempt: started, then stopped

After the result, training began on a second version with more footage: every labelled second, twelve days nobody had labelled, and a few seconds of motion before each decision. It was stopped on 23 December 2026, before its final test. **It has no result, and the level stays Silver.**

- In practice, on one fold of five, the score rose from 0.674 to 0.704. Those hours also guided the design, so new footage would probably show less.
- An AI model (Claude) labelled 750 cow sightings from the twelve days. Training on them did not help: 0.704 without them, 0.685 with them. They were left out.

What was tried: [`docs/EXPERIMENTS.md`](EXPERIMENTS.md).

## What it used

- 17.0 hours of GPU time on one Mac, out of a budget of 24: 10.6 for Silver and the checks on it, 6.4 for the second attempt. No cloud training.
- 35 GB downloaded, out of a budget of 60.
- Human time: about 20 minutes, as reported by the project owner on 22 December 2026.

Full numbers: [`reports/VERDICT.md`](../reports/VERDICT.md). Everything tried: [`docs/EXPERIMENTS.md`](EXPERIMENTS.md). What the data looks like: [`docs/AUDIT.md`](AUDIT.md). Rules: [`PROTOCOL.md`](../PROTOCOL.md). Log: [`RUN_LOG.md`](../RUN_LOG.md).
