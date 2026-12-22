# Experiment ledger

Every idea tried, including the ones that failed. Scores are macro F1 unless stated. Nothing here was tuned on test hours.

## Before the freeze (fold 1 only)

| Idea | Why | What happened | Decision | Source |
|---|---|---|---|---|
| Reproduce the paper first | A comparison means nothing if the ruler is wrong | Single view 0.554 and collar 0.737, equal to Table 3. A newer scikit-learn lifts the collar to 0.758 | Kept 0.737 as the comparator and always show 0.758 beside it | `reproduction.json` |
| Cross-fit the detector | A detector looks better on hours it was trained on | Recall 99.3% on its own hours, 90.5% on new ones | **Kept.** The behaviour model learns from realistic misses | `RUN_LOG.md` |
| Longer network training, 128k crops | More training might name cows better | Too slow for 15 networks | **Dropped to 80k.** The 128k network was used only for exploration | `RUN_LOG.md` |
| Guess the cow from her favourite place | Cows are creatures of habit | Naming fell from 0.824 to 0.734 | **Rejected.** Weight fixed at zero | `RUN_LOG.md` |
| Remember recent frames | One still cannot show walking | About 0.024 better than single frames on fold 1 | **Kept** | `RUN_LOG.md` |
| Answer for cows out of sight | Half of all lying is hidden | About 0.05 better on fold 1 | **Kept,** marked as inferred, with a time limit | `RUN_LOG.md` |
| Average four networks | Independent errors cancel | 0.656 to 0.676 on fold 1 | **Offered** as an option; four of five folds chose it | `RUN_LOG.md` |

## The frozen run (recipe aa9fe20c844e)

Each fold tried 32 naming settings and 128 behaviour settings on its own validation hours, by one automatic rule. The test hours were then scored once.

| Fold | Behaviour model | Pictures read by | Longest guess | Validation | Test | Selection hash |
|---|---|---|---|---|---|---|
| 1 | lgbm_p3_l31 | four networks | 60 min | 0.677 | 0.743 | f97157609814 |
| 2 | lgbm_p3_nolag | one network | 90 min | 0.750 | 0.671 | c629705ed646 |
| 3 | lgbm_p5 | four networks | 90 min | 0.650 | 0.720 | 2ac086c2d667 |
| 4 | lgbm_p5 | four networks | 90 min | 0.740 | 0.722 | ba10e724bc02 |
| 5 | lgbm_p3_nolag | four networks | 150 min | 0.689 | 0.622 | 50eb63a713bd |

Validation scores are flattering because the setting was picked on them. The test column is the result.

## After the verdict (cannot change it)

Validation hours over five folds unless stated.

| Idea | Why | What happened | Reading | Source and hash |
|---|---|---|---|---|
| Motion in the 4 seconds before a decision | Movement separates walking from standing | 0.695 to 0.704. Walking 0.42 to 0.50, licking 0.52 to 0.48 | Real but small. Worth adding to a second version, not enough alone | `v2_development.json` 1b4d3979 |
| More training footage | Three segments instead of two | Naming 0.780 to 0.843, behaviour 0.694 to 0.722 | **The clearest lead** | `v2_development.json` 1b4d3979 |
| Labels the model makes for itself | Fourteen more days exist, unlabelled | Right 92% of the time on the 63% of cows it is surest about; following cows between frames made them worse | Recommended next experiment. Not trained | `v2_development.json` 1b4d3979 |
| A gallery of example views per cow | Might handle new poses better than a trained head | Sightings named right: head 84.3%, gallery 83.6%, both 83.9% | Head confirmed | `comparisons.json` 2d0d7536 |
| Generic image features with a light classifier | Would save all the network training | Names 24% of cows against 83%; behaviour 0.575 against 0.725 | Training on these cows is essential | `comparisons.json` 2d0d7536 |
| Other ways to use time | A transition model or a small recurrent network over 120 s | Single frames 0.668, transition model 0.669, recurrent network 0.664, trees 0.676 to 0.686 with one setting for all folds | Trees kept; the lead is only 0.01 to 0.02. One recurrent design was tried, untuned | `comparisons.json` 2d0d7536 |
| How often to look before deciding | Fewer frames would be cheaper | no history between decisions 0.695; 1 frame a second 0.704; 1 frame every 2 seconds 0.701; 1 frame every 4 seconds 0.693 | A small gain at 1 frame a second and 1 frame every 2 seconds; none at 1 frame every 4 seconds | `comparisons.json` 2d0d7536 |
| Dense pilot, one hour of fold 4 | Does a steady 1 s feed help? | 15 s inputs 0.616; plus 1 s history 0.636; plus 2 s history 0.640; plus 10 s history 0.627 | A direction only: 31 walking bouts. This one uses a test hour, after the verdict | `pilot.json` 5e96f912 |
| Full-resolution pictures | Is the cheap picture the limit? | Naming 0.832 against 0.831 | No. Budget pictures are enough. Test cow-times, after the verdict | `native_control.json` c12d3fd3 |

Picture stress tests, calibration, speed and the hardware shortcut test are in [`reports/VERDICT.md`](../reports/VERDICT.md).

## GPU time

| Work | Hours |
|---|---|
| Training the 15 detectors and 15 networks | 7.0 |
| Picture stress tests | 1.5 |
| Full-resolution control | 1.3 |
| First detector trials | 0.3 |
| Blind test predictions | 0.2 |
| Design comparisons | 0.1 |
| Hardware shortcut test | 0.1 |
| Motion trial | 0.1 |
| **Total** (budget 24) | **10.6** |
