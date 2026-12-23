# Experiment ledger

Every idea tried, including the ones that failed. Scores are macro F1 unless stated. Nothing here was tuned on test hours.

## Before the freeze (fold 1 only)

| Idea | Why | What happened | Decision | Source |
|---|---|---|---|---|
| Reproduce the paper first | A comparison means nothing if the ruler is wrong | Single view 0.554 and collar 0.737, equal to Table 3. A newer scikit-learn lifts the collar to 0.758 | Kept 0.737 as the comparator and always show 0.758 beside it | `reproduction.json` |
| Cross-fit the detector | A detector looks better on hours it was trained on | Recall 99.3% on its own hours, 90.5% on new ones | **Kept.** The behaviour model learns from realistic misses | `RUN_LOG.md` |
| Longer network training, 128k crops | More training might name cows better | Too slow for 15 networks | **Dropped to 80k.** The 128k network was used only for exploration | `RUN_LOG.md` |
| Guess the cow from her favourite place | Cows are creatures of habit | Naming fell from 0.824 to 0.734 | **Rejected.** Weight fixed at zero | `RUN_LOG.md` |
| Boosted trees over the networks, with recent history | One still cannot show walking | About 0.024 better than single frames on fold 1 | **Kept.** A later check found the history part added almost nothing (below) | `RUN_LOG.md` |
| Answer for cows out of sight | Half of all lying is hidden | About 0.05 better on fold 1 | **Kept,** marked as inferred, with a time limit | `RUN_LOG.md` |
| Average four networks | Independent errors cancel | 0.656 to 0.676 on fold 1 | **Offered** as an option; four of five folds chose it | `RUN_LOG.md` |

## The frozen run (recipe aa9fe20c844e)

Each fold tried 32 naming settings and 96 behaviour settings on its own validation hours, by one automatic rule. All the behaviour settings and their scores are in [`reports/parameter_search.csv`](../reports/parameter_search.csv). The test hours were then scored once.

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
| Less labelled footage | How much labelling does Silver need? | 8.4 hours: 0.631 on average, 8 of 20 runs above Silver. 12.6 hours: 0.684, 10 of 10 | About 12 hours, for this barn and camera. Judged on all five parts of the day, after the verdict | `how_much_data.json` 970abc70 |
| Fewer cows to tell apart | How does naming hold up as a herd grows? | Cow-times named right: 96% with 2, 93% with 4, 89% with 8, 87% with 12, 85% with 16 cows | Naming gets harder as cows are added. Sixteen is the most this data allows. Judged on all five parts of the day, after the verdict | `how_much_data.json` 970abc70 |
| What each part was worth | The early figures came from one fold | With one setting in every fold: single frames 0.615, plus guesses for cows out of sight 0.664, plus an offset per behaviour 0.660. Boosted trees without history features 0.681, with them 0.683, plus four networks 0.683 | Guessing and the trees earned their place. **Two ideas did not:** the 50 history features added 0.001, and the four-network average 0.000 after 0.021 on fold 1. The offsets did nothing for single frames but were worth 0.012 inside the chosen models | `parameter_search.json` 13fb38e8 |
| Cow naming without memory | After 15 s, 63% of walking cows no longer overlap their last box enough to link. Is the filter worth its complexity? | Naming F1 0.828 frame by frame, 0.832 with one box per cow, 0.837 with the whole filter. Names that change between sightings up to a minute apart: 1,667, 1,376 and 911 | It keeps names steady far more than it corrects them | `parameter_search.json` 13fb38e8 |
| A wider naming grid | All five folds picked the highest value on offer for three of the settings | 54 combinations that reach further: 0.842 at best, against 0.837 | The grid was slightly too narrow | `parameter_search.json` 13fb38e8 |

Picture stress tests, calibration, speed and the hardware shortcut test are in [`reports/VERDICT.md`](../reports/VERDICT.md).

## Second attempt (exploratory, stopped before its final test)

Started on 23 December 2026 to see whether more footage would help, and stopped the same day at the project owner's request. None of its models has read its fold's own test hours, so it has no result and the level does not change.

On one fold's practice hours the score rose from 0.674 to 0.704. Those hours also guided the design, so new footage would probably show less. It is not known how much of the gain comes from the unlabelled days. The new network also learned from every labelled second, saw motion and looked at each box twice, and the comparison that would separate these was not trained.

Finishing it would take 21 more networks, 4 more for that comparison, and one blind test. Its rules are in [`PROTOCOL.md`](../PROTOCOL.md), and [`windows/`](../windows/README.md) holds a kit for training on a PC.

Tried on hours that are not the fold's own test hours; fold 1 unless several folds are named.

| Idea | Why | What happened | Decision | Source and hash |
|---|---|---|---|---|
| Learn from every labelled second | People labelled behaviour once a second; the first run used one second in fifteen | First run's network: naming 0.827, behaviour 0.704, end to end 0.650. Every second: naming 0.804, behaviour 0.721, end to end 0.650 | Better at behaviour, worse at names. Kept together with the next idea | `v2_networks.json` c6c0ab27 |
| Learn from unlabelled days too | Other days bring other light and other poses | With three more days: naming 0.826, behaviour 0.718, end to end 0.660 | **Kept,** with twelve days | `v2_networks.json` c6c0ab27 |
| A small vision transformer | A different kind of network makes different mistakes | Alone: naming 0.691, behaviour 0.650. Averaged with the first run's four: behaviour 0.692 to 0.722 | **Kept** as an option, but it added almost nothing once trained in full (last row) | `v2_ideas.json` 1f6a19a9 |
| Two looks at each box | Motion and neighbours say nothing about a coat | Naming from a tight still crop: 0.826 to 0.841, transformer 0.691 to 0.808 | **Kept** | `v2_ideas.json` 1f6a19a9 |
| Average several crops of each box | Small shifts should cancel | Five crops: naming 0.828, behaviour 0.722, against 0.826 and 0.718 | Not worth five times the work | `v2_ideas.json` 1f6a19a9 |
| Average looks from 1, 2 and 4 s earlier | One picture can be unlucky | Naming 0.828 to 0.830, behaviour 0.706 to 0.708 | Dropped | `v2_ideas.json` 1f6a19a9 |
| More networks per reading | Independent errors cancel | One network trained on two segments 0.669, three of them 0.695, one trained on three segments 0.697, all four 0.698 | **All kept** | `v2_ideas.json` 1f6a19a9 |
| Give names more freely | Of 5,083 cow-times lost for under a minute, 20% had a box the first run ignored | Nine settings were ready | Each fold was to pick its own. Stopped first | `v2_ideas.json` 1f6a19a9 |
| Remember a box that vanishes for a few frames | Boxes flicker | Naming 0.8265 to 0.8271 | Dropped | `v2_ideas.json` 1f6a19a9 |
| A small recurrent network beside the trees | It can learn its own memory | Held-out 0.658 to 0.669, better in all five folds; validation 0.698 to 0.700 | **Kept,** equal weight | `v2_ideas.json` 1f6a19a9 |
| Average the two models' log-probabilities instead of their probabilities | Class thresholds work on that scale | Held-out, four segments in every fold: trees alone 0.689, probabilities 0.694, log-probabilities 0.701; better on 17 of 20 held-out segments | **Kept** | `v2_ideas.json` 1f6a19a9 |
| Let it look at the other cows | Cows eat and lie down together | Held-out 0.6693 to 0.6679 | Dropped | `v2_ideas.json` 1f6a19a9 |
| Softer labels near changes; predicting the last 15 s as well | Labels are uncertain where behaviour changes | Held-out 0.6693 to 0.6685 and 0.6692 | Dropped | `v2_ideas.json` 1f6a19a9 |
| Nine small changes to the trees | Smoother, slower, fewer features, other weights | Held-out 0.6525; the nine range from 0.6515 to 0.6561 | Dropped. The differences are within noise | `v2_ideas.json` 1f6a19a9 |
| Carry the last answer forward | Behaviour changes slowly | Held-out 0.6584 to 0.6574 | Dropped | `v2_ideas.json` 1f6a19a9 |
| Weaker or stronger class thresholds | They may overfit | 0.694 to 0.700 over six strengths; 0.698 as is | Left alone | `v2_ideas.json` 1f6a19a9 |
| Where the rest is lost | To know what to try next | Perfect answers for cows in view would lift 0.698 to 0.939; for cows out of view, to 0.761 | The limit is telling behaviours apart, not hidden cows | `v2_ideas.json` 1f6a19a9 |
| Better names, or better behaviour? | To know which to work on | Folds 1 and 3: 0.687 now, 0.719 with every found cow named right, 0.889 with every behaviour read right | Work on behaviour. Much of the rest cannot be seen from this side, such as whether a feeding head is up or down | `v2_ideas.json` 1f6a19a9 |
| Zoom in on the troughs and lick tubs | Both happen at fixed spots | At the near trough 289 of 409 drinking moments were found, with 230 false ones. In close-ups, the human label often cannot be told from one picture | Dropped before any training | `v2_ideas.json` 1f6a19a9 |
| Have a large vision model label the unlabelled days | Drinking and licking are rare, and twelve days carry no labels | Claude Opus 5.6 against people's labels, blind. One picture per cow, 303 cows: added nothing (AUC at the troughs 0.818 to 0.815). Five moments per cow, 168 other cows, pass mark +0.03 set beforehand: near trough +0.066, far trough +0.029, mineral corner +0.033. Right on the same cows, against our whole pipeline: 76% and 77%, 86% and 86%, 82% and 74%. Then 750 unsure cows at the mineral corner were labelled, with 41 people-labelled ones hidden among them: 81% of the licking ones found, 24% false alarms | **Left out.** Trained with and without them. Single pictures: average precision for licking 0.829 to 0.852. Whole system: 0.704 to 0.685. The rule, written before training, asked for both to improve | `v2_ideas.json` 1f6a19a9 |
| Let the single-picture reading vote beside the two memory models | In fold 1 some licking was lost after the networks | Held-out 0.7014 to 0.7029 at best, five folds | Dropped, within noise | `v2_ideas.json` 1f6a19a9 |
| Let pictures of a cow lying still count less towards her name | Long mix-ups are nearly all cows lying still | Naming 0.7852 to 0.7874 at best, five folds | Dropped, within noise | `v2_ideas.json` 1f6a19a9 |
| The new networks, trained in full on one fold | To see whether the design holds before training the rest | First run's networks 0.674. With the new ConvNeXt 0.704, higher on all four segments (+0.035 at one setting, 95% interval +0.014 to +0.049). With the transformer 0.676. With both 0.700 | Promising, not a result. **Stopped here** | `v2_stopped.json` b066e8d0 |

## GPU time

| Work | Hours |
|---|---|
| Training the 15 detectors and 15 networks | 7.0 |
| Second attempt: networks and readings | 5.1 |
| Picture stress tests | 1.5 |
| Second attempt: choosing the design | 1.3 |
| Full-resolution control | 1.3 |
| First detector trials | 0.3 |
| Blind test predictions | 0.2 |
| Design comparisons | 0.1 |
| Hardware shortcut test | 0.1 |
| Motion trial | 0.1 |
| **Total** (budget 24) | **17.0** |
