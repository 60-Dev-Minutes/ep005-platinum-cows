# What the evidence looks like

Counts from the human labels, no footage. The checks in `reports/audit.json` ran before any training; these pictures were drawn after the verdict from the same files (`python -m cowcam.auditplots`).

## Coverage

- **Frames:** 5,040, one every 15 seconds from 02:57:26 to 23:57:11 farm time. Missing frames: 0.
- **Cow-times:** 75,984 labelled with one of the seven behaviours. Another 4,656 carry label 0 and are not scored.
- **Label 0:** two absences from the pen. All 16 cows between 04:27 and 05:04, 33 to 37 minutes each. All 16 cows between 15:29 and 16:08, 35 to 40 minutes each. Nothing else is unlabelled.
- **Collar sensor:** a reading is missing for 656 of 47,477 cow-times of the ten tagged cows, 45 to 89 per tag. Those rows leave both sides of the paired comparison.

![When camera 1 can see each cow](../reports/plots/audit_sight_timeline.png)

## What one camera can see

- Camera 1 sees a cow in 70% of cow-times (70% in daylight, 71% under lights). The other views manage 68% to 72%. Those labels are counted here and used nowhere else.
- Lying is the hard one: only 50% of it is in view, against over 90% for every other behaviour.
- A camera that answered perfectly but only for cows in view could score at most 0.928. That is a diagnostic, not a ceiling for a system that remembers.
- 61% of out-of-sight time comes from stretches longer than half an hour. The longest is 131 minutes. Bridging a few missed frames is not enough; the system has to remember.

![By view](../reports/plots/audit_visible_by_view.png)

![By cow](../reports/plots/audit_visible_by_cow.png)

Blank cells: that cow never did it.

![Hidden stretches](../reports/plots/audit_hidden.png)

## Behaviours and size

- Licking is rare and uneven: some cows never lick, and it happens mostly under artificial light. Its score rests on few examples.
- A cow's box is 181 pixels long at the median in the 1080p picture and 60 at 360p.

![Minutes per cow](../reports/plots/audit_minutes_by_cow.png)

![By lighting](../reports/plots/audit_light.png)

![Cow size](../reports/plots/audit_cow_size.png)

Labelled example frames are drawn to `reports/local/audit/` (research footage, local only).
