# Field test plan: a real NZ$50 camera on a New Zealand farm

The simulation cannot test optics, night vision, weather, real compression, mounting, or a different herd. This plan does.

**Hardware (prices to be confirmed at purchase; none of this was bought).**
- One 1080p PoE or Wi-Fi camera in the ~NZ$50 class, with IR night mode.
- A local recorder or mini PC. The pipeline ran on an Apple M4 Max; benchmark an N100-class box or a Jetson Orin Nano for real-time 1/15 Hz.
- Power and a weatherproof mount. Record the full installed cost separately from the camera price.

**Design.**
1. Two farms, one of them new to the model. Two weeks each, covering day, night and rain.
2. Matched reference: 10 cows with commercial or research neck collars (UWB/accelerometer) logging on the same NTP clock.
   Put a visible clock in the frame at install to measure camera clock drift.
3. Independent human review: two annotators label stratified 15 s samples from the recordings (at least 2,000 cow-times per
   farm, enriched for drinking, licking and walking). Measure agreement (Cohen's kappa) before scoring anything.
4. Enrolment: 20 minutes of footage per new cow for identity. Report accuracy with and without collar or tag cues visible.
5. Freeze everything before the second farm. Score with this repository's `score.py` and paired block bootstrap, per farm.
6. Report the cost per cow per year for camera, compute, power and annotation, against the collar price.

**Go / no-go.** The camera replaces the collar for a behaviour only if its per-behaviour F1 lower bound beats the collar's
on both farms, and the farmer-minute error is within the collar's error.
