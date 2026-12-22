# Episode outline: can a NZ$50 camera replace a smart cow collar?

*Simulation on research footage. Numbers from `reports/metrics.json`; examples picked after scoring by fixed rules (`cowcam/reel.py`).*

## Cold open (0:00-0:10)
Paused frame, cow 5 at 17:22:56 (human: lying, camera: lying, collar: standing). The collar and the camera disagree. Ask the viewer to guess, then reveal the human label.

## The question (0:10-0:20)
One fixed camera, sixteen cows, and no help from the collars ten of them wear. Can it tell which cow did what, and for how long, as well as a research-grade neck sensor?

## The rules (0:20-0:40)
- One camera, chosen before any modelling. Its picture is degraded to a 1080p budget profile before anything sees it.
- Five time-based folds from the dataset authors. Every cow counts at every frame, even when she is out of view.
- The camera has to name the cow before it is scored on her behaviour.
- Medals use the paper's published numbers: Bronze 0.554, Silver 0.632, Gold 0.737. Platinum also needs a paired win over the collar.

## Build montage (0:40-1:10)
Detector, then identity and behaviour network, then a causal identity filter, then a behaviour model that remembers the last minute and keeps a bounded guess for cows out of sight.

## The failure (1:10-1:25)
cow 11 at 19:37:11 (human: feeding, head down, camera: lying). The camera was confident and wrong.

## The ordinary case (1:25-1:35)
cow 4 at 17:59:11 (human: standing, camera: standing, collar: standing). Everyone agrees, which is what most of the day looks like.

## The scorecard (1:35-2:00)
- Camera, all 16 cows: **0.696**. Paired ten cows: camera **0.701**, collar **0.737** (difference -0.036, 95% interval -0.055 to -0.017).
- Tier: **Silver**. Platinum: not met.
- Where the camera wins: walking (0.41 against 0.07). Where it loses most: licking (0.61 against 0.86).
- 33% of answers were inferred while the cow was out of sight; 80% of visible cow-times were identified correctly.

## Close
What the evidence lets us replace today, and the field test that would settle it (`docs/FIELD_TEST.md`).

## Recording
- `python -m cowcam.reel` writes `reports/local/reel/reel.mp4` and `poster.png`. They contain research footage: local use only; CC BY-NC-SA.
- Shareable version: `COWCAM_HOME=runs/synthetic python -m cowcam.reel` (drawn shapes, no score).
- Live: `python -m cowcam demo`, then use N (next disagreement), R (reveal), V (native/budget), S (scorecard), space (play).
