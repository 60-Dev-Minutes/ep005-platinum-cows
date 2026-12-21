# Plan

1. **Evidence**: pinned selective fetch, manifests, audit. 
2. **Trust the ruler**: scorer with hand-computed fixtures; reproduce RGBs and UWB+HD with the authors' code.
3. **Budget camera**: one-way degradation to 1080p JPEG q75 before anything else reads a pixel.
4. **Vision**: per-fold cow detector; one crop network with identity and behaviour heads; causal identity filter;
   causal behaviour model with explicit, expiring inference for unseen cows.
5. **Freeze**: hash recipe, seeds, candidates and selection rule (`configs/frozen.json`) before any test prediction.
6. **Test once**: predictions made in a sandbox that cannot read labels or sensors, then scored.
7. **Explain**: verdict, uncertainty, farmer minutes, stress tests, dense pilot, demo, episode outline.

Order of sacrifice if resources run short: stress retraining, dense pilot, native control, polish. Never the five folds.
