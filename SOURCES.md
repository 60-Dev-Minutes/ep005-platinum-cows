# Sources, licences and restrictions

| Item | Pin | Licence | Used for |
|---|---|---|---|
| [MmCows dataset](https://huggingface.co/datasets/neis-lab/mmcows) (Vu et al., NeurIPS 2024 D&B) | `310667084905487154b66b2fe5fbaa992cf55e3a` | CC BY-NC-SA 4.0 | camera 1 imagery, human labels, UWB + head direction, authors' RGB predictions |
| [Authors' code](https://github.com/neis-lab/mmcows) | `ccb44ba7c260059eae37bff5d6e96eee0992b790` | MIT (their code); it vendors Ultralytics YOLOv8, AGPL-3.0 | split boundaries (copied to `configs/official_split_s2.json`), scorers, wearable baseline |
| Authors' UWB+HD forests | `sensor_model_weights.zip` at the dataset pin | CC BY-NC-SA 4.0 (dataset repository) | verification only |
| Ultralytics 8.4.251 + `yolo11s.pt` (COCO) | release v8.4.0 | AGPL-3.0 | cow detector starting point |
| timm `convnext_tiny.in12k_ft_in1k` | via Hugging Face Hub | Apache-2.0 | crop network starting point |
| timm `vit_small_patch14_reg4_dinov2.lvd142m` | via Hugging Face Hub | Apache-2.0 | second attempt only: starting point of the vision transformer |
| Paper | [abstract page](https://papers.nips.cc/paper/2024/hash/6d8f3f71b22f9d2e9320d7bdb73acea7-Abstract-Datasets_and_Benchmarks_Track.html) | authors | Table 3 thresholds, protocol text |

**Fetched after the verdict, same camera, same pin and licence, used by the second attempt only:**
- the 1, 2 and 4 seconds before each decision on 25 July (12.8 GB, `data/manifests/burst.csv`);
- twelve days without labels, 22 July to 3 August except 25 July: three of them at one frame a minute, nine at one frame every
  three minutes (6.1 GB, `data/manifests/days.csv`). Training uses one frame every three minutes from all twelve;
- about 3 GB of full-resolution pictures from the same camera, for the trial with labels by a large vision model (Claude Opus 5.6).
  Only the cut-outs shown to it were kept, on the laptop.

**Not used:** cow gallery, pre-cropped boxes, authors' vision weights, ankle data, and the imagery of other cameras. Their
labels and published predictions are read only by the paper reproduction, and their boxes are counted in `docs/AUDIT.md`.

**Changes made to the data:** camera-1 frames are resized, padded and recompressed; boxes are converted to
that canvas; labels are joined at frame times. Nothing is redistributed.

**How integrity was checked:** archives store members uncompressed, so only the needed members were fetched
by HTTP range from the pinned revision. Each was checked against the archive's CRC32 and hashed with SHA-256
(`data/manifests/*.csv`: URL, revision, bytes, CRC32, SHA-256, licence, role). Because whole archives were
not downloaded, the published whole-archive SHA-256 digests could **not** be checked.

## Before anything is monetised
- MmCows is **NonCommercial**. A monetised episode showing its footage, or footage derived from it, needs
  written permission from the authors (NEIS Lab, Purdue). ShareAlike applies to adapted media.
- Models trained here are derived from NC data. Treat the weights as non-commercial research artefacts.
- Ultralytics is AGPL-3.0: a shipped or hosted product needs AGPL compliance or a commercial licence.
- Two things contain no research imagery and are the fallback for video: `python -m cowcam demo --synthetic`, and the drawn
  cut of the before-and-now video (`python -m cowcam.promo drawn`). The drawn cut still acts out answers about MmCows
  footage, so credit the dataset, and mention that cut too when asking the authors about monetised use.
- This repository is public, so it holds code, configs and aggregate results only: no frames, labels or weights.
