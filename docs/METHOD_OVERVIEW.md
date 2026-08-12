# Method Overview

GRACE-MLLM Urban Perception is organized as a modular workflow. Each component
can be used independently or as part of the full calibration pipeline.

| Method component | Implementation |
|---|---|
| Streetscape perception rubrics and prompts | `mllm/` and `grace_mllm.mllm` |
| MLLM scoring and repeated-run aggregation | `grace_mllm.mllm` |
| Local SAM3 semantic segmentation and semantic SEI | `sam3/run_sam3_semantic_sei.py` |
| Evidence-aware human-anchor selection | `grace_mllm.anchors` |
| Residual calibration and adaptive gating | `grace_mllm.grace` |

## Terminology

- **Machine urban perception**: MLLM-generated perceptual judgements produced
  under a predefined streetscape perception rubric.
- **Local human reference rating**: a local reference-scale score used for
  auditing and calibration.
- **GRACE**: Gated Residual Anchor Calibration with Evidence Guidance.
- **SEI**: spatial enclosure intensity.
- **C**: comfort.
- **Q**: spatial quality.

## Reference Configuration

- Four-view composite order: 0, 90, 180, and 270 degrees.
- Recommended composite size: 2048 x 512 pixels.
- Score ranges: SEI/C/Q in 0-10.
- Three independent MLLM calls per image.
- Temperature 0.4, timeout 90 seconds, five retries, four workers.
- Twelve coordinate-based spatial subregions for anchor selection.
- Nested anchor budgets: 50, 60, 70, 80, 90, 100, 150, 200, 250, 300, 400, 500.
- Default calibration budget: 100 anchors.
- Fixed test: all candidates outside the 500-image master anchor list.
- DINOv2 backbone: `dinov2_vitb14`, 768-dimensional embeddings.
- High/low prototypes: top and bottom 20% of the current anchor set.
- Residual model: Ridge regression with alpha 10.
- Final gate: `clip(0.6 * prototype_gate + 0.4 * uncertainty_gate, 0.30, 0.90)`.
- No-gate diagnostic: gate fixed to 1.0.

The repository contains implementation code and documentation only. It does
not distribute images, ratings, embeddings, geographic records, or results.
