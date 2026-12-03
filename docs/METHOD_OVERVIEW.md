# Reference configuration

- Four-view composite order: 0, 90, 180, and 270 degrees.
- Recommended composite size: 2048 x 512 pixels.
- Score ranges: SEI/C/Q in 0-10.
- Default scoring schedule: three runs per image.
- Temperature 0.4, timeout 90 seconds, up to five attempts, four workers.
- Twelve coordinate-based spatial subregions for anchor selection.
- Nested anchor budgets: 50, 60, 70, 80, 90, 100, 150, 200, 250, 300, 400, 500.
- Reference calibration budget: 100 anchors.
- Fixed test: all candidates outside the 500-image master anchor list.
- DINOv2 backbone: `dinov2_vitb14`, 768-dimensional embeddings.
- High/low prototypes: top and bottom 20% of the current anchor set.
- Residual model: Ridge regression with alpha 10.
- Final score: `B + g * (S - B)`, using two direction-constrained Ridge branches and a spatially cross-fitted MAE-minimizing weight.
- No-gate diagnostic: F = clip(raw score + predicted residual, 0, 10).

See [methods](METHODS.md) for the fitted models and branch weight.
