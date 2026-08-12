# Methods

## MLLM Scoring

Each four-view composite is scored three times under the same rubric, prompt,
and model settings. For image `i`, dimension `d`, and repeated run `r`, the
run-averaged raw score is:

```text
raw_score(i, d) = mean(score(i, d, r)), for r in {1, 2, 3}
```

Run-level standard deviation and coefficient of variation are retained as
repeated-run stability evidence.

## Semantic Conflict

The semantic SEI input is a 0-10 structural enclosure score derived from SAM3
evidence. The directional and absolute conflicts are:

```text
conflict = raw_SEI - semantic_SEI
absolute_conflict = abs(raw_SEI - semantic_SEI)
```

GRACE uses absolute conflict as the calibration feature. Directional conflict
can be retained for interpretation.

## Residual Objective

For each target `d` in `SEI`, `C`, and `Q`, GRACE fits a separate model:

```text
residual = local_human_reference_rating - raw_MLLM_score
predicted_residual = Ridge(evidence_features)
```

The 17 residual features are:

```text
raw_score, target_sd, target_cv, semantic_SEI, absolute_conflict,
sim_high, sim_low, sim_gap, prototype_ambiguity,
raw_score^2, sim_gap^2, absolute_conflict^2, target_sd^2,
raw_score*sim_gap, raw_score*absolute_conflict,
sim_gap*absolute_conflict, raw_score*target_sd
```

Median imputation, standardization, visual prototype construction, Ridge
fitting, and gate thresholds use anchors only. Test rows are transformed using
the fitted anchor-only objects.

## Visual Prototypes

Within the current anchor set, the top 20% and bottom 20% of local human
reference ratings define high and low groups. L2-normalized mean DINOv2
embeddings define `high_prototype` and `low_prototype`.

```text
sim_high = cosine(image_embedding, high_prototype)
sim_low = cosine(image_embedding, low_prototype)
sim_gap = sim_high - sim_low
prototype_ambiguity = 1 - abs(sim_gap)
```

## Reliability Gate

The prototype signal is `abs(sim_gap)`. Each gate signal is normalized with the
5th and 95th percentiles fitted on anchors and clipped to 0-1. The prototype
gate and uncertainty gate are mapped to 0.30-0.90. The uncertainty gate uses
available normalized components from target SD, target CV, absolute semantic
conflict, and prototype ambiguity.

```text
gate = clip(0.6 * prototype_gate + 0.4 * uncertainty_gate, 0.30, 0.90)
calibrated_score = clip(raw_score + gate * predicted_residual, 0, 10)
```

At least two uncertainty components must be available. The optional no-gate
diagnostic sets `gate = 1.0` and is not the main GRACE setting.

