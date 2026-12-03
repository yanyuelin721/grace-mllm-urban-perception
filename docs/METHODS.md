# Methods

## MLLM Scoring

The scoring CLI requests SEI, C and Q together and defaults to three runs per image.

For each image and dimension, aggregation uses the mean of the available
successful runs. It also records the successful run count, sample standard
deviation and coefficient of variation. See the [reference configuration](METHOD_OVERVIEW.md)
for the scoring and calibration defaults.

## Semantic Conflict

The semantic SEI input is a 0-10 structural enclosure score derived from SAM3
evidence. The directional and absolute conflicts are:

```text
conflict = raw_SEI - semantic_SEI
absolute_conflict = abs(raw_SEI - semantic_SEI)
```

GRACE uses absolute conflict as a calibration feature.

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
fitting, and branch weight selection use anchors only. Test rows are transformed using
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

## Structural evidence gate

The first-stage score F is the raw score plus the predicted residual, clipped
to [0, 10]. Two Ridge branches predict the remaining error. Both use F, the
three raw scores from the same MLLM, and a DINOv2 embedding. The structural
branch also uses five enclosure indicators, lower-image ground proportion and
green view. Both branches preserve the direction of the first-stage residual.

Five-fold spatial cross-fitting on training anchors supplies out-of-fold
branch scores B and S. GRACE chooses the weight g in [0, 1] that minimizes
anchor mean absolute error and applies it to every evaluation image for this
model, target and anchor budget:

```text
calibrated_score = B + g * (S - B)
```

For each outer anchor fold, inner spatial cross-fitting supplies first-stage
scores on the remaining anchors. Fit both branches on those scores and predict
the outer held-out anchors. Pool outer predictions to choose g. Finally refit
the branches on pooled out-of-fold F and fit the first-stage model on all
anchors. Branch inputs other than the embedding are median-imputed and
standardized within the respective training set. Each branch uses alpha 1.
