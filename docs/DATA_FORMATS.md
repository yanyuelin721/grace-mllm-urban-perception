# Data Formats

## Raw MLLM Output

Each scoring record identifies an image and run. Aggregation keeps the latest successful record for each pair.

| Column | Description |
|---|---|
| `image_name` | Unique image filename. |
| `longitude`, `latitude` | Parsed from `longitude_latitude.ext` when available; otherwise blank. |
| `run_id` | Run identifier (defaults: 1, 2, 3). |
| `enclosure_score` | Raw MLLM SEI score in 0-10. |
| `comfort_score_C` | Raw MLLM comfort score in 0-10. |
| `quality_score_Q` | Raw MLLM spatial-quality score in 0-10. |
| `status` | `success` or `failed`. |
| `error_message` | Empty on success; diagnostic text on failure. |

## Image-Level Aggregated Scores

`aggregate_scores.py` writes:

```text
image_name, longitude, latitude, success_run_count,
pred_SEI, SEI_sd, SEI_cv,
pred_C, C_sd, C_cv,
pred_Q, Q_sd, Q_cv
```

## GRACE Base Table

One row per image is required. Column names are fixed:

```text
image_name, longitude, latitude,
manual_SEI, manual_C, manual_Q,
pred_SEI, pred_C, pred_Q,
SEI_sd, SEI_cv, C_sd, C_cv, Q_sd, Q_cv,
SEI_sem, Conflict_SEI, S_sky, S_boundary, S_continuity, S_HW, S_canopy, ground_ratio, green_view
```

`manual_*` is required for anchor rows and optional for prediction-only rows.
`Conflict_SEI` is the absolute conflict `abs(pred_SEI - SEI_sem)`. The full
GRACE configuration requires semantic evidence; missing feature values
are imputed from anchor-only medians.

## SAM3 Semantic Output

`run_sam3_semantic_sei.py` writes a resumable raw metric table and a normalized
semantic SEI table. The normalized table contains:

```text
image_name, longitude, latitude, width, height, valid_pixels,
P_sky_upper,
R_sky, R_boundary, R_continuity, R_HW, R_canopy,
S_sky, S_boundary, S_continuity, S_HW, S_canopy,
ground_ratio, green_view, semantic_SEI, semantic_SEI_0_10,
status, error_message
```

`semantic_SEI_0_10` can be supplied to `prepare_grace_table.py`; the preparation
script renames it to `SEI_sem` automatically.

## DINOv2 Embeddings

```text
image_name, emb_000, emb_001, ..., emb_767
```

The extractor writes L2-normalized embeddings.

## Anchor and Fixed-Test Splits

The manuscript method requires `subregion` for the anchors. The anchor selector
supplies it. An optional `fold` column specifies five folds, keeping each
subregion intact.

Each split table must contain an `image_name` column. Human anchor selection
outputs may also contain selection order, spatial subregion, evidence bucket,
and selection reason. The fixed test must exclude every image in the 500-image
master anchor list.
