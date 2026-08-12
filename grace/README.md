# GRACE Calibration

This folder contains DINOv2 visual evidence preparation, GRACE input assembly,
and target-specific residual calibration.

## Contents

- `extract_embeddings.py`: L2-normalized DINOv2 embeddings.
- `prepare_grace_table.py`: merges MLLM, human-reference, and semantic tables.
- `run_grace.py`: fits and applies one SEI, C, or Q calibrator.

## Extract Visual Embeddings

```bash
python grace/extract_embeddings.py \
  --image-dir /path/to/private/composites \
  --output-csv /path/to/private/outputs/dinov2_vitb14_embeddings.csv
```

The reference backbone is `dinov2_vitb14`. The top and bottom 20% of current
human anchors define target-specific high-score and low-score prototypes.

## Prepare the Base Table

```bash
python grace/prepare_grace_table.py \
  --aggregated-scores /path/to/private/outputs/image_level_scores.csv \
  --human-reference /path/to/private/human_reference.csv \
  --semantic-evidence /path/to/private/outputs/sam3_semantic/sam3_semantic_sei_results.csv \
  --output-csv /path/to/private/grace_table.csv
```

The preparation script accepts `semantic_SEI_0_10`, renames it to `SEI_sem`,
and computes `Conflict_SEI = abs(pred_SEI - SEI_sem)`.

## Run Calibration

```bash
python grace/run_grace.py \
  --base-table /path/to/private/grace_table.csv \
  --embeddings /path/to/private/outputs/dinov2_vitb14_embeddings.csv \
  --train-split /path/to/private/anchor_splits/anchors_100.csv \
  --test-split /path/to/private/anchor_splits/fixed_test.csv \
  --target SEI \
  --output-dir /path/to/private/outputs/grace_sei
```

Run the command separately for SEI, C, and Q. GRACE fits anchor-only medians,
scaling, prototypes, Ridge regression, and gate quantiles. The fixed test is
transformed without refitting. Use `--no-gate` only as a full-residual diagnostic.

Generated predictions, metrics, metadata, and serialized calibrators must remain
outside the repository.

