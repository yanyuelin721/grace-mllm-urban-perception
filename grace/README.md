# GRACE Calibration

## Extract Visual Embeddings

```bash
python grace/extract_embeddings.py \
  --image-dir data/composites \
  --output-csv data/outputs/dinov2_vitb14_embeddings.csv
```

The reference backbone is `dinov2_vitb14`. The top and bottom 20% of current
human anchors define target-specific high-score and low-score prototypes.

## Prepare the Base Table

```bash
python grace/prepare_grace_table.py \
  --aggregated-scores data/outputs/image_level_scores.csv \
  --human-reference data/human_reference.csv \
  --semantic-evidence data/outputs/sam3_semantic/sam3_semantic_sei_results.csv \
  --output-csv data/grace_table.csv
```

The preparation script accepts `semantic_SEI_0_10`, renames it to `SEI_sem`,
and computes `Conflict_SEI = abs(pred_SEI - SEI_sem)`.

## Run Calibration

```bash
python grace/run_grace.py \
  --base-table data/grace_table.csv \
  --embeddings data/outputs/dinov2_vitb14_embeddings.csv \
  --train-split data/anchor_splits/anchors_100.csv \
  --test-split data/anchor_splits/fixed_test.csv \
  --target SEI \
  --output-dir data/outputs/grace_sei
```

Run separately for each model and target. Supply `subregion` for each training
anchor. An optional `fold` column restores a saved spatial partition. Otherwise
the runner uses five-fold GroupKFold on the sorted anchor names. Each outer
training subset must itself span at least five subregions for inner cross-fitting.
The default output reports the no-gate score (`F`), the base and structural branch
scores (`B` and `S`), their fitted weight (`g`), and the final GRACE score
(`corrected_score`). Use `--no-gate` for the comparison in Supplementary Note 11.

The output directory contains `predictions.csv`, `metrics.json`, `run_metadata.json` and `grace_calibrator.joblib`.
