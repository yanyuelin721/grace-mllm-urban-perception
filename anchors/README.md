# Human-Anchor Selection

In the study, GPT-5.4 Mini supplied the raw scores and run-to-run variability used to select anchors. All six models used the same ordered list of 500 anchors. Each budget used the first entries in that list, and all budgets were evaluated on the same 1,289 locations outside it.

## Required Candidate Fields

```text
image_name, longitude, latitude,
pred_SEI, pred_C, pred_Q,
SEI_sd, C_sd, Q_sd,
SEI_sem
```

Tables containing `manual_*` columns are rejected to prevent target leakage.

## Run Selection

```bash
python anchors/select_anchors.py \
  --input-csv data/candidates.csv \
  --output-dir data/anchor_splits \
  --k 12 \
  --master-size 500
```

The selector combines spatial coverage with representative, high-conflict,
raw-score, semantic-score, combined-perception, and instability evidence
buckets.
