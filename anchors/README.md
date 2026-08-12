# Human-Anchor Selection

This folder contains the spatially stratified and evidence-aware selection stage.
It creates an ordered master anchor list, nested anchor budgets, and a fixed test
set without using human-reference target values.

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
  --input-csv /path/to/private/candidates.csv \
  --output-dir /path/to/private/anchor_splits \
  --k 12 \
  --master-size 500
```

The selector combines spatial coverage with representative, high-conflict,
raw-score, semantic-score, combined-perception, and instability evidence
buckets. Smaller budgets are nested prefixes of the master list. The fixed test
contains candidates outside the complete master anchor list.

Human ratings must be added only after anchor membership has been fixed.

