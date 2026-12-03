# MLLM Scoring

The scoring CLI requests SEI, comfort and spatial quality in one call per run.

## Contents

- `score_images.py`: resumable OpenAI-compatible batch scoring.
- `aggregate_scores.py`: image-level means and repeated-run stability.
- `rubrics/`: English rating definitions used to build the system prompt.
- `configs/models.example.json`: example provider and model identifiers.

## Input Images

Each image should combine views in the order 0, 90, 180, and 270 degrees.
A 2048 x 512 pixel horizontal composite is recommended. Filenames may use the
form `longitude_latitude.ext`, but any unique filename is accepted.

## Score Images

```bash
export OPENROUTER_API_KEY="your_key"
python mllm/score_images.py \
  --image-dir data/composites \
  --output-csv data/outputs/raw_scores.csv \
  --model openai/gpt-4o-mini
```

The default configuration uses three independent calls, temperature 0.4, a
90-second timeout, up to five attempts, and four workers. Successful image/run pairs
are skipped during later runs.

## Aggregate Repeated Calls

```bash
python mllm/aggregate_scores.py \
  --input-csv data/outputs/raw_scores.csv \
  --output-csv data/outputs/image_level_scores.csv
```

The output contains `pred_SEI`, `pred_C`, `pred_Q`, target-specific SD and CV,
and the successful run count.
