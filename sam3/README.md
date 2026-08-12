# Local SAM3 Semantic Segmentation

This folder contains only the semantic segmentation and semantic SEI workflow.
SAM3 source code, checkpoints, tokenizer assets, and deployment environments are
not distributed. Users must deploy SAM3 locally and pass local paths to the
runner.

## Expected Local Imports

The local deployment must provide:

```python
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model
```

## Environment Check

```bash
python sam3/run_sam3_semantic_sei.py \
  --image-dir /path/to/private/composites \
  --output-dir /path/to/private/outputs/sam3_semantic \
  --repo-dir /path/to/local/sam3/repository \
  --checkpoint /path/to/local/sam3/checkpoint.pt \
  --bpe-path /path/to/local/sam3/bpe_simple_vocab_16e6.txt.gz \
  --check-env
```

## Run Segmentation

```bash
python sam3/run_sam3_semantic_sei.py \
  --image-dir /path/to/private/composites \
  --output-dir /path/to/private/outputs/sam3_semantic \
  --repo-dir /path/to/local/sam3/repository \
  --checkpoint /path/to/local/sam3/checkpoint.pt \
  --bpe-path /path/to/local/sam3/bpe_simple_vocab_16e6.txt.gz \
  --device cuda
```

The runner segments sky, hard boundaries, ground-related openness, and canopy.
It computes `R_sky`, `R_boundary`, `R_continuity`, `R_HW`, and `R_canopy`, then
applies percentile clipping and dataset-level normalization. The final
`semantic_SEI_0_10` field is the semantic evidence consumed by GRACE.

Raw inference is append-only and resumable. Use `--normalize-only` to regenerate
the normalized table without loading SAM3. Masks, overlays, and prompt metadata
are optional private debugging outputs.

