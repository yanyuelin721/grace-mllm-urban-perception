# Local SAM3 Semantic Segmentation

The runner loads a local SAM3 installation, checkpoint and tokenizer to measure
streetscape enclosure from four-view composites.

## Expected Local Imports

The local deployment must provide:

```python
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model
```

## Environment Check

```bash
python sam3/run_sam3_semantic_sei.py \
  --image-dir data/composites \
  --output-dir data/outputs/sam3_semantic \
  --repo-dir /path/to/local/sam3/repository \
  --checkpoint /path/to/local/sam3/checkpoint.pt \
  --bpe-path /path/to/local/sam3/bpe_simple_vocab_16e6.txt.gz \
  --check-env
```

## Run Segmentation

```bash
python sam3/run_sam3_semantic_sei.py \
  --image-dir data/composites \
  --output-dir data/outputs/sam3_semantic \
  --repo-dir /path/to/local/sam3/repository \
  --checkpoint /path/to/local/sam3/checkpoint.pt \
  --bpe-path /path/to/local/sam3/bpe_simple_vocab_16e6.txt.gz \
  --device cuda
```

The runner segments sky, built boundaries, ground and canopy. It exports
`ground_ratio` (ground fraction in the lower half of the image) and
`green_view` (canopy fraction in the upper two-thirds) alongside semantic SEI.

Raw inference is append-only and resumable. Use `--normalize-only` to regenerate
the normalized table without loading SAM3. Masks, overlays, and prompt metadata
are optional outputs.

## Enclosure indicators

```text
R_sky        = 1 - upper-image sky ratio
R_boundary   = hard-boundary pixels / valid pixels
R_continuity = mean left/right boundary-strip continuity
R_HW         = boundary-height proxy / (ground-width proxy + 0.001)
R_canopy     = upper-image canopy ratio
```

For each indicator, successful rows are clipped at the 1st and 99th
percentiles and min-max normalized. The five normalized values are averaged:

```text
semantic_SEI = mean(S_sky, S_boundary, S_continuity, S_HW, S_canopy)
semantic_SEI_0_10 = 10 * semantic_SEI
```
