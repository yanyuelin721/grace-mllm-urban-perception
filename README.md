# GRACE-MLLM Urban Perception

Python code for scoring four-view streetscapes on three dimensions: spatial enclosure intensity (SEI), pedestrian comfort (C), and spatial quality (Q). Gated Residual Anchor Calibration with Evidence Guidance (GRACE) calibrates each model's scores against human ratings at selected locations.

## Installation

From the repository root, install the package with Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

For DINOv2 embedding extraction or SAM3 segmentation, install the corresponding extra with `pip install -e '.[embeddings]'` or `pip install -e '.[semantic]'`. The SAM3 runner also needs a local SAM3 installation and checkpoint.

## Workflow

| Step | Inputs and outputs |
|---|---|
| [Score the images](mllm/README.md) | Score each four-view composite on a 0–10 scale. Aggregate successful runs by image. |
| [Measure enclosure](sam3/README.md) | Segment the same composites with SAM3 to derive enclosure indicators and a semantic SEI score. |
| [Select anchors](anchors/README.md) | Use coordinates, raw scores, semantic SEI and run-to-run variation to select an ordered anchor list and define the fixed test set. |
| [Calibrate scores](grace/README.md) | Extract DINOv2 embeddings, join the score and evidence tables, and fit GRACE separately for each model and dimension. |

The study images, ratings, anchor assignments and predictions are not distributed with the code. See [table formats](docs/DATA_FORMATS.md) for the input columns and [methods](docs/METHODS.md) for the calibration equations.

[MIT license](LICENSE) · [Citation](CITATION.cff)
