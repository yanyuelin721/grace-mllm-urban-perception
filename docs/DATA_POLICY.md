# Data Policy

This code release intentionally contains no research data or result data.

## Excluded Materials

- Original or stitched street-view images.
- Geographic coordinates and sampling-point tables.
- Individual or averaged human reference ratings.
- Raw or aggregated MLLM outputs.
- SAM3 masks and semantic indicator outputs.
- DINOv2 embeddings.
- Human-anchor lists and fixed-test membership.
- GRACE predictions, metrics, trained models, plots, and generated figures.

These exclusions protect data-provider terms, participant information,
location-sensitive records, and unpublished experimental outputs. The source
code operates on user-supplied private paths and writes generated artifacts
outside the repository.

## User Responsibilities

Users must confirm that they have the right to collect, process, store, and
publish any image or rating data used with this software. Street-view imagery
may be subject to platform-specific licenses, privacy requirements, and local
law. Do not commit credentials, images, coordinates, ratings, or generated
results to a public fork.

The repository-wide `.gitignore` blocks common image, table, embedding,
checkpoint, and output formats. Run `python tools/audit_release.py` before
every public release.
