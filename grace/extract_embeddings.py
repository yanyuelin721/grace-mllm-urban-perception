#!/usr/bin/env python3
"""Extract DINOv2 embeddings for private four-view composite images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grace_mllm.grace import SUPPORTED_BACKBONES, extract_dinov2_embeddings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--backbone", choices=sorted(SUPPORTED_BACKBONES), default="dinov2_vitb14")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--resize-width", type=int, default=518)
    parser.add_argument("--resize-height", type=int, default=126)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    summary = extract_dinov2_embeddings(
        image_dir=args.image_dir,
        output_csv=args.output_csv,
        backbone=args.backbone,
        device=args.device,
        batch_size=args.batch_size,
        resize_width=args.resize_width,
        resize_height=args.resize_height,
        checkpoint_every=args.checkpoint_every,
        force=args.force,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
