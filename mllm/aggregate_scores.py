#!/usr/bin/env python3
"""Aggregate three repeated MLLM calls into image-level scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from grace_mllm.mllm import aggregate_repeated_scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    rows = pd.read_csv(args.input_csv, encoding="utf-8-sig")
    aggregated = aggregate_repeated_scores(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    aggregated.to_csv(args.output_csv, index=False, encoding="utf-8")
    print(f"Wrote {len(aggregated)} image-level rows to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
