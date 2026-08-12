#!/usr/bin/env python3
"""Create nested human-anchor sets without using human ratings."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from grace_mllm.anchors import DEFAULT_BUDGETS, nested_anchor_sets, prepare_candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-init", type=int, default=20)
    parser.add_argument("--master-size", type=int, default=500)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    args = parser.parse_args()

    source = pd.read_csv(args.input_csv, encoding="utf-8-sig")
    candidates = prepare_candidates(
        source, k=args.k, random_state=args.random_state, n_init=args.n_init
    )
    master, nested, fixed = nested_anchor_sets(
        candidates,
        master_size=args.master_size,
        budgets=tuple(args.budgets),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    master.to_csv(args.output_dir / "master_anchors.csv", index=False, encoding="utf-8")
    for budget, frame in nested.items():
        frame.to_csv(args.output_dir / f"anchors_{budget}.csv", index=False, encoding="utf-8")
    fixed[["image_name"]].to_csv(
        args.output_dir / "fixed_test.csv", index=False, encoding="utf-8"
    )
    print(f"Master anchors: {len(master)}")
    print(f"Fixed test: {len(fixed)}")
    print(f"Output directory: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
