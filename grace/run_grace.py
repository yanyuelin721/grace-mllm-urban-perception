#!/usr/bin/env python3
"""Fit one target-specific GRACE calibrator and predict a fixed test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from grace_mllm.grace import GRACECalibrator, StructureWeightedGRACE, evaluate_predictions


def read_names(path: Path) -> list[str]:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if "image_name" not in frame:
        raise ValueError(f"Split file must contain image_name: {path}")
    return frame["image_name"].dropna().astype(str).tolist()


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-table", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, required=True)
    parser.add_argument("--test-split", type=Path, required=True)
    parser.add_argument("--target", choices=["SEI", "C", "Q"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--prototype-ratio", type=float, default=0.20)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--legacy-gate", action="store_true", help="Use the earlier hybrid reliability gate")
    modes.add_argument("--no-gate", action="store_true", help="Diagnostic only")
    args = parser.parse_args()

    base = pd.read_csv(args.base_table, encoding="utf-8-sig")
    embeddings = pd.read_csv(args.embeddings, encoding="utf-8-sig")
    train_names = read_names(args.train_split)
    test_names = read_names(args.test_split)
    overlap = sorted(set(train_names) & set(test_names))
    if overlap:
        raise ValueError(f"Train/test overlap detected: {overlap[:5]}")

    method = GRACECalibrator
    if not (args.legacy_gate or args.no_gate):
        method = StructureWeightedGRACE
        split = pd.read_csv(args.train_split, encoding="utf-8-sig").set_index("image_name")
        if split.index.has_duplicates:
            raise ValueError("Duplicate image_name in anchor split")
        for field in ("subregion", "fold"):
            if field in split:
                base[field] = base.image_name.map(split[field])
        if "subregion" not in base:
            raise ValueError("Provide subregion in the anchor split or base table")
    calibrator = method(
        args.target, alpha=args.alpha, prototype_ratio=args.prototype_ratio
    ).fit(base, embeddings, train_names)
    predictions = calibrator.predict(base, embeddings, test_names, no_gate=args.no_gate)
    metrics = evaluate_predictions(predictions)
    metadata = calibrator.metadata()
    metadata["no_gate_diagnostic"] = bool(args.no_gate)
    metadata["test_count"] = len(test_names)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_dir / "predictions.csv", index=False, encoding="utf-8")
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(json_ready(metrics), handle, indent=2)
    with (args.output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(json_ready(metadata), handle, indent=2)
    joblib.dump(calibrator, args.output_dir / "grace_calibrator.joblib")
    print(json.dumps(json_ready(metrics), indent=2))
    print(f"Output directory: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

