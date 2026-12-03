#!/usr/bin/env python3
"""Merge score, human-reference, and semantic tables for GRACE."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def unique_table(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if "image_name" not in frame:
        raise ValueError(f"{label} must contain image_name")
    if frame["image_name"].duplicated().any():
        raise ValueError(f"{label} contains duplicate image_name values")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregated-scores", type=Path, required=True)
    parser.add_argument("--human-reference", type=Path, required=True)
    parser.add_argument("--semantic-evidence", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    scores = unique_table(args.aggregated_scores, "Aggregated score table")
    human = unique_table(args.human_reference, "Human-reference table")
    semantic = unique_table(args.semantic_evidence, "Semantic-evidence table")
    if "SEI_sem" not in semantic and "semantic_SEI_0_10" in semantic:
        semantic = semantic.rename(columns={"semantic_SEI_0_10": "SEI_sem"})
    human_columns = ["image_name", "manual_SEI", "manual_C", "manual_Q"]
    semantic_columns = ["image_name", "SEI_sem"]
    structure = ["S_sky", "S_boundary", "S_continuity", "S_HW", "S_canopy", "ground_ratio", "green_view"]
    semantic_columns += [column for column in structure if column in semantic]
    required_human = set(human_columns)
    required_semantic = set(semantic_columns)
    if missing := sorted(required_human - set(human.columns)):
        raise ValueError(f"Human-reference table is missing columns: {missing}")
    if missing := sorted(required_semantic - set(semantic.columns)):
        raise ValueError(f"Semantic-evidence table is missing columns: {missing}")

    merged = scores.merge(human[human_columns], on="image_name", how="left", validate="one_to_one")
    merged = merged.merge(semantic[semantic_columns], on="image_name", how="left", validate="one_to_one")
    merged["Conflict_SEI"] = (
        pd.to_numeric(merged["pred_SEI"], errors="coerce")
        - pd.to_numeric(merged["SEI_sem"], errors="coerce")
    ).abs()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output_csv, index=False, encoding="utf-8")
    print(f"Wrote {len(merged)} rows to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
