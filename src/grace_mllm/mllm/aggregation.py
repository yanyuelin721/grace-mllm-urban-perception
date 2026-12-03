"""Aggregate repeated MLLM calls into image-level scores and stability evidence."""

from __future__ import annotations

import numpy as np
import pandas as pd


SCORE_MAPPING = {
    "enclosure_score": ("pred_SEI", "SEI_sd", "SEI_cv"),
    "comfort_score_C": ("pred_C", "C_sd", "C_cv"),
    "quality_score_Q": ("pred_Q", "Q_sd", "Q_cv"),
}


def aggregate_repeated_scores(rows: pd.DataFrame) -> pd.DataFrame:
    required = {"image_name", "run_id", "status", *SCORE_MAPPING}
    missing = sorted(required - set(rows.columns))
    if missing:
        raise ValueError(f"Raw score table is missing columns: {missing}")

    successful = rows.loc[rows["status"].eq("success")].copy()
    if successful.empty:
        raise ValueError("No successful MLLM rows were found")
    successful["run_id"] = pd.to_numeric(successful["run_id"], errors="coerce")
    successful = successful.dropna(subset=["run_id"])
    successful = successful.drop_duplicates(["image_name", "run_id"], keep="last")
    for field in [*SCORE_MAPPING, "longitude", "latitude"]:
        if field in successful:
            successful[field] = pd.to_numeric(successful[field], errors="coerce")

    output_rows: list[dict[str, object]] = []
    for image_name, group in successful.groupby("image_name", sort=True):
        row: dict[str, object] = {
            "image_name": image_name,
            "longitude": group["longitude"].dropna().iloc[0]
            if "longitude" in group and group["longitude"].notna().any()
            else np.nan,
            "latitude": group["latitude"].dropna().iloc[0]
            if "latitude" in group and group["latitude"].notna().any()
            else np.nan,
            "success_run_count": int(group["run_id"].nunique()),
        }
        for source, (mean_name, sd_name, cv_name) in SCORE_MAPPING.items():
            values = group[source].dropna().astype(float)
            mean = float(values.mean()) if not values.empty else np.nan
            sd = float(values.std(ddof=1)) if len(values) >= 2 else 0.0
            cv = sd / abs(mean) if np.isfinite(mean) and not np.isclose(mean, 0.0) else np.nan
            row.update({mean_name: mean, sd_name: sd, cv_name: cv})
        output_rows.append(row)
    return pd.DataFrame(output_rows)
