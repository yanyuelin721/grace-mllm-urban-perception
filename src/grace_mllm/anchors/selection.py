"""Spatially stratified and evidence-aware nested human-anchor selection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


DEFAULT_BUDGETS = (50, 60, 70, 80, 90, 100, 150, 200, 250, 300, 400, 500)
REQUIRED_COLUMNS = {
    "image_name",
    "longitude",
    "latitude",
    "pred_SEI",
    "pred_C",
    "pred_Q",
    "SEI_sd",
    "C_sd",
    "Q_sd",
    "SEI_sem",
}


@dataclass(frozen=True)
class RoundSpec:
    bucket: str
    reason: str
    scorer: Callable[[pd.DataFrame], pd.Series]
    ascending: bool


def normalize(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    low, high = values.min(), values.max()
    if pd.isna(low) or pd.isna(high) or np.isclose(low, high):
        return pd.Series(0.0, index=series.index, dtype=float)
    return (values - low) / (high - low)


def tertile_bin(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    q1, q2 = values.quantile(1 / 3), values.quantile(2 / 3)

    def assign(value: float) -> str:
        if pd.isna(value):
            return "missing"
        if value <= q1:
            return "low"
        if value <= q2:
            return "middle"
        return "high"

    return values.map(assign)


def project_coordinates(longitude: pd.Series, latitude: pd.Series) -> np.ndarray:
    lon = pd.to_numeric(longitude, errors="coerce").to_numpy(dtype=float)
    lat = pd.to_numeric(latitude, errors="coerce").to_numpy(dtype=float)
    radius = 6_371_000.0
    lat0 = float(np.nanmean(lat))
    x = radius * np.deg2rad(lon) * math.cos(math.radians(lat0))
    y = radius * np.deg2rad(lat)
    return np.column_stack([x, y])


def prepare_candidates(
    rows: pd.DataFrame,
    *,
    k: int = 12,
    random_state: int = 42,
    n_init: int = 20,
) -> pd.DataFrame:
    manual_columns = [column for column in rows.columns if column.startswith("manual_")]
    if manual_columns:
        raise ValueError(
            "Human-reference columns must be withheld during anchor selection: "
            f"{manual_columns}"
        )
    missing = sorted(REQUIRED_COLUMNS - set(rows.columns))
    if missing:
        raise ValueError(f"Candidate table is missing columns: {missing}")

    frame = rows.copy()
    numeric = sorted(REQUIRED_COLUMNS - {"image_name"})
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=[*numeric, "image_name"]).copy()
    if len(frame) < k:
        raise ValueError(f"Need at least {k} valid candidates, found {len(frame)}")
    if frame["image_name"].duplicated().any():
        raise ValueError("image_name must be unique in the candidate table")

    xy = project_coordinates(frame["longitude"], frame["latitude"])
    model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
    original_labels = model.fit_predict(xy)
    order = sorted(
        range(k),
        key=lambda index: (-model.cluster_centers_[index, 1], model.cluster_centers_[index, 0]),
    )
    relabel = {old: new for new, old in enumerate(order)}
    labels = np.array([relabel[int(label)] for label in original_labels], dtype=int)
    frame["x_m"] = xy[:, 0]
    frame["y_m"] = xy[:, 1]
    frame["subregion_id"] = labels + 1
    frame["subregion"] = frame["subregion_id"].map(lambda value: f"R{value:02d}")

    centers = frame.groupby("subregion")[["x_m", "y_m"]].transform("mean")
    frame["dist_to_region_center_m"] = np.sqrt(
        (frame["x_m"] - centers["x_m"]) ** 2
        + (frame["y_m"] - centers["y_m"]) ** 2
    )
    frame["dist_to_region_center_norm"] = frame.groupby("subregion")[
        "dist_to_region_center_m"
    ].transform(normalize)

    frame["Conflict_SEI"] = (
        pd.to_numeric(frame.get("Conflict_SEI"), errors="coerce")
        if "Conflict_SEI" in frame
        else (frame["pred_SEI"] - frame["SEI_sem"]).abs()
    )
    frame["Conflict_Index"] = normalize(frame["Conflict_SEI"].abs())
    frame["Perception_Index"] = normalize(frame["pred_C"]) + normalize(frame["pred_Q"])
    frame["Perception_Index_norm"] = normalize(frame["Perception_Index"])
    frame["Instability_Index"] = (
        normalize(frame["SEI_sd"]) + normalize(frame["C_sd"]) + normalize(frame["Q_sd"])
    )
    frame["Instability_Index_norm"] = normalize(frame["Instability_Index"])
    frame["anchor_priority_score"] = (
        frame["Conflict_Index"]
        + frame["Perception_Index_norm"]
        + frame["Instability_Index_norm"]
    )
    for column in ("pred_SEI", "SEI_sem", "Conflict_Index", "Perception_Index", "Instability_Index"):
        frame[f"{column}_bin"] = tertile_bin(frame[column])
    return frame.sort_values(["subregion_id", "image_name"]).reset_index(drop=True)


def make_rounds(frame: pd.DataFrame) -> list[RoundSpec]:
    raw_median = float(frame["pred_SEI"].median())
    semantic_median = float(frame["SEI_sem"].median())
    perception_median = float(frame["Perception_Index"].median())
    return [
        RoundSpec(
            "representative_low_conflict",
            "Low-conflict sample near the subregion center",
            lambda x: x["Conflict_Index"] + x["dist_to_region_center_norm"],
            True,
        ),
        RoundSpec("high_conflict", "Highest MLLM-semantic conflict", lambda x: x["Conflict_Index"], False),
        RoundSpec("low_raw_sei", "Low raw MLLM SEI", lambda x: x["pred_SEI"], True),
        RoundSpec("high_raw_sei", "High raw MLLM SEI", lambda x: x["pred_SEI"], False),
        RoundSpec("middle_raw_sei", "Middle raw MLLM SEI", lambda x: (x["pred_SEI"] - raw_median).abs(), True),
        RoundSpec("low_semantic_sei", "Low semantic SEI", lambda x: x["SEI_sem"], True),
        RoundSpec("high_semantic_sei", "High semantic SEI", lambda x: x["SEI_sem"], False),
        RoundSpec("middle_semantic_sei", "Middle semantic SEI", lambda x: (x["SEI_sem"] - semantic_median).abs(), True),
        RoundSpec("low_perception", "Low comfort-quality perception", lambda x: x["Perception_Index"], True),
        RoundSpec("high_perception", "High comfort-quality perception", lambda x: x["Perception_Index"], False),
        RoundSpec("middle_perception", "Middle comfort-quality perception", lambda x: (x["Perception_Index"] - perception_median).abs(), True),
        RoundSpec("high_instability", "High repeated-run instability", lambda x: x["Instability_Index"], False),
        RoundSpec("low_instability", "Low repeated-run instability", lambda x: x["Instability_Index"], True),
        RoundSpec(
            "high_conflict_low_perception",
            "High conflict and low perception",
            lambda x: x["Conflict_Index"] + 1 - x["Perception_Index_norm"],
            False,
        ),
        RoundSpec(
            "high_conflict_high_perception",
            "High conflict and high perception",
            lambda x: x["Conflict_Index"] + x["Perception_Index_norm"],
            False,
        ),
        RoundSpec(
            "high_conflict_high_instability",
            "High conflict and high instability",
            lambda x: x["Conflict_Index"] + x["Instability_Index_norm"],
            False,
        ),
        RoundSpec("balanced_evidence", "Balanced evidence priority", lambda x: x["anchor_priority_score"], False),
    ]


def proportional_region_schedule(frame: pd.DataFrame, target_n: int) -> list[str]:
    counts = frame.groupby("subregion").size().sort_index()
    regions = counts.index.tolist()
    shares = (counts / counts.sum()).to_dict()
    selected_counts = {region: 0 for region in regions}
    schedule: list[str] = []
    if target_n <= len(regions):
        return counts.sort_values(ascending=False).index[:target_n].tolist()
    for region in regions:
        schedule.append(region)
        selected_counts[region] += 1
    while len(schedule) < target_n:
        next_total = len(schedule) + 1
        region = max(
            regions,
            key=lambda name: (
                next_total * shares[name] - selected_counts[name],
                shares[name],
                -regions.index(name),
            ),
        )
        schedule.append(region)
        selected_counts[region] += 1
    return schedule


def select_master_anchors(frame: pd.DataFrame, target_n: int = 500) -> pd.DataFrame:
    if target_n > len(frame):
        raise ValueError("Master anchor size cannot exceed the candidate count")
    rounds = make_rounds(frame)
    schedule = proportional_region_schedule(frame, target_n)
    positions = {region: 0 for region in frame["subregion"].unique()}
    selected: set[str] = set()
    selected_rows: list[dict[str, object]] = []

    for region in schedule:
        region_rows = frame.loc[frame["subregion"].eq(region)]
        chosen = None
        chosen_round = None
        for _ in rounds:
            round_spec = rounds[positions[region] % len(rounds)]
            positions[region] += 1
            available = region_rows.loc[~region_rows["image_name"].isin(selected)].copy()
            if available.empty:
                continue
            available["_round_score"] = round_spec.scorer(available)
            available = available.sort_values(
                ["_round_score", "dist_to_region_center_m", "image_name"],
                ascending=[round_spec.ascending, True, True],
            )
            chosen = available.iloc[0]
            chosen_round = round_spec
            break
        if chosen is None or chosen_round is None:
            available = frame.loc[~frame["image_name"].isin(selected)].sort_values(
                ["anchor_priority_score", "Conflict_Index", "image_name"],
                ascending=[False, False, True],
            )
            chosen = available.iloc[0]
            bucket = "global_fallback"
            reason = "Global evidence-priority fallback"
        else:
            bucket = chosen_round.bucket
            reason = chosen_round.reason
        row = chosen.drop(labels=["_round_score"], errors="ignore").to_dict()
        row.update(
            {
                "anchor_order": len(selected_rows) + 1,
                "selection_bucket": bucket,
                "selection_reason": reason,
            }
        )
        selected.add(str(row["image_name"]))
        selected_rows.append(row)
    return pd.DataFrame(selected_rows).sort_values("anchor_order").reset_index(drop=True)


def nested_anchor_sets(
    candidates: pd.DataFrame,
    *,
    master_size: int = 500,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame], pd.DataFrame]:
    valid_budgets = tuple(sorted({budget for budget in budgets if 0 < budget <= master_size}))
    master = select_master_anchors(candidates, master_size)
    nested = {budget: master.head(budget).copy() for budget in valid_budgets}
    fixed = candidates.loc[~candidates["image_name"].isin(master["image_name"])].copy()
    return master, nested, fixed.sort_values("image_name").reset_index(drop=True)

