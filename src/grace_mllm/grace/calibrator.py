"""Gated Residual Anchor Calibration with Evidence Guidance (GRACE)."""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


TARGET_COLUMNS = {
    "SEI": ("manual_SEI", "pred_SEI", "SEI_sd", "SEI_cv"),
    "C": ("manual_C", "pred_C", "C_sd", "C_cv"),
    "Q": ("manual_Q", "pred_Q", "Q_sd", "Q_cv"),
}

FEATURE_COLUMNS = [
    "raw_score",
    "target_sd",
    "target_cv",
    "SEI_sem",
    "Conflict_SEI",
    "sim_high",
    "sim_low",
    "sim_gap",
    "prototype_ambiguity",
    "raw_score_sq",
    "sim_gap_sq",
    "Conflict_SEI_sq",
    "target_sd_sq",
    "raw_x_sim_gap",
    "raw_x_conflict",
    "sim_gap_x_conflict",
    "raw_x_target_sd",
]

UNCERTAINTY_COMPONENTS = {
    "u_sd": "target_sd",
    "u_cv": "target_cv",
    "u_conflict": "Conflict_SEI",
    "u_proto_ambiguity": "prototype_ambiguity",
}


def _unique_names(names: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(str(name).strip() for name in names if str(name).strip()))


def _indexed_table(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if "image_name" not in frame.columns:
        raise ValueError(f"{label} must contain image_name")
    if frame["image_name"].duplicated().any():
        raise ValueError(f"{label} contains duplicate image_name values")
    result = frame.copy()
    result["image_name"] = result["image_name"].astype(str)
    return result.set_index("image_name", drop=False)


def _embedding_table(frame: pd.DataFrame) -> pd.DataFrame:
    indexed = _indexed_table(frame, "Embedding table")
    fields = sorted(column for column in indexed.columns if column.startswith("emb_"))
    if not fields:
        raise ValueError("Embedding table has no emb_* columns")
    values = indexed[fields].apply(pd.to_numeric, errors="coerce")
    if values.isna().any(axis=None):
        bad = values.index[values.isna().any(axis=1)].tolist()[:5]
        raise ValueError(f"Non-numeric or missing embedding values for: {bad}")
    matrix = values.to_numpy(dtype=float)
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0):
        raise ValueError("Embedding vectors must be finite and non-zero")
    return pd.DataFrame(matrix / norms[:, None], index=values.index, columns=fields)


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").astype(float)


def _quantile_bounds(series: pd.Series) -> dict[str, float] | None:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return {
        "q05": float(np.quantile(values, 0.05)),
        "q95": float(np.quantile(values, 0.95)),
        "median": float(np.median(values)),
        "count": int(values.size),
    }


def _normalize_with_bounds(series: pd.Series, bounds: dict[str, float]) -> pd.Series:
    denominator = bounds["q95"] - bounds["q05"]
    if denominator <= 0:
        return pd.Series(0.5, index=series.index, dtype=float)
    return ((series - bounds["q05"]) / denominator).clip(0.0, 1.0)


class GRACECalibrator:
    """Target-specific GRACE residual calibrator."""

    def __init__(
        self,
        target: str,
        *,
        alpha: float = 10.0,
        prototype_ratio: float = 0.20,
        prototype_weight: float = 0.60,
        uncertainty_weight: float = 0.40,
        gate_min: float = 0.30,
        gate_max: float = 0.90,
    ) -> None:
        if target not in TARGET_COLUMNS:
            raise ValueError(f"target must be one of {sorted(TARGET_COLUMNS)}")
        if not 0 < prototype_ratio <= 0.5:
            raise ValueError("prototype_ratio must be in (0, 0.5]")
        if not np.isclose(prototype_weight + uncertainty_weight, 1.0):
            raise ValueError("Gate weights must sum to 1")
        if not 0 <= gate_min < gate_max <= 1:
            raise ValueError("Gate bounds must satisfy 0 <= min < max <= 1")
        self.target = target
        self.alpha = float(alpha)
        self.prototype_ratio = float(prototype_ratio)
        self.prototype_weight = float(prototype_weight)
        self.uncertainty_weight = float(uncertainty_weight)
        self.gate_min = float(gate_min)
        self.gate_max = float(gate_max)
        self.fitted_ = False

    @property
    def target_columns(self) -> tuple[str, str, str, str]:
        return TARGET_COLUMNS[self.target]

    def _validate_names(
        self,
        table: pd.DataFrame,
        embeddings: pd.DataFrame,
        names: Iterable[str],
        label: str,
    ) -> list[str]:
        requested = _unique_names(names)
        if not requested:
            raise ValueError(f"No {label} image names were provided")
        missing_table = [name for name in requested if name not in table.index]
        missing_embeddings = [name for name in requested if name not in embeddings.index]
        if missing_table:
            raise ValueError(f"{label} rows missing from base table: {missing_table[:5]}")
        if missing_embeddings:
            raise ValueError(f"{label} rows missing from embeddings: {missing_embeddings[:5]}")
        return requested

    def _build_features(
        self,
        table: pd.DataFrame,
        embeddings: pd.DataFrame,
    ) -> pd.DataFrame:
        _, raw_column, sd_column, cv_column = self.target_columns
        raw = _numeric(table, raw_column)
        target_sd = _numeric(table, sd_column)
        target_cv = _numeric(table, cv_column)
        semantic_sei = _numeric(table, "SEI_sem")
        conflict = _numeric(table, "Conflict_SEI").abs()
        embedding_matrix = embeddings.loc[table.index].to_numpy(dtype=float)
        sim_high = embedding_matrix @ self.high_prototype_
        sim_low = embedding_matrix @ self.low_prototype_
        sim_gap = sim_high - sim_low
        ambiguity = 1.0 - np.abs(sim_gap)

        features = pd.DataFrame(index=table.index)
        features["raw_score"] = raw
        features["target_sd"] = target_sd
        features["target_cv"] = target_cv
        features["SEI_sem"] = semantic_sei
        features["Conflict_SEI"] = conflict
        features["sim_high"] = sim_high
        features["sim_low"] = sim_low
        features["sim_gap"] = sim_gap
        features["prototype_ambiguity"] = ambiguity
        features["raw_score_sq"] = raw**2
        features["sim_gap_sq"] = sim_gap**2
        features["Conflict_SEI_sq"] = conflict**2
        features["target_sd_sq"] = target_sd**2
        features["raw_x_sim_gap"] = raw * sim_gap
        features["raw_x_conflict"] = raw * conflict
        features["sim_gap_x_conflict"] = sim_gap * conflict
        features["raw_x_target_sd"] = raw * target_sd
        return features[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)

    def fit(
        self,
        base_table: pd.DataFrame,
        embeddings: pd.DataFrame,
        train_names: Iterable[str],
    ) -> "GRACECalibrator":
        table = _indexed_table(base_table, "Base table")
        embedding_values = _embedding_table(embeddings)
        names = self._validate_names(table, embedding_values, train_names, "training")
        return self._fit_indexed(table, embedding_values, names)

    def _fit_indexed(self, table, embedding_values, names):
        train_table = table.loc[names].copy()
        train_embeddings = embedding_values.loc[names]
        manual_column, raw_column, _, _ = self.target_columns
        manual = _numeric(train_table, manual_column)
        raw = _numeric(train_table, raw_column)
        valid_target = manual.notna() & raw.notna()
        valid_names = train_table.index[valid_target].tolist()
        if len(valid_names) < 5:
            raise ValueError("At least five valid human anchors are required")

        ordered = pd.DataFrame(
            {"image_name": valid_names, "manual_score": manual.loc[valid_names].to_numpy()}
        ).sort_values(["manual_score", "image_name"], kind="mergesort")
        group_n = max(1, int(math.ceil(len(ordered) * self.prototype_ratio)))
        self.low_prototype_names_ = ordered.head(group_n)["image_name"].tolist()
        self.high_prototype_names_ = ordered.tail(group_n)["image_name"].tolist()
        low_mean = train_embeddings.loc[self.low_prototype_names_].to_numpy().mean(axis=0)
        high_mean = train_embeddings.loc[self.high_prototype_names_].to_numpy().mean(axis=0)
        self.low_prototype_ = low_mean / np.linalg.norm(low_mean)
        self.high_prototype_ = high_mean / np.linalg.norm(high_mean)

        features = self._build_features(train_table, train_embeddings)
        fit_mask = valid_target & features["raw_score"].notna()
        fit_features = features.loc[fit_mask]
        self.feature_medians_ = fit_features.median(numeric_only=True).fillna(0.0)
        x_train = fit_features.fillna(self.feature_medians_).to_numpy(dtype=float)
        y_train = (manual.loc[fit_mask] - raw.loc[fit_mask]).to_numpy(dtype=float)
        self.scaler_ = StandardScaler()
        x_scaled = self.scaler_.fit_transform(x_train)
        self.model_ = Ridge(alpha=self.alpha)
        self.model_.fit(x_scaled, y_train)

        proto_bounds = _quantile_bounds(fit_features["sim_gap"].abs())
        if proto_bounds is None:
            raise ValueError("No valid prototype-gap signal was found")
        self.prototype_gap_bounds_ = proto_bounds
        self.uncertainty_bounds_: dict[str, dict[str, float]] = {}
        for component, feature in UNCERTAINTY_COMPONENTS.items():
            bounds = _quantile_bounds(fit_features[feature])
            if bounds is not None:
                self.uncertainty_bounds_[component] = bounds
        if len(self.uncertainty_bounds_) < 2:
            raise ValueError("At least two uncertainty components are required")

        self.embedding_dimension_ = int(train_embeddings.shape[1])
        self.training_names_ = valid_names
        self.training_count_ = len(valid_names)
        self.fitted_ = True
        return self

    def predict(
        self,
        base_table: pd.DataFrame,
        embeddings: pd.DataFrame,
        image_names: Iterable[str],
        *,
        no_gate: bool = False,
    ) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("Call fit before predict")
        table = _indexed_table(base_table, "Base table")
        embedding_values = _embedding_table(embeddings)
        if embedding_values.shape[1] != self.embedding_dimension_:
            raise ValueError("Embedding dimension does not match the fitted calibrator")
        names = self._validate_names(table, embedding_values, image_names, "prediction")
        return self._predict_indexed(table, embedding_values, names, no_gate=no_gate)

    def _predict_indexed(self, table, embedding_values, names, *, no_gate=False):
        prediction_table = table.loc[names].copy()
        features = self._build_features(prediction_table, embedding_values.loc[names])
        x = features.fillna(self.feature_medians_).to_numpy(dtype=float)
        predicted_residual = self.model_.predict(self.scaler_.transform(x))

        proto_signal = features["sim_gap"].abs().fillna(self.prototype_gap_bounds_["median"])
        proto_u = _normalize_with_bounds(proto_signal, self.prototype_gap_bounds_)
        gate_proto = self.gate_min + (self.gate_max - self.gate_min) * proto_u

        components = pd.DataFrame(index=features.index)
        for component, feature in UNCERTAINTY_COMPONENTS.items():
            bounds = self.uncertainty_bounds_.get(component)
            components[component] = (
                np.nan if bounds is None else _normalize_with_bounds(features[feature], bounds)
            )
        uncertainty = components.mean(axis=1, skipna=True)
        gate_uncertainty = (
            self.gate_min + (self.gate_max - self.gate_min) * uncertainty.fillna(0.0)
        ).clip(self.gate_min, self.gate_max)
        gate = (
            self.prototype_weight * gate_proto + self.uncertainty_weight * gate_uncertainty
        ).clip(self.gate_min, self.gate_max)
        if no_gate:
            gate = pd.Series(1.0, index=features.index)

        manual_column, raw_column, _, _ = self.target_columns
        raw = _numeric(prediction_table, raw_column)
        manual = _numeric(prediction_table, manual_column)
        residual_series = pd.Series(predicted_residual, index=features.index)
        corrected_unclipped = raw + gate * residual_series
        corrected = corrected_unclipped.clip(0.0, 10.0)
        raw_error = raw - manual
        corrected_error = corrected - manual

        output = pd.DataFrame(index=features.index)
        output["image_name"] = features.index
        output["target"] = self.target
        output["gate_mode"] = "no_gate_diagnostic" if no_gate else "grace_reliability_gate"
        output["manual_score"] = manual
        output["raw_score"] = raw
        output["gate"] = gate
        output["gate_proto"] = gate_proto
        output["gate_uncertainty"] = gate_uncertainty
        output["uncertainty"] = uncertainty
        for component in UNCERTAINTY_COMPONENTS:
            output[component] = components[component]
        for feature in (
            "target_sd",
            "target_cv",
            "SEI_sem",
            "Conflict_SEI",
            "prototype_ambiguity",
            "sim_high",
            "sim_low",
            "sim_gap",
        ):
            output[feature] = features[feature]
        output["predicted_residual"] = residual_series
        output["corrected_unclipped"] = corrected_unclipped
        output["corrected_score"] = corrected
        output["delta_score"] = corrected - raw
        output["raw_error"] = raw_error
        output["corrected_error"] = corrected_error
        output["raw_abs_error"] = raw_error.abs()
        output["corrected_abs_error"] = corrected_error.abs()
        return output.reset_index(drop=True)

    def metadata(self) -> dict[str, Any]:
        if not self.fitted_:
            raise RuntimeError("Call fit before requesting metadata")
        return {
            "method": "Gated Residual Anchor Calibration with Evidence Guidance",
            "acronym": "GRACE",
            "target": self.target,
            "ridge_alpha": self.alpha,
            "prototype_ratio": self.prototype_ratio,
            "prototype_weight": self.prototype_weight,
            "uncertainty_weight": self.uncertainty_weight,
            "gate_min": self.gate_min,
            "gate_max": self.gate_max,
            "training_count": self.training_count_,
            "embedding_dimension": self.embedding_dimension_,
            "feature_columns": FEATURE_COLUMNS,
            "prototype_gap_bounds": self.prototype_gap_bounds_,
            "uncertainty_bounds": self.uncertainty_bounds_,
            "high_prototype_count": len(self.high_prototype_names_),
            "low_prototype_count": len(self.low_prototype_names_),
        }


def _metric_block(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int | None]:
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    if y_true.size == 0:
        return {"n": 0, "r2": None, "pearson": None, "spearman": None, "mae": None, "rmse": None, "ccc": None, "bias": None}
    error = y_pred - y_true
    denominator = float(np.sum((y_true - y_true.mean()) ** 2))
    pearson = None
    if y_true.size >= 2 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    true_rank = pd.Series(y_true).rank(method="average").to_numpy()
    pred_rank = pd.Series(y_pred).rank(method="average").to_numpy()
    spearman = None
    if y_true.size >= 2 and np.std(true_rank) > 0 and np.std(pred_rank) > 0:
        spearman = float(np.corrcoef(true_rank, pred_rank)[0, 1])
    covariance = float(np.mean((y_true - y_true.mean()) * (y_pred - y_pred.mean())))
    ccc_denominator = float(np.var(y_true) + np.var(y_pred) + (y_true.mean() - y_pred.mean()) ** 2)
    return {
        "n": int(y_true.size),
        "r2": None if denominator <= 0 else float(1 - np.sum(error**2) / denominator),
        "pearson": pearson,
        "spearman": spearman,
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "ccc": None if ccc_denominator <= 0 else float(2 * covariance / ccc_denominator),
        "bias": float(np.mean(error)),
    }


def evaluate_predictions(predictions: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    required = {"manual_score", "raw_score", "corrected_score"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Prediction table is missing columns: {missing}")
    manual = pd.to_numeric(predictions["manual_score"], errors="coerce").to_numpy(dtype=float)
    raw = pd.to_numeric(predictions["raw_score"], errors="coerce").to_numpy(dtype=float)
    corrected = pd.to_numeric(predictions["corrected_score"], errors="coerce").to_numpy(dtype=float)
    return {"raw": _metric_block(manual, raw), "corrected": _metric_block(manual, corrected)}
