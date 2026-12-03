"""Spatially cross-fitted two-branch GRACE calibration (manuscript equations 7-8)."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calibrator import GRACECalibrator, _embedding_table, _indexed_table

STRUCTURE = ["S_sky", "S_boundary", "S_continuity", "S_HW", "S_canopy",
             "ground_ratio", "green_view"]
BASE = ["pred_SEI", "pred_C", "pred_Q", "F"]


def select_weight(base, structural, human):
    """Weighted median minimizer of anchor MAE on the unit interval."""
    delta = structural - base
    active = np.abs(delta) > 1e-12
    if not active.any():
        return 0.5
    slopes = ((human - base)[active] / delta[active]).clip(0, 1)
    order = np.argsort(slopes)
    cumulative = np.abs(delta[active][order]).cumsum()
    return float(slopes[order[np.searchsorted(cumulative, cumulative[-1] / 2)]])


def spatial_splits(groups):
    if groups.isna().any() or groups.nunique() < 5:
        raise ValueError("Each five-fold split requires at least five distinct, known subregions")
    for train, held in GroupKFold(5).split(groups, groups=groups):
        yield groups.index[train], groups.index[held]


class Branch:
    def __init__(self, columns):
        self.columns = columns
        self.transform = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        self.model = Ridge(alpha=1.0, solver="cholesky")

    def fit(self, frame, vectors, human):
        empty = frame[self.columns].columns[frame[self.columns].isna().all()]
        if len(empty):
            raise ValueError(f"No training values for branch features: {list(empty)}")
        scaled = self.transform.fit_transform(frame[self.columns])
        self.model.fit(np.column_stack([vectors.loc[frame.index], scaled]), human - frame.F)
        return self

    def predict(self, frame, vectors):
        scaled = self.transform.transform(frame[self.columns])
        proposed = frame.F + self.model.predict(np.column_stack([vectors.loc[frame.index], scaled]))
        limit = np.select([frame.predicted_residual > 0, frame.predicted_residual < 0],
                          [10., 0.], default=frame.raw_score)
        return np.clip(proposed, np.minimum(frame.raw_score, limit), np.maximum(frame.raw_score, limit))


class StructureWeightedGRACE(GRACECalibrator):
    """Fit one MLLM and perception dimension using grouped training anchors."""

    def _first_stage(self, table, vectors, train):
        model = GRACECalibrator(self.target, alpha=self.alpha, prototype_ratio=self.prototype_ratio)
        return model._fit_indexed(table, vectors, train)

    @staticmethod
    def _features(model, table, vectors, held):
        score = model._predict_indexed(table, vectors, held, no_gate=True)
        score.index = pd.Index(score.image_name, name="image_name")
        score = score[["raw_score", "predicted_residual", "corrected_score"]].rename(
            columns={"corrected_score": "F"})
        return score.join(table[BASE[:3] + STRUCTURE])

    @staticmethod
    def _branches(bank, vectors, human):
        return [Branch(cols).fit(bank, vectors, human.loc[bank.index])
                for cols in (BASE, BASE + STRUCTURE)]

    def fit(self, base_table, embeddings, train_names):
        self.fitted_ = False
        table = _indexed_table(base_table, "Base table")
        vectors = _embedding_table(embeddings)
        train = sorted(self._validate_names(table, vectors, train_names, "training"))
        required = set(BASE[:3] + STRUCTURE + ["subregion", self.target_columns[0]])
        missing = sorted(required.difference(table.columns))
        if missing:
            raise ValueError(f"Missing training columns: {missing}")
        groups = table.loc[train, "subregion"]
        human = table.loc[train, self.target_columns[0]]
        if not np.isfinite(human).all() or not np.isfinite(table.loc[train, self.target_columns[1]]).all():
            raise ValueError("Every training anchor needs a finite raw score and human rating")
        if "fold" in table:
            fold = table.loc[train, "fold"]
            if (groups.isna().any() or fold.isna().any() or fold.nunique() != 5
                    or fold.groupby(groups).nunique().max() != 1):
                raise ValueError("Anchor folds must partition whole subregions into five folds")
            splits = [(fold.index[fold != k], fold.index[fold == k]) for k in sorted(fold.unique())]
        else:
            splits = spatial_splits(groups)
        outer_bank, branch_scores = [], []
        for fit, held in splits:
            inner_bank = pd.concat([
                self._features(self._first_stage(table, vectors, a), table, vectors, b)
                for a, b in spatial_splits(groups.loc[fit])])
            held_features = self._features(self._first_stage(table, vectors, fit), table, vectors, held)
            branches = self._branches(inner_bank, vectors, human)
            branch_scores.append(pd.DataFrame({
                key: branch.predict(held_features, vectors)
                for key, branch in zip(["B", "S"], branches)}))
            outer_bank.append(held_features)
        scores = pd.concat(branch_scores)
        self.weight_ = select_weight(scores.B.to_numpy(), scores.S.to_numpy(),
                                     human.loc[scores.index].to_numpy())
        self.first_ = self._first_stage(table, vectors, train)
        self.branches_ = self._branches(pd.concat(outer_bank).loc[train], vectors, human)
        self.fitted_ = True
        return self

    def predict(self, base_table, embeddings, image_names, *, no_gate=False):
        if not self.fitted_:
            raise RuntimeError("Call fit before predict")
        if no_gate:
            return self.first_.predict(base_table, embeddings, image_names, no_gate=True)
        table = _indexed_table(base_table, "Base table")
        vectors = _embedding_table(embeddings)
        names = self._validate_names(table, vectors, image_names, "prediction")
        frame = self._features(self.first_, table, vectors, names)
        base, structural = [branch.predict(frame, vectors) for branch in self.branches_]
        output = frame[["raw_score", "predicted_residual", "F"]].copy()
        output["B"], output["S"], output["g"] = base, structural, self.weight_
        output["corrected_score"] = base + self.weight_ * (structural - base)
        output["manual_score"] = table.reindex(index=names, columns=[self.target_columns[0]]).iloc[:, 0]
        output["target"], output["gate_mode"] = self.target, "structure_weight"
        return output.reset_index()

    def metadata(self):
        if not self.fitted_:
            raise RuntimeError("Call fit before requesting metadata")
        return dict(method="GRACE", gate_mode="structure_weight", target=self.target,
                    training_count=self.first_.training_count_, ridge_alpha=self.alpha,
                    prototype_ratio=self.prototype_ratio, branch_alpha=1., spatial_folds=5,
                    weight=self.weight_, structure_features=STRUCTURE)
