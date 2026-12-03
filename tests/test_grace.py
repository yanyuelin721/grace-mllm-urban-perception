from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from grace_mllm.grace import FEATURE_COLUMNS, GRACECalibrator, StructureWeightedGRACE, evaluate_predictions


def synthetic_inputs(count: int = 50, dimension: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(17)
    names = [f"sample_{index:03d}.png" for index in range(count)]
    latent = rng.uniform(1.0, 9.0, count)
    raw_sei = 0.75 * latent + 0.7 + rng.normal(0, 0.3, count)
    base = pd.DataFrame(
        {
            "image_name": names,
            "manual_SEI": latent,
            "manual_C": np.clip(latent + rng.normal(0, 0.4, count), 0, 10),
            "manual_Q": np.clip(latent + rng.normal(0, 0.4, count), 0, 10),
            "pred_SEI": np.clip(raw_sei, 0, 10),
            "pred_C": np.clip(0.8 * latent + rng.normal(0, 0.4, count), 0, 10),
            "pred_Q": np.clip(0.85 * latent + rng.normal(0, 0.4, count), 0, 10),
            "SEI_sd": rng.uniform(0.05, 0.5, count),
            "SEI_cv": rng.uniform(0.01, 0.1, count),
            "C_sd": rng.uniform(0.05, 0.5, count),
            "C_cv": rng.uniform(0.01, 0.1, count),
            "Q_sd": rng.uniform(0.05, 0.5, count),
            "Q_cv": rng.uniform(0.01, 0.1, count),
            "SEI_sem": np.clip(latent + rng.normal(0, 0.6, count), 0, 10),
        }
    )
    base["Conflict_SEI"] = (base["pred_SEI"] - base["SEI_sem"]).abs()
    vectors = rng.normal(size=(count, dimension))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    embeddings = pd.DataFrame(
        vectors, columns=[f"emb_{index:03d}" for index in range(dimension)]
    )
    embeddings.insert(0, "image_name", names)
    return base, embeddings


class GRACETest(unittest.TestCase):
    def test_fit_predict_and_gate_bounds(self) -> None:
        base, embeddings = synthetic_inputs()
        train = base["image_name"].iloc[:20].tolist()
        test = base["image_name"].iloc[20:].tolist()
        calibrator = GRACECalibrator("SEI").fit(base, embeddings, train)
        predictions = calibrator.predict(base, embeddings, test)
        self.assertEqual(len(predictions), len(test))
        self.assertTrue(predictions["gate"].between(0.3, 0.9).all())
        self.assertEqual(calibrator.metadata()["feature_columns"], FEATURE_COLUMNS)
        metrics = evaluate_predictions(predictions)
        self.assertEqual(metrics["raw"]["n"], len(test))

    def test_test_manual_values_do_not_affect_predictions(self) -> None:
        base, embeddings = synthetic_inputs()
        train = base["image_name"].iloc[:20].tolist()
        test = base["image_name"].iloc[20:].tolist()
        calibrator = GRACECalibrator("Q").fit(base, embeddings, train)
        original = calibrator.predict(base, embeddings, test)["corrected_score"].to_numpy()
        modified = base.copy()
        modified.loc[modified["image_name"].isin(test), "manual_Q"] = 0.0
        repeated = calibrator.predict(modified, embeddings, test)["corrected_score"].to_numpy()
        np.testing.assert_allclose(original, repeated)

    def test_structure_weighted_predictions(self):
        base, embeddings = synthetic_inputs()
        base["subregion"] = np.arange(len(base)) % 10
        for i, field in enumerate(["S_sky", "S_boundary", "S_continuity", "S_HW",
                                   "S_canopy", "ground_ratio", "green_view"]):
            base[field] = embeddings.iloc[:, i + 1]
        train, held = base.image_name[:40], base.image_name[40:]
        model = StructureWeightedGRACE("Q").fit(base, embeddings, train)
        p = model.predict(base.drop(columns="manual_Q"), embeddings, held)
        self.assertTrue(p.manual_score.isna().all())
        self.assertTrue(p.g.between(0, 1).all())
        np.testing.assert_allclose(p.corrected_score, p.B + p.g * (p.S - p.B))
        self.assertTrue(((p.corrected_score - p.raw_score) * p.predicted_residual >= 0).all())
        self.assertEqual(list(p.image_name), list(held))

    def test_no_gate_diagnostic_uses_full_residual(self) -> None:
        base, embeddings = synthetic_inputs()
        train = base["image_name"].iloc[:20].tolist()
        test = base["image_name"].iloc[20:].tolist()
        calibrator = GRACECalibrator("C").fit(base, embeddings, train)
        predictions = calibrator.predict(base, embeddings, test, no_gate=True)
        self.assertTrue(np.allclose(predictions["gate"], 1.0))


if __name__ == "__main__":
    unittest.main()

