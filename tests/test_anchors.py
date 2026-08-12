from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from grace_mllm.anchors import nested_anchor_sets, prepare_candidates


def candidate_rows(count: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "image_name": [f"sample_{index:03d}.png" for index in range(count)],
            "longitude": 114.0 + rng.normal(0, 0.05, count),
            "latitude": 30.5 + rng.normal(0, 0.05, count),
            "pred_SEI": rng.uniform(1, 9, count),
            "pred_C": rng.uniform(1, 9, count),
            "pred_Q": rng.uniform(1, 9, count),
            "SEI_sd": rng.uniform(0.01, 0.5, count),
            "C_sd": rng.uniform(0.01, 0.5, count),
            "Q_sd": rng.uniform(0.01, 0.5, count),
            "SEI_sem": rng.uniform(1, 9, count),
        }
    )


class AnchorSelectionTest(unittest.TestCase):
    def test_manual_scores_are_rejected(self) -> None:
        rows = candidate_rows()
        rows["manual_SEI"] = 5.0
        with self.assertRaises(ValueError):
            prepare_candidates(rows, k=4)

    def test_nested_prefixes_and_fixed_test(self) -> None:
        candidates = prepare_candidates(candidate_rows(), k=4)
        master, nested, fixed = nested_anchor_sets(
            candidates, master_size=20, budgets=(5, 10, 20)
        )
        self.assertEqual(len(master), 20)
        self.assertEqual(len(fixed), 40)
        self.assertEqual(
            nested[5]["image_name"].tolist(), nested[10].head(5)["image_name"].tolist()
        )
        self.assertFalse(set(master["image_name"]) & set(fixed["image_name"]))


if __name__ == "__main__":
    unittest.main()

