from __future__ import annotations

import unittest

import pandas as pd

from grace_mllm.mllm import aggregate_repeated_scores


class AggregationTest(unittest.TestCase):
    def test_three_run_aggregation(self) -> None:
        rows = []
        for run_id, score in enumerate((4.0, 5.0, 6.0), start=1):
            rows.append(
                {
                    "image_name": "sample.png",
                    "longitude": 1.0,
                    "latitude": 2.0,
                    "run_id": run_id,
                    "enclosure_score": score,
                    "comfort_score_C": score + 1,
                    "quality_score_Q": score + 2,
                    "status": "success",
                }
            )
        output = aggregate_repeated_scores(pd.DataFrame(rows)).iloc[0]
        self.assertEqual(output["success_run_count"], 3)
        self.assertAlmostEqual(output["pred_SEI"], 5.0)
        self.assertAlmostEqual(output["SEI_sd"], 1.0)
        self.assertAlmostEqual(output["SEI_cv"], 0.2)


if __name__ == "__main__":
    unittest.main()
