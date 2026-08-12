from __future__ import annotations

import json
import unittest

from grace_mllm.mllm import (
    build_system_prompt,
    build_user_prompt,
    extract_json_object,
    parse_lon_lat,
    parse_score_response,
)


class MLLMUtilitiesTest(unittest.TestCase):
    def test_coordinate_filename_parsing(self) -> None:
        self.assertEqual(parse_lon_lat("114.3_30.5.png"), ("114.3", "30.5"))
        self.assertEqual(parse_lon_lat("private_sample.png"), ("", ""))

    def test_json_parsing_and_clamping(self) -> None:
        payload = {
            "enclosure_score": 11,
            "comfort_score_C": 5.123,
            "quality_score_Q": -1,
        }
        scores = parse_score_response(json.dumps(payload))
        self.assertEqual(scores["enclosure_score"], 10.0)
        self.assertEqual(scores["comfort_score_C"], 5.12)
        self.assertEqual(scores["quality_score_Q"], 0.0)

    def test_json_extraction_from_fence(self) -> None:
        text = '```json\n{"enclosure_score": 5}\n```'
        self.assertEqual(extract_json_object(text), '{"enclosure_score": 5}')

    def test_prompt_contains_required_fields(self) -> None:
        prompt = build_system_prompt("SEI RUBRIC", "C/Q RUBRIC")
        for field in (
            "enclosure_score",
            "comfort_score_C",
            "quality_score_Q",
        ):
            self.assertIn(field, prompt)
        self.assertIn("SEI RUBRIC", prompt)
        self.assertIn("C/Q RUBRIC", prompt)
        self.assertIn("2th independent rating", build_user_prompt(2))


if __name__ == "__main__":
    unittest.main()
