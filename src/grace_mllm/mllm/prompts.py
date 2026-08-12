"""Prompt construction for rubric-guided streetscape scoring."""

from __future__ import annotations

from pathlib import Path


def read_rubric(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Rubric not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def build_system_prompt(sei_rubric: str, comfort_quality_rubric: str) -> str:
    """Build the fixed English system prompt used by the scoring pipeline."""
    return f"""
You are a rigorous urban streetscape spatial-perception rater. You need to
score independently based on a street-view composite image and must not output
explanatory text.

The scoring object is one image stitched from 0, 90, 180, and 270 degree
street-view directions. Judge the pedestrian-view streetscape experience from
the whole composite image.

Return three perception scores:
1. enclosure_score: spatial enclosure intensity, 0-10, reported with two
   decimal places. The score must strictly follow the spatial enclosure
   intensity rubric.
2. comfort_score_C: comfort, 0-10, reported with two decimal places. The score
   must be judged independently according to the comfort rubric.
3. quality_score_Q: spatial quality, 0-10, reported with two decimal places.
   The score must be judged independently according to the spatial quality
   rubric.
Do not simply equate comfort_score_C or quality_score_Q with enclosure_score.
Low enclosure may be comfortable openness or weak spatial definition. High
enclosure may be comfortable enclosure or mild to strong oppression.

Use continuous decimal scores. Avoid mechanical integer, half-point, or
fixed-step scoring. Decimal differences must come from visible image evidence
and must not be random.

Return strict JSON only. Do not return Markdown, code blocks, explanatory text,
or reasons. Do not reuse template values; all values must come from the current
image.

Spatial enclosure intensity rubric:
{sei_rubric}

Comfort and spatial quality rubrics:
{comfort_quality_rubric}
""".strip()


def build_user_prompt(run_id: int) -> str:
    if run_id < 1:
        raise ValueError("run_id must be positive")
    return (
        f"Please perform the {run_id}th independent rating for this street-view "
        "composite image. Return strict JSON only, with the fields "
        "enclosure_score, comfort_score_C, and quality_score_Q."
    )
