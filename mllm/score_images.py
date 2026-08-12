#!/usr/bin/env python3
"""Score four-view streetscape composites with an OpenAI-compatible MLLM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grace_mllm.mllm import (
    ScoringConfig,
    build_system_prompt,
    read_rubric,
    resolve_api_key,
    run_scoring,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Provider model identifier")
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run-ids", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--image-detail", default="high")
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument(
        "--reasoning-effort", choices=["off", "low", "medium", "high"], default="off"
    )
    parser.add_argument(
        "--sei-rubric",
        type=Path,
        default=REPOSITORY_ROOT / "mllm" / "rubrics" / "spatial_enclosure_intensity.md",
    )
    parser.add_argument(
        "--comfort-quality-rubric",
        type=Path,
        default=REPOSITORY_ROOT / "mllm" / "rubrics" / "comfort_and_spatial_quality.md",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prompt = build_system_prompt(
        read_rubric(args.sei_rubric), read_rubric(args.comfort_quality_rubric)
    )
    config = ScoringConfig(
        model=args.model,
        base_url=args.base_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_seconds=args.timeout,
        max_retries=args.max_retries,
        workers=args.workers,
        image_detail=args.image_detail,
        use_json_mode=not args.no_json_mode,
        reasoning_effort=args.reasoning_effort,
    )
    api_key = ""
    key_name = "not required for dry run"
    if not args.dry_run:
        api_key, key_name = resolve_api_key(args.api_key_env)
    summary = run_scoring(
        image_dir=args.image_dir,
        output_csv=args.output_csv,
        system_prompt=prompt,
        config=config,
        api_key=api_key,
        run_ids=tuple(args.run_ids),
        dry_run=args.dry_run,
    )
    print(f"API key source: {key_name}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
