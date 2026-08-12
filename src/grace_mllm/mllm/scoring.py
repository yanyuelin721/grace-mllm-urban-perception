"""Batch scoring for four-view streetscape composites through an OpenAI-compatible API."""

from __future__ import annotations

import base64
import csv
import json
import mimetypes
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .prompts import build_user_prompt


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
API_KEY_ENV_CANDIDATES = ("OPENROUTER_API_KEY", "OPENAI_API_KEY")
OUTPUT_FIELDS = [
    "image_name",
    "longitude",
    "latitude",
    "run_id",
    "enclosure_score",
    "comfort_score_C",
    "quality_score_Q",
    "status",
    "error_message",
]


@dataclass(frozen=True)
class ImageItem:
    path: Path
    image_name: str
    longitude: str
    latitude: str


@dataclass(frozen=True)
class ScoreTask:
    item: ImageItem
    run_id: int


@dataclass(frozen=True)
class ScoringConfig:
    model: str
    base_url: str = "https://openrouter.ai/api/v1"
    temperature: float = 0.4
    max_tokens: int = 2000
    timeout_seconds: float = 90.0
    max_retries: int = 5
    workers: int = 4
    image_detail: str = "high"
    use_json_mode: bool = True
    reasoning_effort: str = "off"
    referer: str = "http://localhost"
    title: str = "GRACE-MLLM urban perception scoring"


class CsvAppendWriter:
    """Thread-safe append-only CSV writer used for resumable scoring."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.stat().st_size == 0:
            with path.open("w", encoding="utf-8", newline="") as handle:
                csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS).writeheader()

    def append(self, row: dict[str, Any]) -> None:
        normalized = {field: row.get(field, "") for field in OUTPUT_FIELDS}
        with self.lock:
            with self.path.open("a", encoding="utf-8", newline="") as handle:
                csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS).writerow(normalized)
                handle.flush()


def parse_lon_lat(image_name: str) -> tuple[str, str]:
    match = re.fullmatch(
        r"([+-]?\d+(?:\.\d+)?)_([+-]?\d+(?:\.\d+)?)(?:\.[^.]+)?",
        image_name,
    )
    if not match:
        return "", ""
    return match.group(1), match.group(2)


def scan_images(image_dir: Path) -> list[ImageItem]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    items: list[ImageItem] = []
    for path in sorted(image_dir.iterdir(), key=lambda candidate: candidate.name):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        longitude, latitude = parse_lon_lat(path.name)
        items.append(ImageItem(path, path.name, longitude, latitude))
    return items


def encode_image_data_url(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type or 'image/png'};base64,{encoded}"


def extract_json_object(text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found in model response")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise ValueError("Unclosed JSON object in model response")


def parse_score_response(text: str) -> dict[str, float]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = json.loads(extract_json_object(text))
    if not isinstance(payload, dict):
        raise ValueError("Model response JSON must be an object")
    ranges = {
        "enclosure_score": (0.0, 10.0),
        "comfort_score_C": (0.0, 10.0),
        "quality_score_Q": (0.0, 10.0),
    }
    scores: dict[str, float] = {}
    for field, (low, high) in ranges.items():
        try:
            value = float(payload[field])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Missing or non-numeric field: {field}") from exc
        if value != value:
            raise ValueError(f"NaN is not allowed for {field}")
        scores[field] = round(min(high, max(low, value)), 2)
    return scores


def resolve_api_key(explicit_environment_variable: str = "") -> tuple[str, str]:
    candidates: Iterable[str] = (
        (explicit_environment_variable,)
        if explicit_environment_variable
        else API_KEY_ENV_CANDIDATES
    )
    for name in candidates:
        value = os.environ.get(name, "").strip()
        if value:
            return value, name
    names = ", ".join(candidates)
    raise RuntimeError(f"No API key found. Set one of: {names}")


def build_client(api_key: str, config: ScoringConfig) -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install the project dependencies before scoring") from exc
    return OpenAI(
        api_key=api_key,
        base_url=config.base_url,
        default_headers={
            "HTTP-Referer": config.referer,
            "X-OpenRouter-Title": config.title,
        },
    )


def call_model(
    client: Any,
    system_prompt: str,
    task: ScoreTask,
    config: ScoringConfig,
) -> dict[str, float]:
    request: dict[str, Any] = {
        "model": config.model,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "timeout": config.timeout_seconds,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": build_user_prompt(task.run_id)},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": encode_image_data_url(task.item.path),
                            "detail": config.image_detail,
                        },
                    },
                ],
            },
        ],
    }
    if config.use_json_mode:
        request["response_format"] = {"type": "json_object"}
    if config.reasoning_effort != "off":
        request["extra_body"] = {"reasoning": {"effort": config.reasoning_effort}}
    response = client.chat.completions.create(**request)
    content = response.choices[0].message.content
    if not content:
        raise ValueError("The model returned an empty response")
    return parse_score_response(content)


def make_row(
    task: ScoreTask,
    scores: dict[str, float] | None,
    status: str,
    error_message: str,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "image_name": task.item.image_name,
        "longitude": task.item.longitude,
        "latitude": task.item.latitude,
        "run_id": task.run_id,
        "status": status,
        "error_message": error_message,
    }
    for field in ("enclosure_score", "comfort_score_C", "quality_score_Q"):
        row[field] = "" if scores is None else f"{scores[field]:.2f}"
    return row


def score_with_retries(
    client: Any,
    system_prompt: str,
    task: ScoreTask,
    config: ScoringConfig,
) -> dict[str, Any]:
    last_error = ""
    for attempt in range(1, config.max_retries + 1):
        try:
            scores = call_model(client, system_prompt, task, config)
            return make_row(task, scores, "success", "")
        except Exception as exc:  # Keep long batch jobs resumable.
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < config.max_retries:
                delay = min(60.0, 2 ** (attempt - 1) + random.uniform(0.25, 1.25))
                time.sleep(delay)
    return make_row(
        task,
        None,
        "failed",
        f"Failed after {config.max_retries} attempts. Last error: {last_error}",
    )


def load_completed_successes(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    completed: set[tuple[str, int]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") != "success":
                continue
            try:
                completed.add((str(row["image_name"]), int(row["run_id"])))
            except (KeyError, TypeError, ValueError):
                continue
    return completed


def run_scoring(
    *,
    image_dir: Path,
    output_csv: Path,
    system_prompt: str,
    config: ScoringConfig,
    api_key: str,
    run_ids: tuple[int, ...] = (1, 2, 3),
    dry_run: bool = False,
) -> dict[str, int]:
    images = scan_images(image_dir)
    completed = load_completed_successes(output_csv)
    tasks = [
        ScoreTask(item, run_id)
        for item in images
        for run_id in run_ids
        if (item.image_name, run_id) not in completed
    ]
    summary = {
        "images": len(images),
        "expected_runs": len(images) * len(run_ids),
        "already_completed": len(completed),
        "pending_runs": len(tasks),
        "successful_runs": 0,
        "failed_runs": 0,
    }
    if dry_run or not tasks:
        return summary

    client = build_client(api_key, config)
    writer = CsvAppendWriter(output_csv)
    with ThreadPoolExecutor(max_workers=max(1, config.workers)) as executor:
        futures = {
            executor.submit(score_with_retries, client, system_prompt, task, config): task
            for task in tasks
        }
        for completed_count, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            writer.append(row)
            key = "successful_runs" if row["status"] == "success" else "failed_runs"
            summary[key] += 1
            print(
                f"[{completed_count}/{len(tasks)}] {row['image_name']} "
                f"run={row['run_id']} status={row['status']}",
                flush=True,
            )
    return summary
