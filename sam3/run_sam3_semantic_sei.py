#!/usr/bin/env python3
"""
Batch semantic segmentation and SEI calculation with a local SAM3 image model.

The semantic enclosure workflow uses these raw metrics:
    R_sky        = 1 - sky ratio in upper 2/3 image
    R_boundary   = hard vertical boundary ratio
    R_continuity = horizontal continuity of hard boundaries on left/right sides
    R_HW         = visible hard-boundary height proxy / ground-width proxy
    R_canopy     = tree/canopy ratio in upper 2/3 image

  normalized scores:
    each raw metric is clipped by dataset percentiles and min-max normalized,
    then semantic_SEI = average of the five normalized scores.

The script writes one append-only raw CSV for resumable SAM3 inference, and one
normalized final CSV that can be regenerated at any time from the raw CSV.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import inspect
import json
import re
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFile


ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
RAW_METRIC_COLUMNS = ["R_sky", "R_boundary", "R_continuity", "R_HW", "R_canopy"]

RAW_CSV_FIELDS = [
    "image_name",
    "longitude",
    "latitude",
    "width",
    "height",
    "total_pixels",
    "valid_pixels",
    "upper_valid_pixels",
    "lower_valid_pixels",
    "sky_pixels_upper",
    "boundary_pixels",
    "ground_pixels_lower",
    "canopy_pixels_upper",
    "P_sky_upper",
    "R_sky",
    "R_boundary",
    "C_left",
    "C_right",
    "R_continuity",
    "H_proxy",
    "W_proxy",
    "R_HW",
    "R_canopy",
    "status",
    "error_message",
]

FINAL_CSV_FIELDS = [
    "image_name",
    "longitude",
    "latitude",
    "width",
    "height",
    "valid_pixels",
    "P_sky_upper",
    "R_sky",
    "R_boundary",
    "R_continuity",
    "R_HW",
    "R_canopy",
    "S_sky",
    "S_boundary",
    "S_continuity",
    "S_HW",
    "S_canopy",
    "ground_ratio",
    "green_view",
    "semantic_SEI",
    "semantic_SEI_0_10",
    "status",
    "error_message",
]


@dataclass(frozen=True)
class CategorySpec:
    name: str
    prompts: tuple[str, ...]
    score_threshold: float
    min_area_ratio: float
    close_kernel: tuple[int, int]
    close_iterations: int


DEFAULT_CATEGORY_SPECS: tuple[CategorySpec, ...] = (
    CategorySpec(
        name="sky",
        prompts=("sky", "blue sky", "cloudy sky", "overcast sky"),
        score_threshold=0.20,
        min_area_ratio=0.00005,
        close_kernel=(13, 13),
        close_iterations=1,
    ),
    CategorySpec(
        name="boundary",
        prompts=(
            "building",
            "building facade",
            "wall",
            "fence",
            "railing",
            "storefront",
            "roadside barrier",
            "retaining wall",
            "sound barrier",
            "guardrail",
            "bridge",
            "bridge structure",
            "bridge pier",
            "bridge pillar",
            "bridge column",
            "bridge railing",
            "bridge beam",
            "bridge girder",
            "steel beam",
            "steel truss",
            "truss",
            "overpass",
            "overpass structure",
            "elevated road structure",
            "under bridge ceiling",
            "bridge deck underside",
            "roof structure",
            "ceiling structure",
            "pillar",
            "column",
        ),
        score_threshold=0.18,
        min_area_ratio=0.00004,
        close_kernel=(15, 15),
        close_iterations=1,
    ),
    CategorySpec(
        name="ground",
        prompts=(
            "road",
            "street",
            "roadway",
            "road surface",
            "asphalt road",
            "traffic lane",
            "bridge road deck",
            "sidewalk",
            "pavement",
            "path",
            "ground",
            "crosswalk",
        ),
        score_threshold=0.22,
        min_area_ratio=0.00005,
        close_kernel=(17, 9),
        close_iterations=1,
    ),
    CategorySpec(
        name="canopy",
        prompts=(
            "tree",
            "tree canopy",
            "street tree",
            "leaves",
            "vegetation",
        ),
        score_threshold=0.22,
        min_area_ratio=0.00004,
        close_kernel=(13, 13),
        close_iterations=1,
    ),
)


@dataclass(frozen=True)
class ImageItem:
    path: Path
    image_name: str
    longitude: str
    latitude: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SAM3 semantic segmentation and calculate SEI from street-view images."
    )
    parser.add_argument("--image-dir", type=Path, required=True, help="Composite-image directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--repo-dir", type=Path, required=True, help="Locally deployed SAM3 repository")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Local SAM3 checkpoint file")
    parser.add_argument("--bpe-path", type=Path, default=None, help="Optional local BPE vocabulary path")
    parser.add_argument("--prompts-json", type=Path, default=None, help="Optional category-prompt configuration")
    parser.add_argument("--device", default="cuda", help="Torch device, such as cuda, cuda:0, or cpu")
    parser.add_argument(
        "--amp-dtype",
        choices=("bfloat16", "float16", "float32", "none"),
        default="bfloat16",
        help="Automatic mixed-precision dtype; use none to disable",
    )
    parser.add_argument("--max-image-side", type=int, default=1536, help="Maximum inference-image side; 0 disables resizing")
    parser.add_argument("--processor-confidence-threshold", type=float, default=0.0, help="SAM3 processor confidence threshold")
    parser.add_argument("--limit", type=int, default=0, help="Process the first N images; 0 processes all")
    parser.add_argument("--single-image", default="", help="Process one filename or absolute image path")
    parser.add_argument("--overwrite", action="store_true", help="Append new rows instead of skipping successful images")
    parser.add_argument("--normalize-only", action="store_true", help="Regenerate normalized results without loading SAM3")
    parser.add_argument("--dry-run", action="store_true", help="Scan inputs without loading SAM3")
    parser.add_argument("--check-env", action="store_true", help="Check local Torch and SAM3 imports without inference")
    parser.add_argument("--save-masks", action="store_true", help="Save binary masks for debugging")
    parser.add_argument("--save-overlays", action="store_true", help="Save color overlays for debugging")
    parser.add_argument("--save-prompt-metadata", action="store_true", help="Save per-prompt metadata")
    parser.add_argument("--continuity-threshold", type=float, default=0.20, help="Effective-strip threshold for boundary continuity")
    parser.add_argument("--strip-width", type=int, default=0, help="Continuity-strip width; 0 uses max(10, 1 percent of image width)")
    parser.add_argument(
        "--road-center-window",
        type=float,
        default=0.60,
        help="Central image fraction used to estimate the ground-width proxy",
    )
    parser.add_argument(
        "--ground-column-threshold",
        type=float,
        default=0.12,
        help="Minimum lower-image ground fraction for an effective ground column",
    )
    parser.add_argument(
        "--ground-width-denominator",
        choices=("image", "window"),
        default="image",
        help="Ground-width denominator: full image width or center-window width",
    )
    parser.add_argument("--black-threshold", type=int, default=5, help="Maximum RGB value treated as invalid black border")
    parser.add_argument("--clip-lower", type=float, default=1.0, help="Lower percentile for robust normalization")
    parser.add_argument("--clip-upper", type=float, default=99.0, help="Upper percentile for robust normalization")
    parser.add_argument("--empty-cache", action="store_true", help="Run torch.cuda.empty_cache after each image")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw_csv = args.output_dir / "sam3_semantic_raw_metrics.csv"
    final_csv = args.output_dir / "sam3_semantic_sei_results.csv"

    if args.check_env:
        return check_environment(args)

    if args.normalize_only:
        normalize_raw_csv(raw_csv, final_csv, args.clip_lower, args.clip_upper)
        return 0

    specs = load_category_specs(args.prompts_json)
    items = scan_images(args.image_dir, args.single_image, args.limit)
    completed = set() if args.overwrite else load_completed_successes(raw_csv)
    pending = [item for item in items if item.image_name not in completed]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Image dir: {args.image_dir}", flush=True)
    print(f"SAM3 repo: {args.repo_dir}", flush=True)
    print(f"Output dir: {args.output_dir}", flush=True)
    print(f"Images found: {len(items)}", flush=True)
    print(f"Already completed: {len(items) - len(pending)}", flush=True)
    print(f"Pending: {len(pending)}", flush=True)
    print(f"Raw CSV: {raw_csv}", flush=True)
    print(f"Final CSV: {final_csv}", flush=True)
    print(f"Categories: {', '.join(spec.name for spec in specs)}", flush=True)

    if args.dry_run:
        return 0
    if not pending:
        print("No pending images. Regenerating normalized final CSV.", flush=True)
        normalize_raw_csv(raw_csv, final_csv, args.clip_lower, args.clip_upper)
        return 0

    model, processor_cls = load_sam3(
        repo_dir=args.repo_dir,
        checkpoint=args.checkpoint,
        bpe_path=args.bpe_path,
        device=args.device,
    )
    processor = make_processor(
        processor_cls,
        model,
        device=args.device,
        confidence_threshold=args.processor_confidence_threshold,
    )
    writer = CsvAppendWriter(raw_csv, RAW_CSV_FIELDS)

    started = time.time()
    successes = 0
    failures = 0
    for index, item in enumerate(pending, start=1):
        print(f"[{index}/{len(pending)}] {item.image_name}", flush=True)
        try:
            row = process_image(
                item=item,
                processor=processor,
                specs=specs,
                args=args,
            )
        except KeyboardInterrupt:
            print("Interrupted. Raw CSV is resumable; rerun the same command.", flush=True)
            raise
        except Exception as exc:  # pragma: no cover - runtime path.
            row = failure_row(item, str(exc))
            print(f"  failed: {type(exc).__name__}: {exc}", flush=True)

        writer.append(row)
        if row["status"] == "success":
            successes += 1
            print(
                "  success | "
                f"R_sky={float(row['R_sky']):.4f}, "
                f"R_boundary={float(row['R_boundary']):.4f}, "
                f"R_continuity={float(row['R_continuity']):.4f}, "
                f"R_HW={float(row['R_HW']):.4f}, "
                f"R_canopy={float(row['R_canopy']):.4f}",
                flush=True,
            )
        else:
            failures += 1

        if args.empty_cache:
            empty_torch_cache(args.device)

        elapsed = time.time() - started
        rate = index / elapsed if elapsed > 0 else 0.0
        eta = (len(pending) - index) / rate if rate > 0 else 0.0
        print(
            f"  progress {index}/{len(pending)} | success={successes} failed={failures} | "
            f"{rate:.3f} img/s | ETA {format_duration(eta)}",
            flush=True,
        )

    normalize_raw_csv(raw_csv, final_csv, args.clip_lower, args.clip_upper)
    print(
        f"Done. New success={successes}, failed={failures}, elapsed={format_duration(time.time() - started)}",
        flush=True,
    )
    return 0


class CsvAppendWriter:
    def __init__(self, path: Path, fieldnames: list[str]) -> None:
        self.path = path
        self.fieldnames = fieldnames
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with self.path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def append(self, row: dict[str, Any]) -> None:
        normalized = {field: row.get(field, "") for field in self.fieldnames}
        with self.path.open("a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(normalized)
            f.flush()


def check_environment(args: argparse.Namespace) -> int:
    print(f"Python: {sys.version.split()[0]}", flush=True)
    print(f"Image dir: {args.image_dir} exists={args.image_dir.exists()}", flush=True)
    print(f"Repo dir: {args.repo_dir} exists={args.repo_dir.exists()}", flush=True)
    checkpoint = args.checkpoint or find_checkpoint(args.repo_dir)
    print(f"Checkpoint: {checkpoint} exists={checkpoint.exists() if checkpoint else False}", flush=True)
    bpe = args.bpe_path or find_bpe_path(args.repo_dir)
    print(f"BPE path: {bpe} exists={bpe.exists() if bpe else False}", flush=True)
    try:
        import torch  # type: ignore[import-not-found]

        print(f"Torch: {torch.__version__}", flush=True)
        print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
        if torch.cuda.is_available():
            print(f"CUDA device count: {torch.cuda.device_count()}", flush=True)
            print(f"CUDA device 0: {torch.cuda.get_device_name(0)}", flush=True)
    except Exception as exc:
        print(f"Torch import failed: {type(exc).__name__}: {exc}", flush=True)
    if args.repo_dir.exists():
        sys.path.insert(0, str(args.repo_dir))
    try:
        from sam3.model.sam3_image_processor import Sam3Processor  # noqa: F401
        from sam3.model_builder import build_sam3_image_model  # noqa: F401

        print("SAM3 import: OK", flush=True)
        return 0
    except Exception as exc:
        print(f"SAM3 import failed: {type(exc).__name__}: {exc}", flush=True)
        return 2


def load_sam3(
    *,
    repo_dir: Path,
    checkpoint: Path | None,
    bpe_path: Path | None,
    device: str,
) -> tuple[Any, type[Any]]:
    if repo_dir.exists():
        sys.path.insert(0, str(repo_dir))
    else:
        print(f"Warning: repo directory not found: {repo_dir}", flush=True)

    print("Loading SAM3 Python modules...", flush=True)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    checkpoint = checkpoint or find_checkpoint(repo_dir)
    bpe_path = bpe_path or find_bpe_path(repo_dir)
    print(f"Building SAM3 image model on device={device} ...", flush=True)
    print(f"  checkpoint={checkpoint}", flush=True)
    print(f"  bpe_path={bpe_path}", flush=True)

    kwargs: dict[str, Any] = {"device": device}
    if checkpoint is not None:
        kwargs["checkpoint_path"] = str(checkpoint)
        kwargs["load_from_HF"] = False
    if bpe_path is not None:
        kwargs["bpe_path"] = str(bpe_path)

    model = call_with_supported_kwargs(build_sam3_image_model, kwargs)
    if hasattr(model, "eval"):
        model.eval()

    print("SAM3 loaded.", flush=True)
    print(f"Checkpoint: {checkpoint}", flush=True)
    print(f"BPE path: {bpe_path}", flush=True)
    return model, Sam3Processor


def call_with_supported_kwargs(func: Any, kwargs: dict[str, Any]) -> Any:
    try:
        signature = inspect.signature(func)
        supported = {key: value for key, value in kwargs.items() if key in signature.parameters}
        return func(**supported)
    except (TypeError, ValueError):
        try:
            return func(**kwargs)
        except TypeError:
            return func()


def make_processor(
    processor_cls: type[Any],
    model: Any,
    *,
    device: str,
    confidence_threshold: float,
) -> Any:
    kwargs = {
        "device": device,
        "confidence_threshold": confidence_threshold,
    }
    try:
        signature = inspect.signature(processor_cls)
        supported = {key: value for key, value in kwargs.items() if key in signature.parameters}
        return processor_cls(model, **supported)
    except (TypeError, ValueError):
        return processor_cls(model)


def find_checkpoint(repo_dir: Path) -> Path | None:
    candidates = [
        repo_dir / "sam3.pt",
        repo_dir / "checkpoints" / "sam3.pt",
        repo_dir / "checkpoints" / "model.safetensors",
    ]
    patterns = ("**/sam3*.pt", "**/*.pt", "**/model.safetensors")
    if repo_dir.exists():
        for pattern in patterns:
            candidates.extend(sorted(repo_dir.glob(pattern)))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def find_bpe_path(repo_dir: Path) -> Path | None:
    candidates = [
        repo_dir / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz",
        repo_dir / "assets" / "bpe_simple_vocab_16e6.txt.gz",
        repo_dir / "checkpoints" / "bpe_simple_vocab_16e6.txt.gz",
    ]
    if repo_dir.exists():
        candidates.extend(sorted(repo_dir.glob("**/bpe_simple_vocab_16e6.txt.gz")))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def scan_images(image_dir: Path, single_image: str, limit: int) -> list[ImageItem]:
    if single_image:
        path = Path(single_image)
        if not path.is_absolute():
            path = image_dir / single_image
        paths = [path]
    else:
        if not image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")
        paths = [
            p
            for p in sorted(image_dir.iterdir(), key=lambda item: item.name)
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if limit > 0:
            paths = paths[:limit]

    items: list[ImageItem] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        longitude, latitude = parse_lon_lat(path.name)
        items.append(ImageItem(path=path, image_name=path.name, longitude=longitude, latitude=latitude))
    return items


def parse_lon_lat(image_name: str) -> tuple[str, str]:
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)_([+-]?\d+(?:\.\d+)?)", Path(image_name).stem)
    if not match:
        return "", ""
    return match.group(1), match.group(2)


def load_completed_successes(output_csv: Path) -> set[str]:
    if not output_csv.exists() or output_csv.stat().st_size == 0:
        return set()
    completed: set[str] = set()
    with output_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status") == "success" and row.get("image_name"):
                completed.add(str(row["image_name"]))
    return completed


def process_image(
    *,
    item: ImageItem,
    processor: Any,
    specs: tuple[CategorySpec, ...],
    args: argparse.Namespace,
) -> dict[str, Any]:
    image = Image.open(item.path).convert("RGB")
    width, height = image.size
    rgb = np.asarray(image)
    valid_mask = make_valid_mask(rgb, args.black_threshold)
    upper_mask = make_upper_mask(height, width) & valid_mask
    lower_mask = make_lower_mask(height, width) & valid_mask
    inference_image = resize_for_inference(image, max_image_side=args.max_image_side)
    inference_width, inference_height = inference_image.size

    with inference_mode(device=args.device, amp_dtype=args.amp_dtype):
        state = processor.set_image(inference_image)

    masks: dict[str, np.ndarray] = {}
    prompt_metadata: dict[str, Any] = {}
    for spec in specs:
        raw_mask, records = extract_category_mask(
            processor=processor,
            state=state,
            spec=spec,
            image_shape=(inference_height, inference_width),
            device=args.device,
            amp_dtype=args.amp_dtype,
        )
        if raw_mask.shape != (height, width):
            raw_mask = resize_binary_mask(raw_mask, (height, width))
        mask = refine_category_mask(raw_mask & valid_mask, spec, int(valid_mask.sum()))
        masks[spec.name] = mask
        prompt_metadata[spec.name] = records

    required = {"sky", "boundary", "ground", "canopy"}
    missing = required.difference(masks)
    if missing:
        raise ValueError(f"Missing required categories in prompts JSON: {sorted(missing)}")

    metrics = compute_semantic_metrics(
        masks=masks,
        valid_mask=valid_mask,
        upper_mask=upper_mask,
        lower_mask=lower_mask,
        continuity_threshold=args.continuity_threshold,
        strip_width=args.strip_width,
        road_center_window=args.road_center_window,
        ground_column_threshold=args.ground_column_threshold,
        ground_width_denominator=args.ground_width_denominator,
    )

    if args.save_masks:
        mask_dir = args.output_dir / "masks" / item.path.stem
        for name, mask in masks.items():
            save_mask(mask_dir / f"{name}.png", mask)
        save_mask(mask_dir / "valid_pixels.png", valid_mask)
    if args.save_overlays:
        save_overlay(image, masks, args.output_dir / "overlays" / f"{item.path.stem}_overlay.png")
    if args.save_prompt_metadata:
        meta_dir = args.output_dir / "metadata"
        meta_dir.mkdir(parents=True, exist_ok=True)
        (meta_dir / f"{item.path.stem}.json").write_text(
            json.dumps(prompt_metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return {
        "image_name": item.image_name,
        "longitude": item.longitude,
        "latitude": item.latitude,
        "width": width,
        "height": height,
        "total_pixels": width * height,
        "status": "success",
        "error_message": "",
        **metrics,
    }


def make_valid_mask(rgb: np.ndarray, black_threshold: int) -> np.ndarray:
    invalid = np.all(rgb <= black_threshold, axis=2)
    return ~invalid


def make_upper_mask(height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    mask[: int(np.ceil(height * 2 / 3)), :] = True
    return mask


def make_lower_mask(height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    mask[height // 2 :, :] = True
    return mask


def compute_semantic_metrics(
    *,
    masks: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    upper_mask: np.ndarray,
    lower_mask: np.ndarray,
    continuity_threshold: float,
    strip_width: int,
    road_center_window: float,
    ground_column_threshold: float,
    ground_width_denominator: str,
) -> dict[str, Any]:
    height, width = valid_mask.shape
    valid_pixels = int(valid_mask.sum())
    upper_valid_pixels = int(upper_mask.sum())
    lower_valid_pixels = int(lower_mask.sum())
    if valid_pixels == 0:
        raise ValueError("No valid pixels after black-border masking.")
    if upper_valid_pixels == 0:
        raise ValueError("No valid upper pixels.")

    sky = masks["sky"] & valid_mask
    boundary = masks["boundary"] & valid_mask
    ground = masks["ground"] & valid_mask
    canopy = masks["canopy"] & valid_mask

    sky_pixels_upper = int((sky & upper_mask).sum())
    boundary_pixels = int(boundary.sum())
    ground_pixels_lower = int((ground & lower_mask).sum())
    canopy_pixels_upper = int((canopy & upper_mask).sum())

    p_sky = safe_div(sky_pixels_upper, upper_valid_pixels)
    r_sky = 1.0 - p_sky
    r_boundary = safe_div(boundary_pixels, valid_pixels)
    c_left, c_right, r_continuity = boundary_continuity(
        boundary,
        valid_mask,
        threshold=continuity_threshold,
        strip_width=strip_width,
    )
    h_proxy = height_proxy(boundary, height)
    w_proxy = ground_width_proxy(
        ground,
        lower_mask,
        width,
        center_window=road_center_window,
        column_threshold=ground_column_threshold,
        denominator_mode=ground_width_denominator,
    )
    r_hw = h_proxy / (w_proxy + 0.001)
    r_canopy = safe_div(canopy_pixels_upper, upper_valid_pixels)

    return {
        "valid_pixels": valid_pixels,
        "upper_valid_pixels": upper_valid_pixels,
        "lower_valid_pixels": lower_valid_pixels,
        "sky_pixels_upper": sky_pixels_upper,
        "boundary_pixels": boundary_pixels,
        "ground_pixels_lower": ground_pixels_lower,
        "canopy_pixels_upper": canopy_pixels_upper,
        "P_sky_upper": round(p_sky, 8),
        "R_sky": round(r_sky, 8),
        "R_boundary": round(r_boundary, 8),
        "C_left": round(c_left, 8),
        "C_right": round(c_right, 8),
        "R_continuity": round(r_continuity, 8),
        "H_proxy": round(h_proxy, 8),
        "W_proxy": round(w_proxy, 8),
        "R_HW": round(r_hw, 8),
        "R_canopy": round(r_canopy, 8),
    }


def boundary_continuity(
    boundary: np.ndarray,
    valid_mask: np.ndarray,
    *,
    threshold: float,
    strip_width: int,
) -> tuple[float, float, float]:
    _, width = boundary.shape
    sw = strip_width if strip_width > 0 else max(10, int(round(width * 0.01)))

    def side_score(x0: int, x1: int) -> float:
        effective = 0
        total = 0
        for start in range(x0, x1, sw):
            end = min(x1, start + sw)
            valid = valid_mask[:, start:end]
            valid_count = int(valid.sum())
            if valid_count == 0:
                continue
            ratio = safe_div(int((boundary[:, start:end] & valid).sum()), valid_count)
            total += 1
            if ratio >= threshold:
                effective += 1
        return safe_div(effective, total)

    left_end = int(round(width * 0.40))
    right_start = int(round(width * 0.60))
    c_left = side_score(0, left_end)
    c_right = side_score(right_start, width)
    return c_left, c_right, (c_left + c_right) / 2.0


def height_proxy(boundary: np.ndarray, height: int) -> float:
    column_has_boundary = boundary.any(axis=0)
    values: list[float] = []
    for x in np.where(column_has_boundary)[0]:
        ys = np.where(boundary[:, x])[0]
        if len(ys) == 0:
            continue
        values.append((int(ys.max()) - int(ys.min()) + 1) / float(height))
    if not values:
        return 0.0
    return float(np.mean(values))


def ground_width_proxy(
    ground: np.ndarray,
    lower_mask: np.ndarray,
    width: int,
    *,
    center_window: float,
    column_threshold: float,
    denominator_mode: str,
) -> float:
    lower_ground = ground & lower_mask
    lower_valid_counts = lower_mask.sum(axis=0)
    ground_counts = lower_ground.sum(axis=0)
    column_ratios = np.divide(
        ground_counts,
        lower_valid_counts,
        out=np.zeros_like(ground_counts, dtype=float),
        where=lower_valid_counts > 0,
    )
    ground_columns = column_ratios >= column_threshold

    center_window = min(max(center_window, 0.05), 1.0)
    if center_window < 1.0:
        margin = (1.0 - center_window) / 2.0
        x0 = int(round(width * margin))
        x1 = int(round(width * (1.0 - margin)))
        x0 = max(0, min(width - 1, x0))
        x1 = max(x0 + 1, min(width, x1))
        window_columns = ground_columns[x0:x1]
    else:
        x0 = 0
        x1 = width
        window_columns = ground_columns

    longest_run = longest_true_run(window_columns)
    denominator = width if denominator_mode == "image" else x1 - x0
    return safe_div(longest_run, denominator)


def longest_true_run(values: np.ndarray) -> int:
    longest = 0
    current = 0
    for value in values.astype(bool):
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def safe_div(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def extract_category_mask(
    *,
    processor: Any,
    state: Any,
    spec: CategorySpec,
    image_shape: tuple[int, int],
    device: str,
    amp_dtype: str,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    height, width = image_shape
    combined = np.zeros((height, width), dtype=bool)
    prompt_records: list[dict[str, Any]] = []

    for prompt in spec.prompts:
        with inference_mode(device=device, amp_dtype=amp_dtype):
            output = processor.set_text_prompt(state=state, prompt=prompt)
        masks = output.get("masks", [])
        scores = output.get("scores", [])
        boxes = output.get("boxes", [])
        masks_np = masks_to_numpy(masks, height, width)
        scores_np = values_to_numpy(scores)
        boxes_np = values_to_numpy(boxes)

        kept = 0
        for index, mask in enumerate(masks_np):
            score = float(scores_np[index]) if index < len(scores_np) else 1.0
            if score < spec.score_threshold:
                continue
            area = int(mask.sum())
            if area < max(1, int(spec.min_area_ratio * height * width)):
                continue
            combined |= mask
            kept += 1

        prompt_records.append(
            {
                "prompt": prompt,
                "instances": int(len(masks_np)),
                "kept": kept,
                "scores": [round(float(x), 4) for x in scores_np.tolist()],
                "boxes": boxes_np.tolist() if boxes_np.size else [],
            }
        )
    return combined, prompt_records


def masks_to_numpy(masks: Any, height: int, width: int) -> list[np.ndarray]:
    if masks is None:
        return []
    if hasattr(masks, "detach"):
        masks = masks.detach().float().cpu().numpy()
    else:
        masks = np.asarray(masks)
    if masks.size == 0:
        return []
    array = np.asarray(masks)
    if array.ndim == 2:
        array = array[None, :, :]
    if array.ndim == 4 and array.shape[1] == 1:
        array = array[:, 0, :, :]
    if array.ndim != 3:
        raise ValueError(f"Unexpected SAM3 mask shape: {array.shape}")

    output: list[np.ndarray] = []
    for mask in array:
        mask_bool = mask > 0.5
        if mask_bool.shape != (height, width):
            mask_bool = resize_binary_mask(mask_bool, (height, width))
        output.append(mask_bool)
    return output


def values_to_numpy(values: Any) -> np.ndarray:
    if values is None:
        return np.array([])
    if hasattr(values, "detach"):
        return values.detach().float().cpu().numpy()
    return np.asarray(values)


def resize_binary_mask(mask: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    height, width = size_hw
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    resample = getattr(getattr(Image, "Resampling", Image), "NEAREST")
    image = image.resize((width, height), resample)
    return np.asarray(image) > 0


def resize_for_inference(image: Image.Image, *, max_image_side: int) -> Image.Image:
    if max_image_side <= 0:
        return image
    width, height = image.size
    longest = max(width, height)
    if longest <= max_image_side:
        return image
    scale = max_image_side / float(longest)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
    return image.resize(new_size, resample)


def refine_category_mask(mask: np.ndarray, spec: CategorySpec, valid_pixels: int) -> np.ndarray:
    if not mask.any():
        return mask.astype(bool)
    refined = remove_small_components(mask.astype(bool), min_area=max(1, int(spec.min_area_ratio * valid_pixels)))
    refined = close_mask(refined, kernel_size=spec.close_kernel, iterations=spec.close_iterations)
    refined = remove_small_components(refined, min_area=max(1, int(spec.min_area_ratio * valid_pixels)))
    return refined.astype(bool)


def close_mask(mask: np.ndarray, *, kernel_size: tuple[int, int], iterations: int) -> np.ndarray:
    if iterations <= 0 or not mask.any():
        return mask.astype(bool)
    try:
        import cv2  # type: ignore[import-not-found]

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
        output = mask.astype(np.uint8) * 255
        output = cv2.morphologyEx(output, cv2.MORPH_CLOSE, kernel, iterations=iterations)
        return output > 0
    except Exception:
        output = mask.astype(bool)
        for _ in range(iterations):
            output = pil_rank_filter(output, kernel_size=kernel_size, mode="max")
            output = pil_rank_filter(output, kernel_size=kernel_size, mode="min")
        return output


def pil_rank_filter(mask: np.ndarray, *, kernel_size: tuple[int, int], mode: str) -> np.ndarray:
    from PIL import ImageFilter

    width, height = kernel_size
    size = max(width, height)
    if size % 2 == 0:
        size += 1
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    if mode == "max":
        image = image.filter(ImageFilter.MaxFilter(size=size))
    elif mode == "min":
        image = image.filter(ImageFilter.MinFilter(size=size))
    else:
        raise ValueError(f"Unsupported rank filter mode: {mode}")
    return np.asarray(image) > 0


def remove_small_components(mask: np.ndarray, *, min_area: int) -> np.ndarray:
    if min_area <= 1 or not mask.any():
        return mask.astype(bool)
    try:
        import cv2  # type: ignore[import-not-found]

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        output = np.zeros_like(mask, dtype=bool)
        for label in range(1, num_labels):
            if stats[label, cv2.CC_STAT_AREA] >= min_area:
                output |= labels == label
        return output
    except Exception:
        return remove_small_components_fallback(mask, min_area=min_area)


def remove_small_components_fallback(mask: np.ndarray, *, min_area: int) -> np.ndarray:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    output = np.zeros_like(mask, dtype=bool)
    for y in range(height):
        for x in range(width):
            if visited[y, x] or not mask[y, x]:
                continue
            component: list[tuple[int, int]] = []
            queue: deque[tuple[int, int]] = deque([(y, x)])
            visited[y, x] = True
            while queue:
                cy, cx = queue.popleft()
                component.append((cy, cx))
                for ny in (cy - 1, cy, cy + 1):
                    for nx in (cx - 1, cx, cx + 1):
                        if (
                            0 <= ny < height
                            and 0 <= nx < width
                            and not visited[ny, nx]
                            and mask[ny, nx]
                        ):
                            visited[ny, nx] = True
                            queue.append((ny, nx))
            if len(component) >= min_area:
                for cy, cx in component:
                    output[cy, cx] = True
    return output


def save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def save_overlay(image: Image.Image, masks: dict[str, np.ndarray], output_path: Path) -> None:
    colors = {
        "sky": (93, 173, 226),
        "boundary": (236, 112, 99),
        "ground": (127, 140, 141),
        "canopy": (82, 190, 128),
    }
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    for name, mask in masks.items():
        color = colors.get(name, (255, 255, 255))
        layer = Image.new("RGBA", base.size, (*color, 95))
        alpha = Image.fromarray(mask.astype(np.uint8) * 95, mode="L")
        overlay.alpha_composite(Image.composite(layer, Image.new("RGBA", base.size), alpha))
    composed = Image.alpha_composite(base, overlay)
    draw = ImageDraw.Draw(composed)
    legend_y = 10
    for name, color in colors.items():
        draw.rectangle((10, legend_y, 28, legend_y + 12), fill=(*color, 220))
        draw.text((34, legend_y - 2), name, fill=(255, 255, 255, 255))
        legend_y += 18
    output_path.parent.mkdir(parents=True, exist_ok=True)
    composed.convert("RGB").save(output_path)


def failure_row(item: ImageItem, error_message: str) -> dict[str, Any]:
    return {
        "image_name": item.image_name,
        "longitude": item.longitude,
        "latitude": item.latitude,
        "status": "failed",
        "error_message": error_message,
    }


def load_category_specs(path: Path | None) -> tuple[CategorySpec, ...]:
    if path is None:
        return DEFAULT_CATEGORY_SPECS
    data = json.loads(path.read_text(encoding="utf-8"))
    defaults = {spec.name: spec for spec in DEFAULT_CATEGORY_SPECS}
    ordered_names = [spec.name for spec in DEFAULT_CATEGORY_SPECS]
    ordered_names.extend(name for name in data if name not in defaults)

    specs: list[CategorySpec] = []
    for name in ordered_names:
        raw = data.get(name, {})
        base = defaults.get(name)
        if base is None:
            base = CategorySpec(name=name, prompts=(), score_threshold=0.22, min_area_ratio=0.00004, close_kernel=(13, 13), close_iterations=1)
        kernel = raw.get("close_kernel", base.close_kernel)
        specs.append(
            CategorySpec(
                name=name,
                prompts=tuple(raw.get("prompts", base.prompts)),
                score_threshold=float(raw.get("score_threshold", base.score_threshold)),
                min_area_ratio=float(raw.get("min_area_ratio", base.min_area_ratio)),
                close_kernel=(int(kernel[0]), int(kernel[1])),
                close_iterations=int(raw.get("close_iterations", base.close_iterations)),
            )
        )
    return tuple(specs)


def normalize_raw_csv(raw_csv: Path, final_csv: Path, clip_lower: float, clip_upper: float) -> None:
    if not raw_csv.exists() or raw_csv.stat().st_size == 0:
        print(f"Raw CSV not found or empty: {raw_csv}", flush=True)
        return

    latest: dict[str, dict[str, str]] = {}
    with raw_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status") == "success" and row.get("image_name"):
                latest[row["image_name"]] = row

    rows = list(latest.values())
    if not rows:
        print("No successful raw rows to normalize.", flush=True)
        return

    arrays: dict[str, np.ndarray] = {
        col: np.array([float(row.get(col, "nan")) for row in rows], dtype=float)
        for col in RAW_METRIC_COLUMNS
    }
    scores: dict[str, np.ndarray] = {}
    score_names = {
        "R_sky": "S_sky",
        "R_boundary": "S_boundary",
        "R_continuity": "S_continuity",
        "R_HW": "S_HW",
        "R_canopy": "S_canopy",
    }
    for col, values in arrays.items():
        finite = values[np.isfinite(values)]
        if len(finite) == 0:
            scores[score_names[col]] = np.zeros_like(values)
            continue
        lo = np.nanpercentile(finite, clip_lower)
        hi = np.nanpercentile(finite, clip_upper)
        clipped = np.clip(values, lo, hi)
        denom = hi - lo
        if denom <= 1e-12:
            normalized = np.zeros_like(values)
        else:
            normalized = (clipped - lo) / denom
        normalized = np.where(np.isfinite(normalized), normalized, 0.0)
        scores[score_names[col]] = np.clip(normalized, 0.0, 1.0)

    final_csv.parent.mkdir(parents=True, exist_ok=True)
    with final_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FINAL_CSV_FIELDS)
        writer.writeheader()
        for idx, row in enumerate(rows):
            s_values = [scores[name][idx] for name in ["S_sky", "S_boundary", "S_continuity", "S_HW", "S_canopy"]]
            sei = float(np.mean(s_values))
            out = {field: row.get(field, "") for field in FINAL_CSV_FIELDS}
            for raw_col in RAW_METRIC_COLUMNS + ["P_sky_upper"]:
                out[raw_col] = round(float(row.get(raw_col, 0.0)), 8)
            for name in ["S_sky", "S_boundary", "S_continuity", "S_HW", "S_canopy"]:
                out[name] = round(float(scores[name][idx]), 8)
            lower = float(row.get("lower_valid_pixels") or 0)
            ground = row.get("ground_pixels_lower")
            out["ground_ratio"] = float(ground) / lower if lower and ground not in ("", None) else ""
            out["green_view"] = out["R_canopy"]
            out["semantic_SEI"] = round(sei, 8)
            out["semantic_SEI_0_10"] = round(sei * 10.0, 4)
            out["status"] = "success"
            out["error_message"] = ""
            writer.writerow(out)

    print(f"Normalized rows: {len(rows)}", flush=True)
    print(f"Final CSV written: {final_csv}", flush=True)


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def inference_mode(*, device: str, amp_dtype: str) -> Any:
    try:
        import torch  # type: ignore[import-not-found]

        stack = contextlib.ExitStack()
        stack.enter_context(torch.inference_mode())
        device_type = device.split(":", maxsplit=1)[0]
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
        if device_type == "cuda" and amp_dtype in dtype_map:
            stack.enter_context(torch.autocast(device_type="cuda", dtype=dtype_map[amp_dtype]))
        return stack
    except Exception:
        return contextlib.nullcontext()


def empty_torch_cache(device: str) -> None:
    if not device.startswith("cuda"):
        return
    try:
        import torch  # type: ignore[import-not-found]

        torch.cuda.empty_cache()
    except Exception:
        pass


if __name__ == "__main__":
    raise SystemExit(main())
