"""DINOv2 embedding extraction for GRACE visual prototypes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SUPPORTED_BACKBONES = {"dinov2_vits14": 384, "dinov2_vitb14": 768}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def choose_device(torch: object, requested: str) -> str:
    if requested != "auto":
        return requested
    if getattr(torch, "cuda").is_available():
        return "cuda"
    backends = getattr(torch, "backends")
    if hasattr(backends, "mps") and backends.mps.is_available():
        return "mps"
    return "cpu"


def extract_dinov2_embeddings(
    *,
    image_dir: Path,
    output_csv: Path,
    backbone: str = "dinov2_vitb14",
    device: str = "auto",
    batch_size: int = 2,
    resize_width: int = 518,
    resize_height: int = 126,
    checkpoint_every: int = 50,
    force: bool = False,
) -> dict[str, object]:
    """Extract L2-normalized whole-composite DINOv2 embeddings."""
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported backbone: {backbone}")
    if resize_width % 14 or resize_height % 14:
        raise ValueError("DINOv2 resize dimensions must be divisible by 14")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    try:
        import torch
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError('Install optional dependencies with pip install -e ".[embeddings]"') from exc

    paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    existing: dict[str, np.ndarray] = {}
    if output_csv.exists() and not force:
        prior = pd.read_csv(output_csv, encoding="utf-8-sig")
        emb_fields = sorted(field for field in prior.columns if field.startswith("emb_"))
        for _, row in prior.iterrows():
            values = pd.to_numeric(row[emb_fields], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(values).all():
                existing[str(row["image_name"])] = values

    active_device = choose_device(torch, device)
    model = torch.hub.load("facebookresearch/dinov2", backbone)
    model.eval().to(torch.device(active_device))
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def preprocess(path: Path) -> object:
        with Image.open(path) as image:
            image = image.convert("RGB").resize(
                (resize_width, resize_height), Image.Resampling.BICUBIC
            )
            array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return (tensor - mean) / std

    def write_checkpoint() -> None:
        if not existing:
            return
        dimension = len(next(iter(existing.values())))
        fields = [f"emb_{index:03d}" for index in range(dimension)]
        rows = []
        for path in paths:
            vector = existing.get(path.name)
            if vector is None:
                continue
            rows.append({"image_name": path.name, **dict(zip(fields, vector, strict=True))})
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["image_name", *fields]).to_csv(
            output_csv, index=False, encoding="utf-8"
        )

    pending = [path for path in paths if path.name not in existing]
    processed = 0
    for start in range(0, len(pending), max(1, batch_size)):
        batch_paths = pending[start : start + max(1, batch_size)]
        batch = torch.stack([preprocess(path) for path in batch_paths]).to(active_device)
        with torch.inference_mode():
            features = model(batch)
        if isinstance(features, dict):
            features = features.get("x_norm_clstoken", features.get("last_hidden_state"))
            if features is None:
                raise TypeError("Unsupported DINOv2 output dictionary")
            if features.ndim == 3:
                features = features[:, 0]
        features = torch.nn.functional.normalize(features, p=2, dim=1, eps=1e-12)
        for path, vector in zip(batch_paths, features.detach().cpu().numpy(), strict=True):
            existing[path.name] = vector.astype(np.float64)
        processed += len(batch_paths)
        if checkpoint_every > 0 and processed % checkpoint_every < len(batch_paths):
            write_checkpoint()
        print(f"Embedded {processed}/{len(pending)} pending images", flush=True)
    write_checkpoint()
    return {
        "image_count": len(paths),
        "newly_processed": processed,
        "embedding_dimension": SUPPORTED_BACKBONES[backbone],
        "device": active_device,
        "output_csv": str(output_csv),
    }

