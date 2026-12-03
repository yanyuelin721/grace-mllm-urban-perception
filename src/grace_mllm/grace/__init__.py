"""GRACE calibration and DINOv2 visual evidence."""

from .calibrator import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    UNCERTAINTY_COMPONENTS,
    GRACECalibrator,
    evaluate_predictions,
)
from .structure import StructureWeightedGRACE
from .embeddings import SUPPORTED_BACKBONES, choose_device, extract_dinov2_embeddings

__all__ = [
    "FEATURE_COLUMNS",
    "TARGET_COLUMNS",
    "UNCERTAINTY_COMPONENTS",
    "GRACECalibrator",
    "StructureWeightedGRACE",
    "SUPPORTED_BACKBONES",
    "choose_device",
    "evaluate_predictions",
    "extract_dinov2_embeddings",
]

