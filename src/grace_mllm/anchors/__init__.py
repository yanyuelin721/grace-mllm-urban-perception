"""Spatially stratified and evidence-aware anchor selection."""

from .selection import (
    DEFAULT_BUDGETS,
    REQUIRED_COLUMNS,
    RoundSpec,
    make_rounds,
    nested_anchor_sets,
    normalize,
    prepare_candidates,
    project_coordinates,
    proportional_region_schedule,
    select_master_anchors,
    tertile_bin,
)

__all__ = [
    "DEFAULT_BUDGETS",
    "REQUIRED_COLUMNS",
    "RoundSpec",
    "make_rounds",
    "nested_anchor_sets",
    "normalize",
    "prepare_candidates",
    "project_coordinates",
    "proportional_region_schedule",
    "select_master_anchors",
    "tertile_bin",
]

