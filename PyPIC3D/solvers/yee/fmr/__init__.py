"""Supported entry points for the field-only Yee FMR patch tree."""

from .config import load_fmr_patches, validate_fmr_configuration
from .hierarchy import (
    build_fmr_hierarchy,
    initialize_fmr_patch_fields,
    synchronize_b_patches,
    synchronize_e_patches,
)
from .time_loop import time_loop_electrodynamic_fmr_fields
from .types import B_FIELD_LOCATIONS, E_FIELD_LOCATIONS


__all__ = [
    "B_FIELD_LOCATIONS",
    "E_FIELD_LOCATIONS",
    "build_fmr_hierarchy",
    "initialize_fmr_patch_fields",
    "load_fmr_patches",
    "synchronize_b_patches",
    "synchronize_e_patches",
    "time_loop_electrodynamic_fmr_fields",
    "validate_fmr_configuration",
]
