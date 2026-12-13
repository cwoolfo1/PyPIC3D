"""Geometry, transfer, and field state for WarpX-style FMR."""

from typing import NamedTuple

import jax

from PyPIC3D.utilities.parameters import GridParameters


E_FIELD_LOCATIONS = (("V", "C", "C"), ("C", "V", "C"), ("C", "C", "V"))
B_FIELD_LOCATIONS = (("C", "V", "V"), ("V", "C", "V"), ("V", "V", "C"))


class FMRSolverPatch(NamedTuple):
    """One single-tile Maxwell grid, including its in-grid PML cells."""

    shape: tuple
    spacing: tuple
    lower: tuple
    upper: tuple
    pml_cells: tuple
    tile_shape: tuple
    field_mesh: object


class FMRPatch(NamedTuple):
    """The physical refined core and its fine/coarse correction solvers."""

    index: int
    depth: int
    parent: int
    refinement_ratio: int
    parent_start: tuple
    parent_stop: tuple
    shape: tuple
    spacing: tuple
    lower: tuple
    upper: tuple
    tile_shape: tuple
    field_mesh: object
    pml_cells: tuple
    pml_order: float
    pml_target_reflection: float
    fine_solver: object
    coarse_solver: object


class FMRTransferMap(NamedTuple):
    """Fixed component-aware transfer into one target grid."""

    target_indices: jax.Array
    source_indices: jax.Array
    weights: jax.Array


class FMRPatchRuntime(NamedTuple):
    """Grids and transfers for one parent-linked refinement patch."""

    grids: GridParameters
    fine_grids: GridParameters
    coarse_grids: GridParameters
    parent_to_coarse_e_maps: tuple
    parent_to_coarse_b_maps: tuple
    coarse_to_fine_e_maps: tuple
    coarse_to_fine_b_maps: tuple
    fine_to_aux_e_maps: tuple
    fine_to_aux_b_maps: tuple
    coarse_to_aux_e_maps: tuple
    coarse_to_aux_b_maps: tuple


class FMRHierarchy(NamedTuple):
    """Dynamic runtime data for the root and ordered refinement chain."""

    patches: tuple


class FMRPatchPairState(NamedTuple):
    """Independently evolved fine/coarse correction fields and ADE memories."""

    E_fine: tuple
    B_fine: tuple
    E_coarse: tuple
    B_coarse: tuple
    fine_pml: tuple
    coarse_pml: tuple


class FMRState(NamedTuple):
    """Field-only FMR evolution state stored in the solver PML-state slot."""

    root_pml: object
    patch_pairs: tuple
