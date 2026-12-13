"""Construction, seeding, and auxiliary composition for WarpX-style FMR."""

import jax.numpy as jnp
from jax.sharding import NamedSharding

from PyPIC3D.boundary_conditions import ghost_cells
from PyPIC3D.boundary_conditions.PML import initialize_tiled_pml_state, load_pml_from_toml
from PyPIC3D.boundary_conditions.grid_and_stencil import BC_ABSORBING, BC_CONDUCTING
from PyPIC3D.boundary_conditions.ghost_cells import SCALAR_TILE_SPEC

from .grids import _build_patch_grids, patch_storage_shape
from .transfers import (
    build_coincident_copy_maps,
    build_interpolation_maps,
    interpolate_fields,
)
from .types import (
    B_FIELD_LOCATIONS,
    E_FIELD_LOCATIONS,
    FMRHierarchy,
    FMRPatchPairState,
    FMRPatchRuntime,
    FMRState,
)


def _solver_static_parameters(static_parameters, solver_patch):
    """Select one patch solver's tiled boundary and PML contract."""

    return static_parameters._replace(
        tile_shape=solver_patch.tile_shape,
        field_mesh=solver_patch.field_mesh,
        boundary_conditions=(BC_CONDUCTING, BC_CONDUCTING, BC_CONDUCTING),
        particle_boundary_conditions=(BC_ABSORBING, BC_ABSORBING, BC_ABSORBING),
        pml_active=True,
        supergaussian_active=False,
        supergaussian_layers=(),
    )


def _solver_dynamic_parameters(dynamic_parameters, solver_patch, grids):
    """Use global material/time data with one patch solver's Cartesian grid."""

    return dynamic_parameters._replace(
        dx=jnp.asarray(solver_patch.spacing[0]),
        dy=jnp.asarray(solver_patch.spacing[1]),
        dz=jnp.asarray(solver_patch.spacing[2]),
        Nx=jnp.asarray(solver_patch.shape[0]),
        Ny=jnp.asarray(solver_patch.shape[1]),
        Nz=jnp.asarray(solver_patch.shape[2]),
        x_wind=jnp.asarray(solver_patch.upper[0] - solver_patch.lower[0]),
        y_wind=jnp.asarray(solver_patch.upper[1] - solver_patch.lower[1]),
        z_wind=jnp.asarray(solver_patch.upper[2] - solver_patch.lower[2]),
        grids=grids,
        fmr=None,
    )


def build_fmr_hierarchy(static_parameters, dynamic_parameters):
    """Build root-to-leaf grids and fixed transfer maps."""

    if not static_parameters.fmr_enabled:
        return None

    root_runtime = FMRPatchRuntime(
        grids=dynamic_parameters.grids,
        fine_grids=None,
        coarse_grids=None,
        parent_to_coarse_e_maps=(),
        parent_to_coarse_b_maps=(),
        coarse_to_fine_e_maps=(),
        coarse_to_fine_b_maps=(),
        fine_to_aux_e_maps=(),
        fine_to_aux_b_maps=(),
        coarse_to_aux_e_maps=(),
        coarse_to_aux_b_maps=(),
    )
    patch_runtimes = [root_runtime]

    for patch in static_parameters.fmr_patches[1:]:
        parent = static_parameters.fmr_patches[patch.parent]
        fine_grids = _build_patch_grids(
            patch.fine_solver,
            static_parameters.guard_cells,
        )
        coarse_grids = _build_patch_grids(
            patch.coarse_solver,
            static_parameters.guard_cells,
        )
        aux_grids = _build_patch_grids(patch, static_parameters.guard_cells)
        parent_to_coarse_offset = tuple(
            start - pml
            for start, pml in zip(
                patch.parent_start,
                patch.coarse_solver.pml_cells,
            )
        )

        patch_runtimes.append(FMRPatchRuntime(
            grids=aux_grids,
            fine_grids=fine_grids,
            coarse_grids=coarse_grids,
            parent_to_coarse_e_maps=build_coincident_copy_maps(
                parent,
                patch.coarse_solver,
                parent_to_coarse_offset,
                static_parameters.guard_cells,
            ),
            parent_to_coarse_b_maps=build_coincident_copy_maps(
                parent,
                patch.coarse_solver,
                parent_to_coarse_offset,
                static_parameters.guard_cells,
            ),
            coarse_to_fine_e_maps=build_interpolation_maps(
                patch.coarse_solver,
                patch.fine_solver,
                E_FIELD_LOCATIONS,
                static_parameters.guard_cells,
            ),
            coarse_to_fine_b_maps=build_interpolation_maps(
                patch.coarse_solver,
                patch.fine_solver,
                B_FIELD_LOCATIONS,
                static_parameters.guard_cells,
            ),
            fine_to_aux_e_maps=build_coincident_copy_maps(
                patch.fine_solver,
                patch,
                patch.fine_solver.pml_cells,
                static_parameters.guard_cells,
            ),
            fine_to_aux_b_maps=build_coincident_copy_maps(
                patch.fine_solver,
                patch,
                patch.fine_solver.pml_cells,
                static_parameters.guard_cells,
            ),
            coarse_to_aux_e_maps=build_interpolation_maps(
                patch.coarse_solver,
                patch,
                E_FIELD_LOCATIONS,
                static_parameters.guard_cells,
            ),
            coarse_to_aux_b_maps=build_interpolation_maps(
                patch.coarse_solver,
                patch,
                B_FIELD_LOCATIONS,
                static_parameters.guard_cells,
            ),
        ))

    return FMRHierarchy(patches=tuple(patch_runtimes))


def _patch_vector(patch, guard_cells, templates):
    shape = patch_storage_shape(patch, guard_cells)
    sharding = NamedSharding(patch.field_mesh, SCALAR_TILE_SPEC)
    return tuple(
        jnp.zeros(shape, dtype=template.dtype, device=sharding)
        for template in templates
    )


def _refresh_patch(field, static_parameters, solver_patch):
    patch_static = _solver_static_parameters(static_parameters, solver_patch)
    return ghost_cells.update_tiled_vector_ghost_cells(
        field,
        patch_static,
        static_parameters.guard_cells,
    )


def _pml_state(static_parameters, dynamic_parameters, patch, solver_patch, grids):
    raw_pml = []
    for axis, thickness in zip(("x", "y", "z"), solver_patch.pml_cells):
        for sign in ("-", "+"):
            raw_pml.append({
                "wall": f"{sign}{axis}",
                "thickness": thickness,
                "order": patch.pml_order,
                "target_reflection": patch.pml_target_reflection,
            })

    patch_static = _solver_static_parameters(static_parameters, solver_patch)
    patch_dynamic = _solver_dynamic_parameters(dynamic_parameters, solver_patch, grids)
    _, _, _, _, profiles = load_pml_from_toml(raw_pml, patch_static, patch_dynamic)
    return initialize_tiled_pml_state(
        patch_static,
        patch_dynamic,
        profiles,
        solver_patch.tile_shape,
    )


def _compose_patch_fields(
    E_parent,
    B_parent,
    pair,
    patch,
    runtime,
    static_parameters,
):
    """Compose one physical child from its parent and correction pair."""

    g = int(static_parameters.guard_cells)

    E_coarse_template = _patch_vector(
        patch.coarse_solver, g, E_parent
    )
    B_coarse_template = _patch_vector(
        patch.coarse_solver, g, B_parent
    )
    E_parent_on_coarse = interpolate_fields(
        E_parent,
        E_coarse_template,
        runtime.parent_to_coarse_e_maps,
        patch.coarse_solver.field_mesh,
    )
    B_parent_on_coarse = interpolate_fields(
        B_parent,
        B_coarse_template,
        runtime.parent_to_coarse_b_maps,
        patch.coarse_solver.field_mesh,
    )
    E_difference = tuple(
        parent - coarse
        for parent, coarse in zip(E_parent_on_coarse, pair.E_coarse)
    )
    B_difference = tuple(
        parent - coarse
        for parent, coarse in zip(B_parent_on_coarse, pair.B_coarse)
    )

    E_aux_template = _patch_vector(patch, g, E_parent)
    B_aux_template = _patch_vector(patch, g, B_parent)
    E_parent_correction = interpolate_fields(
        E_difference,
        E_aux_template,
        runtime.coarse_to_aux_e_maps,
        patch.field_mesh,
    )
    B_parent_correction = interpolate_fields(
        B_difference,
        B_aux_template,
        runtime.coarse_to_aux_b_maps,
        patch.field_mesh,
    )
    E_fine_core = interpolate_fields(
        pair.E_fine,
        E_aux_template,
        runtime.fine_to_aux_e_maps,
        patch.field_mesh,
    )
    B_fine_core = interpolate_fields(
        pair.B_fine,
        B_aux_template,
        runtime.fine_to_aux_b_maps,
        patch.field_mesh,
    )
    E_aux = tuple(
        fine + parent
        for fine, parent in zip(E_fine_core, E_parent_correction)
    )
    B_aux = tuple(
        fine + parent
        for fine, parent in zip(B_fine_core, B_parent_correction)
    )
    return E_aux, B_aux


def compose_fmr_auxiliary_fields(
    E_root,
    B_root,
    fmr_state,
    static_parameters,
    dynamic_parameters,
):
    """Compose all physical patch fields from root to deepest child."""

    E_patches = [E_root]
    B_patches = [B_root]

    for patch, runtime, pair in zip(
        static_parameters.fmr_patches[1:],
        dynamic_parameters.fmr.patches[1:],
        fmr_state.patch_pairs,
    ):
        E_aux, B_aux = _compose_patch_fields(
            E_patches[patch.parent],
            B_patches[patch.parent],
            pair,
            patch,
            runtime,
            static_parameters,
        )
        E_patches.append(E_aux)
        B_patches.append(B_aux)

    return tuple(E_patches), tuple(B_patches)


def initialize_fmr_fields_from_root(
    E_root,
    B_root,
    J_root,
    static_parameters,
    dynamic_parameters,
):
    """Seed every correction pair from its composed physical parent."""

    g = int(static_parameters.guard_cells)
    J_root = tuple(jnp.zeros_like(component) for component in J_root)

    E_root = ghost_cells.update_tiled_vector_ghost_cells(E_root, static_parameters, g)
    B_root = ghost_cells.update_tiled_vector_ghost_cells(B_root, static_parameters, g)

    E_patches = [E_root]
    B_patches = [B_root]
    patch_pairs = []

    for patch, runtime in zip(
        static_parameters.fmr_patches[1:],
        dynamic_parameters.fmr.patches[1:],
    ):
        E_parent = E_patches[patch.parent]
        B_parent = B_patches[patch.parent]

        E_coarse = interpolate_fields(
            E_parent,
            _patch_vector(patch.coarse_solver, g, E_parent),
            runtime.parent_to_coarse_e_maps,
            patch.coarse_solver.field_mesh,
        )
        B_coarse = interpolate_fields(
            B_parent,
            _patch_vector(patch.coarse_solver, g, B_parent),
            runtime.parent_to_coarse_b_maps,
            patch.coarse_solver.field_mesh,
        )
        E_coarse = _refresh_patch(E_coarse, static_parameters, patch.coarse_solver)
        B_coarse = _refresh_patch(B_coarse, static_parameters, patch.coarse_solver)

        E_fine = interpolate_fields(
            E_coarse,
            _patch_vector(patch.fine_solver, g, E_parent),
            runtime.coarse_to_fine_e_maps,
            patch.fine_solver.field_mesh,
        )
        B_fine = interpolate_fields(
            B_coarse,
            _patch_vector(patch.fine_solver, g, B_parent),
            runtime.coarse_to_fine_b_maps,
            patch.fine_solver.field_mesh,
        )
        E_fine = _refresh_patch(E_fine, static_parameters, patch.fine_solver)
        B_fine = _refresh_patch(B_fine, static_parameters, patch.fine_solver)

        pair = FMRPatchPairState(
            E_fine=E_fine,
            B_fine=B_fine,
            E_coarse=E_coarse,
            B_coarse=B_coarse,
            fine_pml=_pml_state(
                static_parameters,
                dynamic_parameters,
                patch,
                patch.fine_solver,
                runtime.fine_grids,
            ),
            coarse_pml=_pml_state(
                static_parameters,
                dynamic_parameters,
                patch,
                patch.coarse_solver,
                runtime.coarse_grids,
            ),
        )
        patch_pairs.append(pair)

        E_aux, B_aux = _compose_patch_fields(
            E_parent,
            B_parent,
            pair,
            patch,
            runtime,
            static_parameters,
        )
        E_patches.append(E_aux)
        B_patches.append(B_aux)

    fmr_state = FMRState(root_pml=None, patch_pairs=tuple(patch_pairs))
    J_patches = [J_root]
    J_patches.extend(
        tuple(jnp.zeros_like(component) for component in E_aux)
        for E_aux in E_patches[1:]
    )
    return tuple(E_patches), tuple(B_patches), tuple(J_patches), fmr_state
