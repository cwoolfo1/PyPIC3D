"""Construction, seeding, and auxiliary composition for WarpX-style FMR."""

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from PyPIC3D.boundary_conditions import ghost_cells
from PyPIC3D.boundary_conditions.PML import initialize_tiled_pml_state, load_pml_from_toml
from PyPIC3D.boundary_conditions.grid_and_stencil import BC_CONDUCTING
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
    """Select the replicated single-tile boundary contract of a patch solver."""

    return static_parameters._replace(
        tile_shape=solver_patch.tile_shape,
        field_mesh=static_parameters.field_mesh,
        boundary_conditions=(BC_CONDUCTING, BC_CONDUCTING, BC_CONDUCTING),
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
    """Build one root/fine/coarse geometry and its fixed transfer maps."""

    if not static_parameters.fmr_enabled:
        return None
    if len(static_parameters.fmr_patches) != 2:
        raise ValueError("WarpX-style FMR requires one root and one refinement patch.")

    root, patch = static_parameters.fmr_patches
    fine_grids = _build_patch_grids(patch.fine_solver, static_parameters.guard_cells)
    coarse_grids = _build_patch_grids(patch.coarse_solver, static_parameters.guard_cells)
    aux_grids = _build_patch_grids(patch, static_parameters.guard_cells)
    root_to_coarse_offset = tuple(
        start - pml
        for start, pml in zip(patch.parent_start, patch.coarse_solver.pml_cells)
    )

    root_runtime = FMRPatchRuntime(
        grids=dynamic_parameters.grids,
        fine_grids=None,
        coarse_grids=None,
        root_to_coarse_e_maps=(),
        root_to_coarse_b_maps=(),
        coarse_to_fine_e_maps=(),
        coarse_to_fine_b_maps=(),
        coarse_to_aux_e_maps=(),
        coarse_to_aux_b_maps=(),
    )
    patch_runtime = FMRPatchRuntime(
        grids=aux_grids,
        fine_grids=fine_grids,
        coarse_grids=coarse_grids,
        root_to_coarse_e_maps=build_coincident_copy_maps(
            root,
            patch.coarse_solver,
            root_to_coarse_offset,
            static_parameters.guard_cells,
        ),
        root_to_coarse_b_maps=build_coincident_copy_maps(
            root,
            patch.coarse_solver,
            root_to_coarse_offset,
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
    )
    return FMRHierarchy(patches=(root_runtime, patch_runtime))


def _patch_vector(patch, guard_cells, templates, field_mesh=None):
    shape = patch_storage_shape(patch, guard_cells)
    mesh = patch.field_mesh if field_mesh is None else field_mesh
    partition_spec = SCALAR_TILE_SPEC if field_mesh is None else P()
    sharding = NamedSharding(mesh, partition_spec)
    return tuple(
        jnp.zeros(shape, dtype=template.dtype, device=sharding)
        for template in templates
    )


def _put_tree_on_mesh(tree, mesh, partition_spec):
    sharding = NamedSharding(mesh, partition_spec)
    return jax.tree_util.tree_map(lambda array: jax.device_put(array, sharding), tree)


def _replicate_patch_pair(pair, root_mesh):
    """Replicate patch state over the root device set for one jitted field tuple."""

    return _put_tree_on_mesh(pair, root_mesh, P())


def _replicate_patch_vector(field, root_mesh):
    return _put_tree_on_mesh(field, root_mesh, P())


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


def _fine_core_field(fine_field, patch, guard_cells, templates):
    """Copy the un-damped fine core from the padded fine solver into output storage."""

    g = int(guard_cells)
    px, py, pz = patch.fine_solver.pml_cells
    nx, ny, nz = patch.shape
    source = (
        slice(None),
        slice(None),
        slice(None),
        slice(g + px, g + px + nx),
        slice(g + py, g + py + ny),
        slice(g + pz, g + pz + nz),
    )
    target = (
        slice(None),
        slice(None),
        slice(None),
        slice(g, g + nx),
        slice(g, g + ny),
        slice(g, g + nz),
    )

    result = []
    for component, template in zip(fine_field, templates):
        result.append(template.at[target].set(component[source]))
    return tuple(result)


def compose_fmr_auxiliary_fields(
    E_root,
    B_root,
    fmr_state,
    static_parameters,
    dynamic_parameters,
):
    """Form F_aux = F_fine + I(F_root - F_coarse) on the refined core."""

    patch = static_parameters.fmr_patches[1]
    runtime = dynamic_parameters.fmr.patches[1]
    pair = fmr_state.patch_pair
    g = int(static_parameters.guard_cells)

    E_coarse_template = _patch_vector(
        patch.coarse_solver, g, E_root, static_parameters.field_mesh
    )
    B_coarse_template = _patch_vector(
        patch.coarse_solver, g, B_root, static_parameters.field_mesh
    )
    E_root_on_coarse = interpolate_fields(
        E_root,
        E_coarse_template,
        runtime.root_to_coarse_e_maps,
        static_parameters.field_mesh,
    )
    B_root_on_coarse = interpolate_fields(
        B_root,
        B_coarse_template,
        runtime.root_to_coarse_b_maps,
        static_parameters.field_mesh,
    )
    E_difference = tuple(root - coarse for root, coarse in zip(E_root_on_coarse, pair.E_coarse))
    B_difference = tuple(root - coarse for root, coarse in zip(B_root_on_coarse, pair.B_coarse))

    E_aux_template = _patch_vector(patch, g, E_root, static_parameters.field_mesh)
    B_aux_template = _patch_vector(patch, g, B_root, static_parameters.field_mesh)
    E_parent = interpolate_fields(
        E_difference,
        E_aux_template,
        runtime.coarse_to_aux_e_maps,
        static_parameters.field_mesh,
    )
    B_parent = interpolate_fields(
        B_difference,
        B_aux_template,
        runtime.coarse_to_aux_b_maps,
        static_parameters.field_mesh,
    )
    E_fine_core = _fine_core_field(pair.E_fine, patch, g, E_aux_template)
    B_fine_core = _fine_core_field(pair.B_fine, patch, g, B_aux_template)
    E_aux = tuple(fine + parent for fine, parent in zip(E_fine_core, E_parent))
    B_aux = tuple(fine + parent for fine, parent in zip(B_fine_core, B_parent))
    return (
        _replicate_patch_vector(E_aux, static_parameters.field_mesh),
        _replicate_patch_vector(B_aux, static_parameters.field_mesh),
    )


def initialize_fmr_fields_from_root(
    E_root,
    B_root,
    J_root,
    static_parameters,
    dynamic_parameters,
):
    """Seed fine/coarse corrections from root fields and compose physical output."""

    patch = static_parameters.fmr_patches[1]
    runtime = dynamic_parameters.fmr.patches[1]
    g = int(static_parameters.guard_cells)
    J_root = tuple(jnp.zeros_like(component) for component in J_root)

    E_root = ghost_cells.update_tiled_vector_ghost_cells(E_root, static_parameters, g)
    B_root = ghost_cells.update_tiled_vector_ghost_cells(B_root, static_parameters, g)
    E_coarse = interpolate_fields(
        E_root,
        _patch_vector(patch.coarse_solver, g, E_root, static_parameters.field_mesh),
        runtime.root_to_coarse_e_maps,
        static_parameters.field_mesh,
    )
    B_coarse = interpolate_fields(
        B_root,
        _patch_vector(patch.coarse_solver, g, B_root, static_parameters.field_mesh),
        runtime.root_to_coarse_b_maps,
        static_parameters.field_mesh,
    )
    E_coarse = _refresh_patch(E_coarse, static_parameters, patch.coarse_solver)
    B_coarse = _refresh_patch(B_coarse, static_parameters, patch.coarse_solver)

    E_fine = interpolate_fields(
        E_coarse,
        _patch_vector(patch.fine_solver, g, E_root, static_parameters.field_mesh),
        runtime.coarse_to_fine_e_maps,
        static_parameters.field_mesh,
    )
    B_fine = interpolate_fields(
        B_coarse,
        _patch_vector(patch.fine_solver, g, B_root, static_parameters.field_mesh),
        runtime.coarse_to_fine_b_maps,
        static_parameters.field_mesh,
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
    local_fmr_state = FMRState(root_pml=None, patch_pair=pair)
    E_aux, B_aux = compose_fmr_auxiliary_fields(
        E_root,
        B_root,
        local_fmr_state,
        static_parameters,
        dynamic_parameters,
    )
    fmr_state = FMRState(
        root_pml=None,
        patch_pair=_replicate_patch_pair(pair, static_parameters.field_mesh)
    )
    J_aux = tuple(jnp.zeros_like(component) for component in E_aux)
    return (E_root, E_aux), (B_root, B_aux), (J_root, J_aux), fmr_state
