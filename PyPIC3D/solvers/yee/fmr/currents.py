"""Direct-current deposition and Yee-staggered restriction for FMR."""

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding

from PyPIC3D.boundary_conditions.ghost_cells import (
    BC_TYPE_PARTICLE,
    SCALAR_TILE_SPEC,
    update_tiled_vector_ghost_cells,
)
from PyPIC3D.deposition.J_from_rhov import J_from_rhov

from .hierarchy import _solver_static_parameters
from .particles import (
    _physical_dynamic_parameters,
    _physical_static_parameters,
    deposition_views,
)


def _tiled_core_to_global(component, tile_shape, guard_cells):
    """Assemble only physical tile interiors with JAX array operations."""

    g = int(guard_cells)
    ntx, nty, ntz = component.shape[:3]
    tx, ty, tz = (int(width) for width in tile_shape)
    core = component[:, :, :, g:g + tx, g:g + ty, g:g + tz]
    return core.transpose((0, 3, 1, 4, 2, 5)).reshape(
        (ntx * tx, nty * ty, ntz * tz)
    )


def _global_core_to_tiled(component, patch, guard_cells):
    """Split a physical global array into compact tiles with zero guards."""

    g = int(guard_cells)
    tx, ty, tz = (int(width) for width in patch.tile_shape)
    ntx, nty, ntz = (
        int(cells // width) for cells, width in zip(patch.shape, patch.tile_shape)
    )
    tiled = component.reshape((ntx, tx, nty, ty, ntz, tz))
    tiled = tiled.transpose((0, 2, 4, 1, 3, 5))
    tiled = jnp.pad(tiled, ((0, 0), (0, 0), (0, 0), (g, g), (g, g), (g, g)))
    return jax.lax.with_sharding_constraint(
        tiled,
        NamedSharding(patch.field_mesh, SCALAR_TILE_SPEC),
    )


def _vector_core_to_global(field, patch, guard_cells):
    return tuple(
        _tiled_core_to_global(component, patch.tile_shape, guard_cells)
        for component in field
    )


def _global_vector_to_physical_tiled(
    field,
    patch,
    static_parameters,
):
    g = int(static_parameters.guard_cells)
    tiled = tuple(_global_core_to_tiled(component, patch, g) for component in field)
    patch_static = _physical_static_parameters(static_parameters, patch)
    return update_tiled_vector_ghost_cells(
        tiled,
        patch_static,
        g,
        bc_type=BC_TYPE_PARTICLE,
    )


def restrict_yee_current(fine_current):
    """Restrict ratio-2 edge-centered current to its parent Yee grid."""

    Jx, Jy, Jz = fine_current
    Jx_coarse = 0.5 * (
        Jx[0::2, 0::2, 0::2] + Jx[1::2, 0::2, 0::2]
    )
    Jy_coarse = 0.5 * (
        Jy[0::2, 0::2, 0::2] + Jy[0::2, 1::2, 0::2]
    )
    Jz_coarse = 0.5 * (
        Jz[0::2, 0::2, 0::2] + Jz[0::2, 0::2, 1::2]
    )
    return Jx_coarse, Jy_coarse, Jz_coarse


def _solver_current_from_core(core_current, solver_patch, core_offset, static_parameters):
    """Place physical source current in a padded correction solver."""

    solver_current = []
    slices = tuple(
        slice(offset, offset + width)
        for offset, width in zip(core_offset, core_current[0].shape)
    )
    for component in core_current:
        global_solver = jnp.zeros(solver_patch.shape, dtype=component.dtype)
        global_solver = global_solver.at[slices].set(component)
        solver_current.append(
            _global_core_to_tiled(global_solver, solver_patch, static_parameters.guard_cells)
        )

    solver_static = _solver_static_parameters(static_parameters, solver_patch)
    return update_tiled_vector_ghost_cells(
        tuple(solver_current),
        solver_static,
        static_parameters.guard_cells,
        bc_type=BC_TYPE_PARTICLE,
    )


def deposit_fmr_current(
    particle_levels,
    species_config,
    J_templates,
    static_parameters,
    dynamic_parameters,
):
    """Deposit level currents and recursively add restricted child sources."""

    views, _sources, overflow = deposition_views(particle_levels, static_parameters)
    deposited = []

    for view, J_template, patch, runtime in zip(
        views,
        J_templates,
        static_parameters.fmr_patches,
        dynamic_parameters.fmr.patches,
    ):
        patch_static = _physical_static_parameters(static_parameters, patch)
        patch_dynamic = _physical_dynamic_parameters(dynamic_parameters, patch, runtime)
        deposited.append(
            J_from_rhov(
                view,
                species_config,
                J_template,
                patch_static,
                patch_dynamic,
            )
        )

    g = int(static_parameters.guard_cells)
    global_currents = [
        list(_vector_core_to_global(field, patch, g))
        for field, patch in zip(deposited, static_parameters.fmr_patches)
    ]
    fine_solver_currents = [None] * (len(global_currents) - 1)
    coarse_solver_currents = [None] * (len(global_currents) - 1)

    for level in range(len(global_currents) - 1, 0, -1):
        patch = static_parameters.fmr_patches[level]
        parent = patch.parent
        fine_current = tuple(global_currents[level])
        coarse_current = restrict_yee_current(fine_current)

        fine_solver_currents[level - 1] = _solver_current_from_core(
            fine_current,
            patch.fine_solver,
            patch.fine_solver.pml_cells,
            static_parameters,
        )
        coarse_solver_currents[level - 1] = _solver_current_from_core(
            coarse_current,
            patch.coarse_solver,
            patch.coarse_solver.pml_cells,
            static_parameters,
        )

        parent_slices = tuple(
            slice(start, stop)
            for start, stop in zip(patch.parent_start, patch.parent_stop)
        )
        for component in range(3):
            global_currents[parent][component] = global_currents[parent][component].at[
                parent_slices
            ].add(coarse_current[component])

    physical_currents = tuple(
        _global_vector_to_physical_tiled(
            tuple(field),
            patch,
            static_parameters,
        )
        for field, patch in zip(
            global_currents,
            static_parameters.fmr_patches,
        )
    )
    return (
        physical_currents,
        tuple(fine_solver_currents),
        tuple(coarse_solver_currents),
        overflow,
    )
