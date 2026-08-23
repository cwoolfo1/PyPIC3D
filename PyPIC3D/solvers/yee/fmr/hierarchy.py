"""Construction and synchronization of the tiled FMR patch tree."""

import jax.numpy as jnp

from PyPIC3D.boundary_conditions import ghost_cells
from PyPIC3D.boundary_conditions.grid_and_stencil import BC_CONSTANT

from .grids import _build_patch_grids, patch_storage_shape
from .quadrature import build_patch_active_masks
from .transfers import (
    build_b_transfer_maps,
    build_e_transfer_maps,
    interpolate_coarse_to_fine,
    interpolate_fine_to_coarse,
)
from .types import (
    B_FIELD_LOCATIONS,
    E_FIELD_LOCATIONS,
    FMRHierarchy,
    FMRInterfaceData,
    FMRPatchRuntime,
)


def _patch_static_parameters(static_parameters, patch):
    boundary_conditions = (
        static_parameters.boundary_conditions
        if patch.parent < 0
        else (BC_CONSTANT, BC_CONSTANT, BC_CONSTANT)
    )
    return static_parameters._replace(
        tile_shape=patch.tile_shape,
        field_mesh=patch.field_mesh,
        boundary_conditions=boundary_conditions,
    )


def build_fmr_hierarchy(static_parameters, dynamic_parameters):
    """Build patch grids, ownership masks, and parent-child transfers once."""

    if not static_parameters.fmr_enabled:
        return None
    patches = static_parameters.fmr_patches
    if len(patches) < 2:
        raise ValueError("Field-only FMR requires an implicit root and at least one refinement patch.")
    if int(static_parameters.guard_cells) < 2:
        raise ValueError("FMR differencing requires at least two guard cells.")

    patch_grids = [dynamic_parameters.grids]
    patch_grids.extend(
        _build_patch_grids(patch, static_parameters.guard_cells)
        for patch in patches[1:]
    )
    runtimes = []
    for patch, grids in zip(patches, patch_grids):
        children = tuple(candidate for candidate in patches if candidate.parent == patch.index)
        runtimes.append(
            FMRPatchRuntime(
                grids=grids,
                e_active_masks=build_patch_active_masks(
                    patch,
                    children,
                    E_FIELD_LOCATIONS,
                    static_parameters.guard_cells,
                ),
                b_active_masks=build_patch_active_masks(
                    patch,
                    children,
                    B_FIELD_LOCATIONS,
                    static_parameters.guard_cells,
                ),
            )
        )

    interfaces = []
    for child in patches[1:]:
        parent = patches[child.parent]
        parent_runtime = runtimes[parent.index]
        child_runtime = runtimes[child.index]
        e_coarse_to_fine, e_fine_to_coarse = build_e_transfer_maps(
            parent,
            child,
            parent_runtime,
            child_runtime,
            static_parameters.guard_cells,
        )
        b_coarse_to_fine, b_fine_to_coarse = build_b_transfer_maps(
            parent,
            child,
            parent_runtime,
            child_runtime,
            static_parameters.guard_cells,
        )
        interfaces.append(
            FMRInterfaceData(
                parent=parent.index,
                child=child.index,
                e_coarse_to_fine_maps=e_coarse_to_fine,
                b_coarse_to_fine_maps=b_coarse_to_fine,
                e_fine_to_coarse_maps=e_fine_to_coarse,
                b_fine_to_coarse_maps=b_fine_to_coarse,
            )
        )
    return FMRHierarchy(patches=tuple(runtimes), interfaces=tuple(interfaces))


def _patch_vector(patch, guard_cells, templates):
    shape = patch_storage_shape(patch, guard_cells)
    return tuple(jnp.zeros(shape, dtype=template.dtype) for template in templates)


def initialize_fmr_patch_fields(E0, B0, J0, static_parameters, dynamic_parameters):
    """Allocate fine-patch fields and package patch-major E/B/J tuples."""

    E = [E0]
    B = [B0]
    J = [J0]
    for patch in static_parameters.fmr_patches[1:]:
        E.append(_patch_vector(patch, static_parameters.guard_cells, E0))
        B.append(_patch_vector(patch, static_parameters.guard_cells, B0))
        J.append(_patch_vector(patch, static_parameters.guard_cells, J0))

    # Root fields have already had their ordinary Yee halos populated.  Fill
    # each child interface in parent-before-child order without compiling the
    # distributed timestep synchronization during initialization.
    for interface in dynamic_parameters.fmr.interfaces:
        E[interface.child] = interpolate_coarse_to_fine(
            E[interface.parent],
            E[interface.child],
            interface.e_coarse_to_fine_maps,
        )
    return tuple(E), tuple(B), tuple(J)


def _synchronize_patches(
    field_patches,
    static_parameters,
    dynamic_parameters,
    coarse_to_fine_name,
    fine_to_coarse_name,
):
    """Restrict deepest-first, then refresh and prolong root-to-leaf."""

    fields = list(field_patches)
    interfaces = dynamic_parameters.fmr.interfaces

    for interface in reversed(interfaces):
        maps = getattr(interface, fine_to_coarse_name)
        fields[interface.parent] = interpolate_fine_to_coarse(
            fields[interface.child],
            fields[interface.parent],
            maps,
        )

    for patch in static_parameters.fmr_patches:
        patch_static = _patch_static_parameters(static_parameters, patch)
        fields[patch.index] = ghost_cells.update_tiled_vector_ghost_cells(
            fields[patch.index],
            patch_static,
            static_parameters.guard_cells,
        )
        if patch.parent >= 0:
            interface = interfaces[patch.index - 1]
            maps = getattr(interface, coarse_to_fine_name)
            fields[patch.index] = interpolate_coarse_to_fine(
                fields[patch.parent],
                fields[patch.index],
                maps,
            )

    return tuple(fields)


def synchronize_e_patches(E_patches, static_parameters, dynamic_parameters):
    return _synchronize_patches(
        E_patches,
        static_parameters,
        dynamic_parameters,
        "e_coarse_to_fine_maps",
        "e_fine_to_coarse_maps",
    )


def synchronize_b_patches(B_patches, static_parameters, dynamic_parameters):
    return _synchronize_patches(
        B_patches,
        static_parameters,
        dynamic_parameters,
        "b_coarse_to_fine_maps",
        "b_fine_to_coarse_maps",
    )
