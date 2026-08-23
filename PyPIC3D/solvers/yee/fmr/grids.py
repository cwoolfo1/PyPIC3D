"""FMR patch-grid construction and tiled coordinate helpers."""

from types import SimpleNamespace

import jax.numpy as jnp

from PyPIC3D.utilities.grids import build_tiled_yee_grids, build_yee_grid
from PyPIC3D.utilities.parameters import GridParameters


def _build_patch_grids(patch, guard_cells):
    dynamic_setup = SimpleNamespace(
        dx=patch.spacing[0],
        dy=patch.spacing[1],
        dz=patch.spacing[2],
        Nx=patch.shape[0],
        Ny=patch.shape[1],
        Nz=patch.shape[2],
        x_wind=patch.upper[0] - patch.lower[0],
        y_wind=patch.upper[1] - patch.lower[1],
        z_wind=patch.upper[2] - patch.lower[2],
        x_min=patch.lower[0],
        y_min=patch.lower[1],
        z_min=patch.lower[2],
    )
    center_grid, vertex_grid = build_yee_grid(dynamic_setup)

    static_setup = SimpleNamespace(tile_shape=patch.tile_shape, guard_cells=guard_cells)
    tiled_setup = SimpleNamespace(
        **dynamic_setup.__dict__,
        grids=SimpleNamespace(center=center_grid, vertex=vertex_grid),
    )
    tiled_center_grid, tiled_vertex_grid = build_tiled_yee_grids(static_setup, tiled_setup)

    return GridParameters(
        vertex=vertex_grid,
        center=center_grid,
        tiled_vertex_grid=tiled_vertex_grid,
        tiled_center_grid=tiled_center_grid,
    )


def component_coordinate_axes(patch, locations, guard_cells):
    """Return global component axes including the patch guard depth."""

    g = int(guard_cells)
    axes = []
    for cells, lower, spacing, location in zip(
        patch.shape,
        patch.lower,
        patch.spacing,
        locations,
    ):
        offset = 0.5 if location == "V" else 0.0
        indices = jnp.arange(-g, cells + g)
        axes.append(lower + (indices + offset) * spacing)
    return tuple(axes)


def component_tiled_coordinates(grids, locations):
    """Return broadcast tile-local x/y/z coordinates for one Yee component."""

    coordinates = []
    for axis, location in enumerate(locations):
        tiled_grid = grids.tiled_vertex_grid if location == "V" else grids.tiled_center_grid
        shape = [*tiled_grid[axis].shape[:3], 1, 1, 1]
        shape[3 + axis] = tiled_grid[axis].shape[-1]
        coordinates.append(tiled_grid[axis].reshape(shape))
    return tuple(coordinates)


def patch_storage_shape(patch, guard_cells):
    """Return the six-dimensional tiled scalar storage shape for one patch."""

    g = int(guard_cells)
    tile_counts = tuple(cells // width for cells, width in zip(patch.shape, patch.tile_shape))
    local_shape = tuple(width + 2 * g for width in patch.tile_shape)
    return (*tile_counts, *local_shape)


def _coordinate_tolerance(*axes):
    dtype = jnp.result_type(*(axis.dtype for axis in axes))
    axis_scales = jnp.stack(tuple(jnp.max(jnp.abs(axis)) for axis in axes))
    scale = jnp.maximum(jnp.asarray(1.0, dtype=dtype), jnp.max(axis_scales))
    return 32.0 * jnp.finfo(dtype).eps * scale
