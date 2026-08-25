"""Fourth-order and coincident transfers for WarpX-style FMR fields."""

from itertools import product

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from .grids import patch_storage_shape
from .types import FMRTransferMap


def _canonical_storage_indices(patch, guard_cells):
    """Return active tiled-storage addresses and logical grid indices."""

    g = int(guard_cells)
    tile_counts = tuple(cells // width for cells, width in zip(patch.shape, patch.tile_shape))
    axes = tuple(jnp.arange(width, dtype=jnp.int32) for width in (*tile_counts, *patch.tile_shape))
    indices = jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1).reshape((-1, 6))
    tiles = indices[:, :3]
    local = indices[:, 3:]
    storage = jnp.concatenate((tiles, local + g), axis=1)
    logical = tiles * jnp.asarray(patch.tile_shape, dtype=jnp.int32) + local
    return storage.astype(jnp.int32), logical.astype(jnp.int32)


def _storage_logical_indices(indices, patch, guard_cells):
    g = int(guard_cells)
    return (
        indices[:, :3] * jnp.asarray(patch.tile_shape, dtype=jnp.int32)
        + indices[:, 3:]
        - g
    )


def _canonical_storage_from_logical(logical, patch, guard_cells):
    g = int(guard_cells)
    tile_shape = jnp.asarray(patch.tile_shape, dtype=jnp.int32)
    tiles = logical // tile_shape
    local = logical % tile_shape + g
    return jnp.concatenate((tiles, local), axis=-1).astype(jnp.int32)


def _flat_storage_indices(indices, patch, guard_cells):
    shape = patch_storage_shape(patch, guard_cells)
    return jnp.ravel_multi_index(tuple(indices[..., axis] for axis in range(6)), shape)


def _logical_coordinates(patch, locations, logical):
    return tuple(
        patch.lower[axis]
        + (logical[:, axis] + (0.5 if location == "V" else 0.0)) * patch.spacing[axis]
        for axis, location in enumerate(locations)
    )


def _nearest_indices(source_axis, targets, width=4):
    distances = jnp.abs(targets[:, jnp.newaxis] - source_axis[jnp.newaxis, :])
    indices = jnp.argsort(distances, axis=1, stable=True)[:, :width]
    return jnp.sort(indices, axis=1).astype(jnp.int32)


def _fourth_order_lagrange_axis_stencil(source_axis, targets):
    indices = _nearest_indices(source_axis, targets)
    x = targets
    x0 = source_axis[indices[:, 0]]
    x1 = source_axis[indices[:, 1]]
    x2 = source_axis[indices[:, 2]]
    x3 = source_axis[indices[:, 3]]
    w0 = (x-x1)*(x-x2)*(x-x3) / ((x0-x1)*(x0-x2)*(x0-x3))
    w1 = (x-x0)*(x-x2)*(x-x3) / ((x1-x0)*(x1-x2)*(x1-x3))
    w2 = (x-x0)*(x-x1)*(x-x3) / ((x2-x0)*(x2-x1)*(x2-x3))
    w3 = (x-x0)*(x-x1)*(x-x2) / ((x3-x0)*(x3-x1)*(x3-x2))
    return indices, jnp.stack((w0, w1, w2, w3), axis=1)


def _tensor_product_stencil(axis_indices, axis_weights):
    donor_offsets = jnp.asarray(tuple(product(range(4), repeat=3)), dtype=jnp.int32)
    source_indices = jnp.stack(
        tuple(indices[:, donor_offsets[:, axis]] for axis, indices in enumerate(axis_indices)),
        axis=2,
    )
    donor_weights = jnp.stack(
        tuple(weights[:, donor_offsets[:, axis]] for axis, weights in enumerate(axis_weights)),
        axis=2,
    )
    return source_indices, jnp.prod(donor_weights, axis=2)


def _build_interpolation_map(source_patch, target_patch, locations, guard_cells):
    target_storage, target_logical = _canonical_storage_indices(target_patch, guard_cells)
    target_coordinates = _logical_coordinates(target_patch, locations, target_logical)
    source_axes = tuple(
        lower + (jnp.arange(cells) + (0.5 if location == "V" else 0.0)) * spacing
        for cells, lower, spacing, location in zip(
            source_patch.shape,
            source_patch.lower,
            source_patch.spacing,
            locations,
        )
    )
    axis_stencils = tuple(
        _fourth_order_lagrange_axis_stencil(source_axis, targets)
        for source_axis, targets in zip(source_axes, target_coordinates)
    )
    donor_logical, weights = _tensor_product_stencil(
        tuple(stencil[0] for stencil in axis_stencils),
        tuple(stencil[1] for stencil in axis_stencils),
    )
    donor_storage = _canonical_storage_from_logical(donor_logical, source_patch, guard_cells)
    return FMRTransferMap(
        target_indices=_flat_storage_indices(target_storage, target_patch, guard_cells),
        source_indices=_flat_storage_indices(donor_storage, source_patch, guard_cells),
        weights=weights,
    )


def build_interpolation_maps(source_patch, target_patch, field_locations, guard_cells):
    """Build one fourth-order map for each staggered vector component."""

    return tuple(
        _build_interpolation_map(source_patch, target_patch, locations, guard_cells)
        for locations in field_locations
    )


def build_coincident_copy_maps(source_patch, target_patch, source_offset, guard_cells):
    """Build exact source gathers for two equally spaced, aligned grids."""

    target_storage, target_logical = _canonical_storage_indices(target_patch, guard_cells)
    source_logical = target_logical + jnp.asarray(source_offset, dtype=jnp.int32)
    source_storage = _canonical_storage_from_logical(source_logical, source_patch, guard_cells)
    transfer_map = FMRTransferMap(
        target_indices=_flat_storage_indices(target_storage, target_patch, guard_cells),
        source_indices=_flat_storage_indices(source_storage, source_patch, guard_cells)[:, jnp.newaxis],
        weights=jnp.ones((target_storage.shape[0], 1)),
    )
    return transfer_map, transfer_map, transfer_map


def _apply_component_map(source_component, target_component, transfer_map, target_mesh):
    source_values = source_component.reshape((-1,))[transfer_map.source_indices]
    values = jnp.sum(transfer_map.weights * source_values, axis=1)
    if target_mesh is not None:
        values = jax.device_put(values, NamedSharding(target_mesh, P(None)))
    target_flat = target_component.reshape((-1,))
    target_flat = target_flat.at[transfer_map.target_indices].set(values, unique_indices=True)
    return target_flat.reshape(target_component.shape)


def interpolate_fields(source_fields, target_fields, interpolation_maps, target_mesh=None):
    """Apply fixed maps to the three components of one staggered field."""

    return tuple(
        _apply_component_map(source, target, interpolation_map, target_mesh)
        for source, target, interpolation_map in zip(
            source_fields,
            target_fields,
            interpolation_maps,
        )
    )


def interpolate_coarse_to_fine(coarse_fields, fine_fields, interpolation_maps):
    """Compatibility name for the one-way interpolation used by FMR."""

    return interpolate_fields(coarse_fields, fine_fields, interpolation_maps)
