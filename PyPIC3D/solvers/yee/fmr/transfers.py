"""Fixed fourth-order transfers between tiled parent and child patches."""

from itertools import product

import jax.numpy as jnp

from .grids import _coordinate_tolerance, patch_storage_shape
from .types import B_FIELD_LOCATIONS, E_FIELD_LOCATIONS, FMRTransferMap


def _canonical_storage_indices(patch, guard_cells):
    """Return owning tiled-storage addresses and logical cell indices."""

    g = int(guard_cells)
    tile_counts = tuple(cells // width for cells, width in zip(patch.shape, patch.tile_shape))
    axes = tuple(
        jnp.arange(width, dtype=jnp.int32)
        for width in (*tile_counts, *patch.tile_shape)
    )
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


def _storage_indices_from_flat(indices, patch, guard_cells):
    shape = patch_storage_shape(patch, guard_cells)
    return jnp.stack(jnp.unravel_index(indices, shape), axis=-1).astype(jnp.int32)


def _logical_coordinates(patch, locations, logical):
    coordinates = []
    for axis, location in enumerate(locations):
        offset = 0.5 if location == "V" else 0.0
        coordinates.append(
            patch.lower[axis] + (logical[:, axis] + offset) * patch.spacing[axis]
        )
    return tuple(coordinates)


def _indices_strictly_inside(indices, patch, locations, bounds, guard_cells):
    logical = _storage_logical_indices(indices, patch, guard_cells)
    coordinates = _logical_coordinates(patch, locations, logical)
    tolerance = _coordinate_tolerance(*coordinates)
    inside = jnp.ones(indices.shape[0], dtype=bool)
    for coordinate, (lower, upper) in zip(coordinates, bounds):
        inside &= (coordinate > lower + tolerance) & (coordinate < upper - tolerance)
    return inside


def _closed_interface_indices(patch, locations, guard_cells):
    storage, logical = _canonical_storage_indices(patch, guard_cells)
    coordinates = _logical_coordinates(patch, locations, logical)
    tolerance = _coordinate_tolerance(*coordinates)
    on_interface = jnp.zeros(storage.shape[0], dtype=bool)
    for coordinate, lower, upper in zip(coordinates, patch.lower, patch.upper):
        on_interface |= jnp.isclose(coordinate, lower, rtol=0.0, atol=tolerance)
        on_interface |= jnp.isclose(coordinate, upper, rtol=0.0, atol=tolerance)
    return storage[on_interface]


def _strict_interior_logical_indices(patch, locations, guard_cells):
    storage, logical = _canonical_storage_indices(patch, guard_cells)
    bounds = tuple(zip(patch.lower, patch.upper))
    inside = _indices_strictly_inside(storage, patch, locations, bounds, guard_cells)
    return logical[inside]


def _unique_indices(*index_sets):
    nonempty = tuple(indices for indices in index_sets if indices.shape[0] != 0)
    if not nonempty:
        width = index_sets[0].shape[1] if index_sets else 6
        return jnp.zeros((0, width), dtype=jnp.int32)
    return jnp.unique(jnp.concatenate(nonempty, axis=0), axis=0).astype(jnp.int32)


def _nearest_indices(source_axis, source_indices, targets, width):
    source_coordinates = source_axis[source_indices]
    distances = jnp.abs(targets[:, jnp.newaxis] - source_coordinates[jnp.newaxis, :])
    local_indices = jnp.argsort(distances, axis=1, stable=True)[:, :width]
    local_indices = jnp.sort(local_indices, axis=1)
    return source_indices[local_indices].astype(jnp.int32)


def _fourth_order_lagrange_axis_stencil(source_axis, source_indices, targets):
    indices = _nearest_indices(source_axis, source_indices, targets, 4)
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


def _build_transfer_map(
    source_patch,
    target_patch,
    locations,
    source_logical_indices,
    target_storage_indices,
    guard_cells,
):
    if target_storage_indices.shape[0] == 0:
        return FMRTransferMap(
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((0, 64), dtype=jnp.int32),
            jnp.zeros((0, 64)),
        )

    target_logical = _storage_logical_indices(
        target_storage_indices,
        target_patch,
        guard_cells,
    )
    target_coordinates = _logical_coordinates(target_patch, locations, target_logical)

    source_axes = tuple(
        lower
        + (jnp.arange(cells) + (0.5 if location == "V" else 0.0)) * spacing
        for cells, lower, spacing, location in zip(
            source_patch.shape,
            source_patch.lower,
            source_patch.spacing,
            locations,
        )
    )
    source_axis_indices = tuple(
        jnp.unique(source_logical_indices[:, axis])
        for axis in range(3)
    )
    axis_stencils = tuple(
        _fourth_order_lagrange_axis_stencil(
            source_axes[axis],
            source_axis_indices[axis],
            target_coordinates[axis],
        )
        for axis in range(3)
    )
    donor_logical, weights = _tensor_product_stencil(
        tuple(stencil[0] for stencil in axis_stencils),
        tuple(stencil[1] for stencil in axis_stencils),
    )
    donor_storage = _canonical_storage_from_logical(
        donor_logical,
        source_patch,
        guard_cells,
    )
    return FMRTransferMap(
        _flat_storage_indices(target_storage_indices, target_patch, guard_cells),
        _flat_storage_indices(donor_storage, source_patch, guard_cells),
        weights,
    )


_CURL_COMPONENT_READS = (
    ((2, 1), (1, 2)),
    ((0, 2), (2, 0)),
    ((1, 0), (0, 1)),
)


def _curl_read_indices(output_active_indices, input_component, offset):
    """Return actual tile-storage addresses read by an active Yee curl."""

    reads = []
    for output_component, component_reads in enumerate(_CURL_COMPONENT_READS):
        output_indices = output_active_indices[output_component]
        for component, axis in component_reads:
            if component != input_component:
                continue
            shifted = output_indices.at[:, 3 + axis].add(offset)
            reads.extend((output_indices, shifted))
    return _unique_indices(*reads)


def _active_component_indices(patch, masks, guard_cells):
    storage, _ = _canonical_storage_indices(patch, guard_cells)
    return tuple(storage[mask.reshape(-1)] for mask in masks)


def _build_component_maps(
    parent_patch,
    child_patch,
    parent_output_masks,
    child_output_masks,
    field_locations,
    curl_offset,
    guard_cells,
):
    child_bounds = tuple(zip(child_patch.lower, child_patch.upper))
    parent_output_active = _active_component_indices(
        parent_patch,
        parent_output_masks,
        guard_cells,
    )
    child_output_active = _active_component_indices(
        child_patch,
        child_output_masks,
        guard_cells,
    )
    parent_storage, parent_logical = _canonical_storage_indices(parent_patch, guard_cells)

    coarse_to_fine_maps = []
    fine_to_coarse_maps = []
    for component, locations in enumerate(field_locations):
        child_reads = _curl_read_indices(child_output_active, component, curl_offset)
        child_read_is_owned = _indices_strictly_inside(
            child_reads,
            child_patch,
            locations,
            child_bounds,
            guard_cells,
        )
        child_targets = _unique_indices(
            _closed_interface_indices(child_patch, locations, guard_cells),
            child_reads[~child_read_is_owned],
        )

        coarse_to_fine_map = _build_transfer_map(
            parent_patch,
            child_patch,
            locations,
            parent_logical,
            child_targets,
            guard_cells,
        )
        donor_storage = _storage_indices_from_flat(
            coarse_to_fine_map.source_indices.reshape((-1,)),
            parent_patch,
            guard_cells,
        )
        covered_donors = donor_storage[
            _indices_strictly_inside(
                donor_storage,
                parent_patch,
                locations,
                child_bounds,
                guard_cells,
            )
        ]

        parent_reads = _curl_read_indices(parent_output_active, component, curl_offset)
        covered_parent_reads = parent_reads[
            _indices_strictly_inside(
                parent_reads,
                parent_patch,
                locations,
                child_bounds,
                guard_cells,
            )
        ]
        covered_logical = _storage_logical_indices(
            _unique_indices(covered_donors, covered_parent_reads),
            parent_patch,
            guard_cells,
        )
        coarse_targets = _canonical_storage_from_logical(
            jnp.unique(covered_logical, axis=0),
            parent_patch,
            guard_cells,
        )

        fine_to_coarse_map = _build_transfer_map(
            child_patch,
            parent_patch,
            locations,
            _strict_interior_logical_indices(child_patch, locations, guard_cells),
            coarse_targets,
            guard_cells,
        )
        coarse_to_fine_maps.append(coarse_to_fine_map)
        fine_to_coarse_maps.append(fine_to_coarse_map)

    return tuple(coarse_to_fine_maps), tuple(fine_to_coarse_maps)


def build_e_transfer_maps(parent_patch, child_patch, parent_runtime, child_runtime, guard_cells):
    return _build_component_maps(
        parent_patch,
        child_patch,
        parent_runtime.b_active_masks,
        child_runtime.b_active_masks,
        E_FIELD_LOCATIONS,
        1,
        guard_cells,
    )


def build_b_transfer_maps(parent_patch, child_patch, parent_runtime, child_runtime, guard_cells):
    return _build_component_maps(
        parent_patch,
        child_patch,
        parent_runtime.e_active_masks,
        child_runtime.e_active_masks,
        B_FIELD_LOCATIONS,
        -1,
        guard_cells,
    )


def _apply_component_map(source_component, target_component, transfer_map):
    source_values = source_component.reshape((-1,))[transfer_map.source_indices]
    values = jnp.sum(transfer_map.weights * source_values, axis=1)
    target_flat = target_component.reshape((-1,))
    target_flat = target_flat.at[transfer_map.target_indices].set(values, unique_indices=True)
    return target_flat.reshape(target_component.shape)


def interpolate_coarse_to_fine(coarse_fields, fine_fields, interpolation_maps):
    """Interpolate a staggered parent field into child-interface storage."""

    return tuple(
        _apply_component_map(coarse, fine, interpolation_map)
        for coarse, fine, interpolation_map in zip(
            coarse_fields,
            fine_fields,
            interpolation_maps,
        )
    )


def interpolate_fine_to_coarse(fine_fields, coarse_fields, interpolation_maps):
    """Interpolate a staggered child field into covered parent storage."""

    return tuple(
        _apply_component_map(fine, coarse, interpolation_map)
        for fine, coarse, interpolation_map in zip(
            fine_fields,
            coarse_fields,
            interpolation_maps,
        )
    )
