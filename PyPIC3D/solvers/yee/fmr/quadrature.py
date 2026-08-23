"""Patch ownership masks and composite FMR quadrature."""

import jax.numpy as jnp

from .grids import _coordinate_tolerance
from .transfers import _canonical_storage_indices, _logical_coordinates
from .types import B_FIELD_LOCATIONS, E_FIELD_LOCATIONS


def _component_outer_mask(patch, locations, guard_cells):
    storage, logical = _canonical_storage_indices(patch, guard_cells)
    if patch.parent < 0:
        return jnp.ones(storage.shape[0], dtype=bool)

    coordinates = _logical_coordinates(patch, locations, logical)
    tolerance = _coordinate_tolerance(*coordinates)
    inside = jnp.ones(storage.shape[0], dtype=bool)
    for coordinate, lower, upper in zip(coordinates, patch.lower, patch.upper):
        inside &= (coordinate > lower + tolerance) & (coordinate < upper - tolerance)
    return inside


def _component_child_mask(patch, child, locations, guard_cells):
    storage, logical = _canonical_storage_indices(patch, guard_cells)
    coordinates = _logical_coordinates(patch, locations, logical)
    tolerance = _coordinate_tolerance(*coordinates)
    inside = jnp.ones(storage.shape[0], dtype=bool)
    for coordinate, lower, upper in zip(coordinates, child.lower, child.upper):
        inside &= (coordinate > lower + tolerance) & (coordinate < upper - tolerance)
    return inside


def build_patch_active_masks(patch, children, field_locations, guard_cells):
    """Build component ownership over one patch's canonical tile interiors."""

    tile_counts = tuple(cells // width for cells, width in zip(patch.shape, patch.tile_shape))
    active_shape = (*tile_counts, *patch.tile_shape)
    masks = []
    for locations in field_locations:
        active = _component_outer_mask(patch, locations, guard_cells)
        for child in children:
            active &= ~_component_child_mask(patch, child, locations, guard_cells)
        masks.append(active.reshape(active_shape))
    return tuple(masks)


def _child_covered_bounds(child, locations, guard_cells):
    storage, logical = _canonical_storage_indices(child, guard_cells)
    coordinates = _logical_coordinates(child, locations, logical)
    outer = _component_outer_mask(child, locations, guard_cells)
    bounds = []
    for coordinate, spacing in zip(coordinates, child.spacing):
        lower = jnp.min(jnp.where(outer, coordinate - 0.5 * spacing, jnp.inf))
        upper = jnp.max(jnp.where(outer, coordinate + 0.5 * spacing, -jnp.inf))
        bounds.append((lower, upper))
    return tuple(bounds)


def _component_composite_weights(patch, children, locations, guard_cells):
    """Return patch dual volumes not replaced by direct children."""

    _, logical = _canonical_storage_indices(patch, guard_cells)
    coordinates = _logical_coordinates(patch, locations, logical)
    patch_volume = jnp.prod(jnp.asarray(patch.spacing))
    overlap_volume = jnp.zeros(logical.shape[0], dtype=patch_volume.dtype)

    for child in children:
        child_overlap = jnp.ones(logical.shape[0], dtype=patch_volume.dtype)
        for coordinate, spacing, (covered_lower, covered_upper) in zip(
            coordinates,
            patch.spacing,
            _child_covered_bounds(child, locations, guard_cells),
        ):
            dual_lower = coordinate - 0.5 * spacing
            dual_upper = coordinate + 0.5 * spacing
            child_overlap *= jnp.maximum(
                jnp.minimum(dual_upper, covered_upper)
                - jnp.maximum(dual_lower, covered_lower),
                0.0,
            )
        overlap_volume += child_overlap

    weight = jnp.maximum(patch_volume - overlap_volume, 0.0)
    zero_tolerance = 32.0 * jnp.finfo(weight.dtype).eps * patch_volume
    weight = jnp.where(weight > zero_tolerance, weight, 0.0)
    weight *= _component_outer_mask(patch, locations, guard_cells)

    tile_counts = tuple(cells // width for cells, width in zip(patch.shape, patch.tile_shape))
    return weight.reshape((*tile_counts, *patch.tile_shape))


def build_fmr_quadrature_weights(patches, patch_runtimes, guard_cells):
    """Build patch-major geometric quadrature weights for E and B."""

    children = tuple(
        tuple(candidate for candidate in patches if candidate.parent == patch.index)
        for patch in patches
    )
    e_weights = []
    b_weights = []
    for patch, runtime, patch_children in zip(patches, patch_runtimes, children):
        patch_e_weights = tuple(
            _component_composite_weights(patch, patch_children, locations, guard_cells)
            for locations in E_FIELD_LOCATIONS
        )
        patch_b_weights = tuple(
            _component_composite_weights(patch, patch_children, locations, guard_cells) * mask
            for locations, mask in zip(B_FIELD_LOCATIONS, runtime.b_active_masks)
        )
        e_weights.append(patch_e_weights)
        b_weights.append(patch_b_weights)
    return tuple(e_weights), tuple(b_weights)
