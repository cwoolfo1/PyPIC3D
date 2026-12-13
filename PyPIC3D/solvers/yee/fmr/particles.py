"""Patch-major particle storage and coupling views for nested FMR."""

import jax
import jax.numpy as jnp

from PyPIC3D.boundary_conditions.grid_and_stencil import BC_ABSORBING
from PyPIC3D.particles.particle_class import TiledParticles
from PyPIC3D.particles.particle_tile_communication import (
    _apply_tiled_axis_boundary,
    shard_tiled_particles,
    update_tiled_particle_positions,
)
from PyPIC3D.pusher.particle_push import particle_push
from PyPIC3D.solvers.yee.time_loop import _filter_electric_field_for_particles


def _physical_static_parameters(static_parameters, patch):
    """Select the tile and internal-boundary contract of one physical level."""

    if patch.index == 0:
        return static_parameters

    return static_parameters._replace(
        tile_shape=patch.tile_shape,
        field_mesh=patch.field_mesh,
        boundary_conditions=(BC_ABSORBING, BC_ABSORBING, BC_ABSORBING),
        particle_boundary_conditions=(BC_ABSORBING, BC_ABSORBING, BC_ABSORBING),
        pml_active=False,
        supergaussian_active=False,
        supergaussian_layers=(),
    )


def _physical_dynamic_parameters(dynamic_parameters, patch, runtime):
    """Select the geometry and grids of one composed physical FMR level."""

    if patch.index == 0:
        return dynamic_parameters

    return dynamic_parameters._replace(
        dx=jnp.asarray(patch.spacing[0]),
        dy=jnp.asarray(patch.spacing[1]),
        dz=jnp.asarray(patch.spacing[2]),
        Nx=jnp.asarray(patch.shape[0]),
        Ny=jnp.asarray(patch.shape[1]),
        Nz=jnp.asarray(patch.shape[2]),
        x_wind=jnp.asarray(patch.upper[0] - patch.lower[0]),
        y_wind=jnp.asarray(patch.upper[1] - patch.lower[1]),
        z_wind=jnp.asarray(patch.upper[2] - patch.lower[2]),
        grids=runtime.grids,
        fmr=None,
    )


def _flatten_particle_levels(particle_levels):
    """Flatten all level slots while retaining their species indices."""

    x_parts = []
    u_parts = []
    active_parts = []
    species_parts = []
    level_slices = []
    start = 0

    for particles in particle_levels:
        slot_shape = particles.active.shape
        n_slots = int(particles.active.size)
        n_species = int(slot_shape[3])
        capacity = int(slot_shape[4])

        species = jnp.arange(n_species).reshape((1, 1, 1, n_species, 1))
        species = jnp.broadcast_to(species, slot_shape)

        x_parts.append(particles.x.reshape((-1, 3)))
        u_parts.append(particles.u.reshape((-1, 3)))
        active_parts.append(particles.active.reshape((-1,)))
        species_parts.append(species.reshape((-1,)))
        level_slices.append((start, start + n_slots, particles.x.shape, capacity))
        start += n_slots

    if not x_parts:
        empty_vector = jnp.zeros((0, 3))
        empty_scalar = jnp.zeros((0,), dtype=bool)
        return empty_vector, empty_vector, empty_scalar, empty_scalar.astype(jnp.int32), ()

    return (
        jnp.concatenate(x_parts, axis=0),
        jnp.concatenate(u_parts, axis=0),
        jnp.concatenate(active_parts, axis=0),
        jnp.concatenate(species_parts, axis=0),
        tuple(level_slices),
    )


def _root_particle_boundaries(x, u, active, static_parameters, dynamic_parameters):
    """Apply physical particle boundaries once before geometric redistribution."""

    lower = (
        dynamic_parameters.grids.center[0][1],
        dynamic_parameters.grids.center[1][1],
        dynamic_parameters.grids.center[2][1],
    )
    upper = (
        lower[0] + dynamic_parameters.x_wind,
        lower[1] + dynamic_parameters.y_wind,
        lower[2] + dynamic_parameters.z_wind,
    )

    x_out = x
    u_out = u
    active_out = active
    for axis in range(3):
        axis_x, axis_u, active_out = _apply_tiled_axis_boundary(
            x_out[:, axis],
            u_out[:, axis],
            active_out,
            lower[axis],
            upper[axis],
            static_parameters.particle_boundary_conditions[axis],
        )
        x_out = x_out.at[:, axis].set(axis_x)
        u_out = u_out.at[:, axis].set(axis_u)

    return x_out, u_out, active_out


def _inside_patch(x, patch, buffer_cells=0):
    lower = jnp.asarray(patch.lower) + buffer_cells * jnp.asarray(patch.spacing)
    upper = jnp.asarray(patch.upper) - buffer_cells * jnp.asarray(patch.spacing)
    return jnp.all((x >= lower) & (x < upper), axis=-1)


def _deepest_level(x, patches, buffer_cells):
    """Return the deepest effective patch containing each particle."""

    level = jnp.zeros((x.shape[0],), dtype=jnp.int32)
    for patch in patches[1:]:
        level = jnp.where(_inside_patch(x, patch, buffer_cells), patch.index, level)
    return level


def _tile_group_ids(x, species, patch, n_species):
    tile_shape = jnp.asarray(patch.tile_shape)
    spacing = jnp.asarray(patch.spacing)
    tile_counts = tuple(
        int(cells // width) for cells, width in zip(patch.shape, patch.tile_shape)
    )

    cell = jnp.floor((x - jnp.asarray(patch.lower)) / spacing).astype(jnp.int32)
    cell = jnp.clip(cell, 0, jnp.asarray(patch.shape) - 1)
    tile = cell // tile_shape
    flat_tile = (tile[:, 0] * tile_counts[1] + tile[:, 1]) * tile_counts[2] + tile[:, 2]
    return flat_tile * n_species + species


def _pack_particle_level(x, u, active, species, selected, patch, n_species, capacity):
    """Pack selected flat particles into one fixed-capacity tiled level."""

    tile_counts = tuple(
        int(cells // width) for cells, width in zip(patch.shape, patch.tile_shape)
    )
    n_groups = tile_counts[0] * tile_counts[1] * tile_counts[2] * n_species
    group_ids = _tile_group_ids(x, species, patch, n_species)
    flat_indices = jnp.arange(x.shape[0], dtype=jnp.int32)

    def pack_group(group):
        mask = active & selected & (group_ids == group)
        count = jnp.sum(mask, dtype=jnp.int32)
        source = jnp.nonzero(mask, size=capacity, fill_value=0)[0]
        packed_active = jnp.arange(capacity) < count
        packed_x = jnp.where(packed_active[:, None], x[source], 0.0)
        packed_u = jnp.where(packed_active[:, None], u[source], 0.0)
        packed_source = jnp.where(packed_active, flat_indices[source], 0)
        return packed_x, packed_u, packed_active, packed_source, count > capacity

    groups = jnp.arange(n_groups, dtype=jnp.int32)
    packed_x, packed_u, packed_active, packed_source, overflow = jax.vmap(pack_group)(groups)

    vector_shape = (*tile_counts, n_species, capacity, 3)
    scalar_shape = (*tile_counts, n_species, capacity)
    particles = TiledParticles(
        x=packed_x.reshape(vector_shape),
        u=packed_u.reshape(vector_shape),
        active=packed_active.reshape(scalar_shape),
    )
    particles = shard_tiled_particles(particles, patch)
    return particles, packed_source.reshape(scalar_shape), jnp.any(overflow)


def initialize_fmr_particles(particles, static_parameters):
    """Partition root-initialized particles into deepest geometric owners."""

    if particles.active.shape[3] == 0:
        capacity = 0
    else:
        species_counts = jnp.sum(particles.active, axis=(0, 1, 2, 4))
        capacity = int(jax.device_get(jnp.max(species_counts)))

    # A particle may migrate from any root tile into one refined tile.  Give
    # every tile enough slots for the complete population of one species; this
    # is the conservative first implementation and can be tightened later.
    old_capacity = int(particles.active.shape[-1])
    if capacity > old_capacity:
        pad = capacity - old_capacity
        particles = particles._replace(
            x=jnp.pad(particles.x, ((0, 0),) * 4 + ((0, pad), (0, 0))),
            u=jnp.pad(particles.u, ((0, 0),) * 4 + ((0, pad), (0, 0))),
            active=jnp.pad(particles.active, ((0, 0),) * 4 + ((0, pad),)),
        )

    n_levels = len(static_parameters.fmr_patches)
    empty = particles._replace(
        x=jnp.zeros_like(particles.x),
        u=jnp.zeros_like(particles.u),
        active=jnp.zeros_like(particles.active),
    )
    particle_levels = (particles,) + tuple(empty for _ in range(n_levels - 1))
    return redistribute_fmr_particles(particle_levels, static_parameters, None, apply_boundaries=False)


def redistribute_fmr_particles(
    particle_levels,
    static_parameters,
    dynamic_parameters,
    apply_boundaries=True,
):
    """Repack all particles into the tiles of their deepest geometric owner."""

    x, u, active, species, _level_slices = _flatten_particle_levels(particle_levels)
    if apply_boundaries:
        x, u, active = _root_particle_boundaries(
            x, u, active, static_parameters, dynamic_parameters
        )

    owner = _deepest_level(x, static_parameters.fmr_patches, buffer_cells=0)
    n_species = int(particle_levels[0].active.shape[3])
    capacity = max(int(level.active.shape[-1]) for level in particle_levels)
    new_levels = []
    overflow = jnp.asarray(False)

    for patch in static_parameters.fmr_patches:
        level, _source, level_overflow = _pack_particle_level(
            x,
            u,
            active,
            species,
            owner == patch.index,
            patch,
            n_species,
            capacity,
        )
        new_levels.append(level)
        overflow = overflow | level_overflow

    return tuple(new_levels), overflow


def _coupling_views(particle_levels, static_parameters, buffer_cells):
    x, u, active, species, _level_slices = _flatten_particle_levels(particle_levels)
    coupling_level = _deepest_level(x, static_parameters.fmr_patches, buffer_cells)
    n_species = int(particle_levels[0].active.shape[3])
    capacity = max(int(level.active.shape[-1]) for level in particle_levels)
    views = []
    sources = []
    overflow = jnp.asarray(False)

    for patch in static_parameters.fmr_patches:
        view, source, view_overflow = _pack_particle_level(
            x,
            u,
            active,
            species,
            coupling_level == patch.index,
            patch,
            n_species,
            capacity,
        )
        views.append(view)
        sources.append(source)
        overflow = overflow | view_overflow

    return tuple(views), tuple(sources), overflow


def push_fmr_particles(
    particle_levels,
    species_config,
    E_patches,
    B_patches,
    static_parameters,
    dynamic_parameters,
):
    """Gather from buffered physical levels and push every particle once."""

    gather_buffer = int(static_parameters.shape_factor) + 1
    views, sources, overflow = _coupling_views(
        particle_levels, static_parameters, gather_buffer
    )
    x, u, active, species, level_slices = _flatten_particle_levels(particle_levels)
    del x, active, species

    velocity_change = jnp.zeros_like(u)
    for view, source, E, B, patch, runtime in zip(
        views,
        sources,
        E_patches,
        B_patches,
        static_parameters.fmr_patches,
        dynamic_parameters.fmr.patches,
    ):
        patch_static = _physical_static_parameters(static_parameters, patch)
        patch_dynamic = _physical_dynamic_parameters(dynamic_parameters, patch, runtime)
        coupling_E = _filter_electric_field_for_particles(E, patch_static, patch_dynamic)
        pushed = particle_push(
            view,
            species_config,
            coupling_E,
            B,
            patch_static,
            patch_dynamic,
        )
        delta = (pushed.u - view.u).reshape((-1, 3))
        source_flat = source.reshape((-1,))
        active_flat = view.active.reshape((-1,))
        velocity_change = velocity_change.at[source_flat].add(
            jnp.where(active_flat[:, None], delta, 0.0)
        )

    updated_u = u + velocity_change
    updated_levels = []
    for particles, (start, stop, vector_shape, _capacity) in zip(
        particle_levels, level_slices
    ):
        updated = particles._replace(u=updated_u[start:stop].reshape(vector_shape))
        updated_levels.append(updated)

    return tuple(updated_levels), overflow


def advance_fmr_particle_positions(
    particle_levels,
    species_config,
    dt,
    static_parameters,
    dynamic_parameters,
):
    """Advance positions and restore geometric level/tile ownership."""

    moved = tuple(
        update_tiled_particle_positions(particles, species_config, dt)
        for particles in particle_levels
    )
    return redistribute_fmr_particles(
        moved,
        static_parameters,
        dynamic_parameters,
        apply_boundaries=True,
    )


def deposition_views(particle_levels, static_parameters):
    """Build the automatic shape-safe current-deposition coupling views."""

    return _coupling_views(
        particle_levels,
        static_parameters,
        buffer_cells=int(static_parameters.shape_factor),
    )
