"""Convergence gates for every evolved field in the FMR correction pair."""

import math
import tempfile
import unittest

import jax
import jax.numpy as jnp

from PyPIC3D.initialization import initialize_simulation
from PyPIC3D.solvers.yee.fmr import (
    B_FIELD_LOCATIONS,
    E_FIELD_LOCATIONS,
    initialize_fmr_fields_from_root,
)
from PyPIC3D.solvers.yee.fmr.grids import component_tiled_coordinates
from PyPIC3D.solvers.yee.fmr.transfers import interpolate_fields


jax.config.update("jax_enable_x64", True)


RESOLUTIONS = (16, 32, 64)


def _configuration(output_dir, resolution):
    dx = 1.0 / resolution
    dt = 0.1 * dx
    number_of_steps = int(round(0.025 / dt))
    return {
        "simulation_parameters": {
            "name": "FMR auxiliary convergence",
            "output_dir": output_dir,
            "solver": "electrodynamic_yee",
            "Nx": resolution,
            "Ny": 12,
            "Nz": 12,
            "x_min": 0.0,
            "x_max": 1.0,
            "y_min": 0.0,
            "y_max": 1.2,
            "z_min": 0.0,
            "z_max": 1.2,
            "Nt": number_of_steps,
            "dt": dt,
            "C": 1.0,
            "eps": 1.0,
            "mu": 1.0,
            "guard_cells": 2,
            "particle_tile_nx": resolution,
            "particle_tile_ny": 12,
            "particle_tile_nz": 12,
            "filter_j": "none",
        },
        "fmr": {
            "enabled": True,
            # Keep one physical PML width across the resolution sequence.
            "pml_cells": [resolution // 8, 4, 4],
            "patches": [{
                "parent": 0,
                "refinement_ratio": 2,
                "coarse_start": [resolution // 4, 4, 4],
                "coarse_stop": [3 * resolution // 4, 8, 8],
            }],
        },
    }


def _plane_wave_vector(
    templates,
    grids,
    locations,
    active_component,
    wave_number,
    guard_cells,
):
    g = int(guard_cells)
    active = (
        slice(None),
        slice(None),
        slice(None),
        slice(g, -g),
        slice(g, -g),
        slice(g, -g),
    )
    values = []
    for component, (template, component_locations) in enumerate(zip(templates, locations)):
        x, y, z = component_tiled_coordinates(grids, component_locations)
        value = jnp.sin(wave_number * x) if component == active_component else 0.0 * x
        value = value + 0.0 * y + 0.0 * z
        values.append(template.at[active].set(value[active]))
    return tuple(values)


def _norm(*differences):
    return math.sqrt(sum(float(jnp.mean(difference**2)) for difference in differences))


def _observed_orders(results, diagnostic):
    errors = [result[diagnostic] for result in results]
    return tuple(
        math.log(errors[index] / errors[index + 1], 2.0)
        for index in range(len(errors) - 1)
    )


def _result_table(results):
    lines = []
    for diagnostic in results[0]:
        errors = tuple(result[diagnostic] for result in results)
        orders = _observed_orders(results, diagnostic)
        lines.append(
            f"{diagnostic}: errors={errors}, orders={orders}"
        )
    return "\n".join(lines)


def _initialize_resolution(resolution, timestep_refinement=1):
    with tempfile.TemporaryDirectory() as output_dir:
        config = _configuration(output_dir, resolution)
        config["simulation_parameters"]["dt"] /= timestep_refinement
        config["simulation_parameters"]["Nt"] *= timestep_refinement
        result = initialize_simulation(config)

    evolve, particles, fields, static, dynamic, _plotting, _plasma, species = result
    E_root, B_root, J_root = (patches[0] for patches in fields[:3])
    wave_number = 2.0 * jnp.pi
    E_root = _plane_wave_vector(
        E_root,
        dynamic.grids,
        E_FIELD_LOCATIONS,
        1,
        wave_number,
        static.guard_cells,
    )
    B_root = _plane_wave_vector(
        B_root,
        dynamic.grids,
        B_FIELD_LOCATIONS,
        2,
        wave_number,
        static.guard_cells,
    )
    E, B, J, fmr_state = initialize_fmr_fields_from_root(
        E_root,
        B_root,
        J_root,
        static,
        dynamic,
    )
    fields = (E, B, J, *fields[3:6], fmr_state, fields[7])

    def advance(_step, field_state):
        return evolve(particles, species, field_state, static, dynamic)[1]

    fields = jax.jit(
        lambda field_state: jax.lax.fori_loop(
            0,
            int(static.Nt),
            advance,
            field_state,
        )
    )(fields)
    return fields, static, dynamic


def _run_resolution(resolution):
    fields, static, dynamic = _initialize_resolution(resolution)
    E_root, E_aux = fields[0]
    B_root, B_aux = fields[1]
    pair = fields[6].patch_pairs[0]
    runtime = dynamic.fmr.patches[1]
    patch = static.fmr_patches[1]
    g = int(static.guard_cells)

    E_root_coarse = interpolate_fields(
        E_root,
        tuple(jnp.zeros_like(component) for component in pair.E_coarse),
        runtime.parent_to_coarse_e_maps,
    )
    B_root_coarse = interpolate_fields(
        B_root,
        tuple(jnp.zeros_like(component) for component in pair.B_coarse),
        runtime.parent_to_coarse_b_maps,
    )
    E_root_aux = interpolate_fields(
        E_root_coarse,
        tuple(jnp.zeros_like(component) for component in E_aux),
        runtime.coarse_to_aux_e_maps,
    )
    B_root_aux = interpolate_fields(
        B_root_coarse,
        tuple(jnp.zeros_like(component) for component in B_aux),
        runtime.coarse_to_aux_b_maps,
    )
    E_coarse_aux = interpolate_fields(
        pair.E_coarse,
        tuple(jnp.zeros_like(component) for component in E_aux),
        runtime.coarse_to_aux_e_maps,
    )
    B_coarse_aux = interpolate_fields(
        pair.B_coarse,
        tuple(jnp.zeros_like(component) for component in B_aux),
        runtime.coarse_to_aux_b_maps,
    )
    E_fine_core = interpolate_fields(
        pair.E_fine,
        tuple(jnp.zeros_like(component) for component in E_aux),
        runtime.fine_to_aux_e_maps,
        patch.field_mesh,
    )
    B_fine_core = interpolate_fields(
        pair.B_fine,
        tuple(jnp.zeros_like(component) for component in B_aux),
        runtime.fine_to_aux_b_maps,
        patch.field_mesh,
    )

    final_time = float(static.Nt) * float(dynamic.dt)
    wave_number = 2.0 * jnp.pi
    x, y, z = component_tiled_coordinates(runtime.grids, E_FIELD_LOCATIONS[1])
    exact_Ey = jnp.sin(wave_number * (x - final_time)) + 0.0 * y + 0.0 * z
    x, y, z = component_tiled_coordinates(runtime.grids, B_FIELD_LOCATIONS[2])
    exact_Bz = jnp.sin(wave_number * (x - final_time)) + 0.0 * y + 0.0 * z

    nx, ny, nz = patch.shape
    full = (
        0,
        0,
        0,
        slice(g, g + nx),
        slice(g, g + ny),
        slice(g, g + nz),
    )
    middle = (
        0,
        0,
        0,
        slice(g + resolution // 4, g + 3 * resolution // 4),
        slice(g + 2, g + 6),
        slice(g + 2, g + 6),
    )
    lower = (
        0,
        0,
        0,
        slice(g, g + 2),
        slice(g + 2, g + 6),
        slice(g + 2, g + 6),
    )
    upper = (
        0,
        0,
        0,
        slice(g + nx - 2, g + nx),
        slice(g + 2, g + 6),
        slice(g + 2, g + 6),
    )

    def pair_error(E_field, B_field, region):
        return _norm(
            E_field[1][region] - exact_Ey[region],
            B_field[2][region] - exact_Bz[region],
        )

    return {
        "root_full": pair_error(E_root_aux, B_root_aux, full),
        "coarse_full": pair_error(E_coarse_aux, B_coarse_aux, full),
        "fine_full": pair_error(E_fine_core, B_fine_core, full),
        "aux_full": pair_error(E_aux, B_aux, full),
        "aux_middle": pair_error(E_aux, B_aux, middle),
        "aux_boundary": _norm(
            E_aux[1][lower] - exact_Ey[lower],
            B_aux[2][lower] - exact_Bz[lower],
            E_aux[1][upper] - exact_Ey[upper],
            B_aux[2][upper] - exact_Bz[upper],
        ),
        "boundary_correction": _norm(
            E_aux[1][lower] - E_root_aux[1][lower],
            B_aux[2][lower] - B_root_aux[2][lower],
            E_aux[1][upper] - E_root_aux[1][upper],
            B_aux[2][upper] - B_root_aux[2][upper],
        ),
    }


def _temporal_solution(timestep_refinement):
    fields, static, _dynamic = _initialize_resolution(32, timestep_refinement)
    patch = static.fmr_patches[1]
    g = int(static.guard_cells)
    center = (
        0,
        0,
        0,
        slice(g + 8, g + 24),
        slice(g + 2, g + 6),
        slice(g + 2, g + 6),
    )
    return fields[0][1][1][center], fields[1][1][2][center]


class TestFMRAuxiliaryConvergence(unittest.TestCase):

    def test_every_evolved_subset_converges_including_the_patch_boundary(self):
        results = [_run_resolution(resolution) for resolution in RESOLUTIONS]
        message = _result_table(results)
        thresholds = {
            "root_full": 1.9,
            "coarse_full": 1.6,
            "fine_full": 1.6,
            "aux_full": 1.8,
            "aux_middle": 1.8,
            "aux_boundary": 1.8,
            "boundary_correction": 1.8,
        }

        for diagnostic, threshold in thresholds.items():
            self.assertTrue(
                all(math.isfinite(result[diagnostic]) for result in results),
                msg=message,
            )
            self.assertGreater(
                _observed_orders(results, diagnostic)[-1],
                threshold,
                msg=message,
            )

    def test_b_e_b_timestep_is_second_order_at_fixed_spatial_resolution(self):
        solutions = [_temporal_solution(refinement) for refinement in (1, 2, 4)]
        differences = [
            _norm(
                *(first_component - second_component
                  for first_component, second_component in zip(first, second))
            )
            for first, second in zip(solutions[:-1], solutions[1:])
        ]
        observed_order = math.log(differences[0] / differences[1], 2.0)
        self.assertGreater(
            observed_order,
            1.9,
            msg=f"self-errors={differences}, order={observed_order}",
        )


if __name__ == "__main__":
    unittest.main()
