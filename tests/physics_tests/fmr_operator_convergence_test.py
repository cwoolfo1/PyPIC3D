"""Spatial convergence gates for both Yee curls and every FMR transfer."""

import math
import tempfile
import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp

from PyPIC3D.boundary_conditions import ghost_cells
from PyPIC3D.boundary_conditions.ghost_cells import make_field_mesh
from PyPIC3D.boundary_conditions.grid_and_stencil import BC_PERIODIC
from PyPIC3D.initialization import initialize_fields, initialize_simulation
from PyPIC3D.solvers.yee.first_order_yee import (
    yee_curl_b_to_e,
    yee_curl_e_to_b,
)
from PyPIC3D.solvers.yee.fmr import B_FIELD_LOCATIONS, E_FIELD_LOCATIONS
from PyPIC3D.solvers.yee.fmr.grids import component_tiled_coordinates
from PyPIC3D.solvers.yee.fmr.transfers import interpolate_fields
from PyPIC3D.utilities.grids import build_tiled_yee_grids, build_yee_grid
from tests.kernel_fixtures import kernel_parameters_from_values


jax.config.update("jax_enable_x64", True)


def _active_slice(guard_cells):
    g = int(guard_cells)
    return (
        slice(None),
        slice(None),
        slice(None),
        slice(g, -g),
        slice(g, -g),
        slice(g, -g),
    )


def _norm(*differences):
    return math.sqrt(sum(float(jnp.mean(difference**2)) for difference in differences))


def _orders(errors):
    return tuple(
        math.log(errors[index] / errors[index + 1], 2.0)
        for index in range(len(errors) - 1)
    )


def _curl_errors(resolution):
    width = 2.0 * math.pi
    values = {
        "Nx": resolution,
        "Ny": 1,
        "Nz": 1,
        "x_wind": width,
        "y_wind": 1.0,
        "z_wind": 1.0,
        "dx": width / resolution,
        "dy": 1.0,
        "dz": 1.0,
        "dt": 0.1 * width / resolution,
        "tile_shape": (resolution, 1, 1),
        "guard_cells": 2,
        "boundary_conditions": {
            "x": BC_PERIODIC,
            "y": BC_PERIODIC,
            "z": BC_PERIODIC,
        },
        "field_boundary_conditions": (BC_PERIODIC, BC_PERIODIC, BC_PERIODIC),
        "grids": {},
    }
    center, vertex = build_yee_grid(SimpleNamespace(**values))
    values["grids"] = {"center": center, "vertex": vertex}
    values["field_mesh"] = make_field_mesh((1, 1, 1))
    static, dynamic = kernel_parameters_from_values(values, {"alpha": 1.0})
    tiled_center, tiled_vertex = build_tiled_yee_grids(static, dynamic)
    values["grids"]["tiled_center_grid"] = tiled_center
    values["grids"]["tiled_vertex_grid"] = tiled_vertex
    static, dynamic = kernel_parameters_from_values(values, {"alpha": 1.0})
    E, B, _J, _phi, _rho = initialize_fields(static, dynamic)

    g = int(static.guard_cells)
    active = _active_slice(g)
    x_center = dynamic.grids.tiled_center_grid[0][:, :, :, g:-g]
    x_vertex = dynamic.grids.tiled_vertex_grid[0][:, :, :, g:-g]
    center_wave = jnp.sin(x_center)[:, :, :, :, None, None]
    vertex_wave = jnp.sin(x_vertex)[:, :, :, :, None, None]
    E = (E[0], E[1].at[active].set(center_wave), E[2])
    B = (B[0], B[1], B[2].at[active].set(vertex_wave))
    E = ghost_cells.update_tiled_vector_ghost_cells(E, static, g)
    B = ghost_cells.update_tiled_vector_ghost_cells(B, static, g)

    curl_E = yee_curl_e_to_b(E, static, dynamic)
    curl_B = yee_curl_b_to_e(B, E, static, dynamic)
    exact_E_to_B_z = jnp.cos(x_vertex)[:, :, :, :, None, None]
    exact_B_to_E_y = -jnp.cos(x_center)[:, :, :, :, None, None]
    return {
        "E_to_B": float(jnp.sqrt(jnp.mean((curl_E[2] - exact_E_to_B_z) ** 2))),
        "B_to_E": float(jnp.sqrt(jnp.mean((curl_B[1] - exact_B_to_E_y) ** 2))),
    }


def _transfer_configuration(output_dir, resolution, active_axis):
    shape = [12, 12, 12]
    shape[active_axis] = resolution
    upper = [1.2, 1.2, 1.2]
    upper[active_axis] = 1.0
    pml_cells = [4, 4, 4]
    pml_cells[active_axis] = resolution // 8
    coarse_start = [4, 4, 4]
    coarse_stop = [8, 8, 8]
    coarse_start[active_axis] = resolution // 4
    coarse_stop[active_axis] = 3 * resolution // 4
    return {
        "simulation_parameters": {
            "name": "FMR transfer convergence",
            "output_dir": output_dir,
            "solver": "electrodynamic_yee",
            "Nx": shape[0],
            "Ny": shape[1],
            "Nz": shape[2],
            "x_min": 0.0,
            "x_max": upper[0],
            "y_min": 0.0,
            "y_max": upper[1],
            "z_min": 0.0,
            "z_max": upper[2],
            "Nt": 1,
            "dt": 1.0e-3,
            "C": 1.0,
            "eps": 1.0,
            "mu": 1.0,
            "guard_cells": 2,
            "particle_tile_nx": shape[0],
            "particle_tile_ny": shape[1],
            "particle_tile_nz": shape[2],
            "filter_j": "none",
        },
        "fmr": {
            "enabled": True,
            "pml_cells": pml_cells,
            "patches": [{
                "parent": 0,
                "refinement_ratio": 2,
                "coarse_start": coarse_start,
                "coarse_stop": coarse_stop,
            }],
        },
    }


def _transfer_errors(resolution, active_axis):
    with tempfile.TemporaryDirectory() as output_dir:
        _evolve, _particles, _fields, static, dynamic, *_rest = initialize_simulation(
            _transfer_configuration(output_dir, resolution, active_axis)
        )

    runtime = dynamic.fmr.patches[1]
    g = int(static.guard_cells)
    errors = {}
    for label, locations, fine_maps, aux_maps in (
        (
            "E",
            E_FIELD_LOCATIONS,
            runtime.coarse_to_fine_e_maps,
            runtime.coarse_to_aux_e_maps,
        ),
        (
            "B",
            B_FIELD_LOCATIONS,
            runtime.coarse_to_fine_b_maps,
            runtime.coarse_to_aux_b_maps,
        ),
    ):
        coarse = []
        fine_exact = []
        aux_exact = []
        for location in locations:
            x, y, z = component_tiled_coordinates(runtime.coarse_grids, location)
            coordinates = (x, y, z)
            coarse.append(
                jnp.sin(2.0 * jnp.pi * coordinates[active_axis])
                + 0.0 * x + 0.0 * y + 0.0 * z
            )
            x, y, z = component_tiled_coordinates(runtime.fine_grids, location)
            coordinates = (x, y, z)
            fine_exact.append(
                jnp.sin(2.0 * jnp.pi * coordinates[active_axis])
                + 0.0 * x + 0.0 * y + 0.0 * z
            )
            x, y, z = component_tiled_coordinates(runtime.grids, location)
            coordinates = (x, y, z)
            aux_exact.append(
                jnp.sin(2.0 * jnp.pi * coordinates[active_axis])
                + 0.0 * x + 0.0 * y + 0.0 * z
            )

        fine = interpolate_fields(
            tuple(coarse),
            tuple(jnp.zeros_like(value) for value in fine_exact),
            fine_maps,
        )
        aux = interpolate_fields(
            tuple(coarse),
            tuple(jnp.zeros_like(value) for value in aux_exact),
            aux_maps,
        )
        active = _active_slice(g)
        errors[f"coarse_to_fine_{label}"] = _norm(
            *(actual[active] - exact[active] for actual, exact in zip(fine, fine_exact))
        )
        errors[f"coarse_to_aux_{label}"] = _norm(
            *(actual[active] - exact[active] for actual, exact in zip(aux, aux_exact))
        )
    return errors


class TestFMROperatorConvergence(unittest.TestCase):

    def test_both_yee_curls_are_second_order(self):
        results = [_curl_errors(resolution) for resolution in (32, 64, 128)]
        for diagnostic in ("E_to_B", "B_to_E"):
            errors = [result[diagnostic] for result in results]
            observed_orders = _orders(errors)
            self.assertGreater(
                min(observed_orders),
                1.9,
                msg=f"{diagnostic}: errors={errors}, orders={observed_orders}",
            )

    def test_all_staggered_interpolation_paths_are_fourth_order(self):
        for active_axis, axis_name in enumerate("xyz"):
            results = [
                _transfer_errors(resolution, active_axis)
                for resolution in (16, 32, 64)
            ]
            for diagnostic in results[0]:
                errors = [result[diagnostic] for result in results]
                observed_orders = _orders(errors)
                self.assertGreater(
                    min(observed_orders),
                    3.8,
                    msg=(
                        f"axis={axis_name} {diagnostic}: "
                        f"errors={errors}, orders={observed_orders}"
                    ),
                )


if __name__ == "__main__":
    unittest.main()
