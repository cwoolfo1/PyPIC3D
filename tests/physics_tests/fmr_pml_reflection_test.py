"""Reflection gate for the ADE PML used by both FMR correction grids."""

import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp

from PyPIC3D.boundary_conditions import ghost_cells
from PyPIC3D.boundary_conditions.PML import initialize_tiled_pml_state
from PyPIC3D.boundary_conditions.grid_and_stencil import BC_CONDUCTING
from PyPIC3D.solvers.yee.first_order_yee import update_B, update_E
from PyPIC3D.utilities.grids import build_yee_grid
from tests.kernel_fixtures import kernel_parameters_from_values
from tests.physics_tests.pml_test import (
    _base_parameter_values,
    _empty_global_fields,
    _load_pml,
    tile_vector_field,
)


jax.config.update("jax_enable_x64", True)


def _reflection_ratio(spacing_scale):
    nx = 120
    pml_cells = 12
    parameter_set = _base_parameter_values(nx=nx, ny=1, nz=1)
    parameter_set["dx"] *= spacing_scale
    parameter_set["x_wind"] *= spacing_scale
    parameter_set["dt"] = 0.4*parameter_set["dx"]
    center_grid, vertex_grid = build_yee_grid(SimpleNamespace(**parameter_set))
    parameter_set["grids"] = {"center": center_grid, "vertex": vertex_grid}

    dynamic_values = {"C": 1.0, "eps": 1.0, "mu": 1.0, "alpha": 1.0}
    parameter_set["pml"] = _load_pml(
        [
            {
                "wall": "-x",
                "thickness": pml_cells,
                "order": 3.0,
                "target_reflection": 1.0e-8,
            },
            {
                "wall": "+x",
                "thickness": pml_cells,
                "order": 3.0,
                "target_reflection": 1.0e-8,
            },
        ],
        parameter_set,
        dynamic_values,
    )
    parameter_set["boundary_conditions"]["x"] = BC_CONDUCTING
    tile_shape = (nx, 1, 1)
    parameter_set["tile_shape"] = tile_shape
    parameter_set["field_mesh"] = ghost_cells.make_field_mesh((1, 1, 1))
    static, dynamic = kernel_parameters_from_values(parameter_set, dynamic_values)
    pml_state = initialize_tiled_pml_state(
        static,
        dynamic,
        parameter_set["pml"][-1],
        tile_shape,
    )

    E, B, J = _empty_global_fields(parameter_set)
    x = parameter_set["grids"]["vertex"][0][1:-1]
    domain_width = parameter_set["x_wind"]
    pulse = jnp.exp(-((x - 0.35*domain_width)/(0.035*domain_width))**2)
    E = (E[0], E[1].at[1:-1, 1, 1].set(pulse), E[2])
    B = (B[0], B[1], B[2].at[1:-1, 1, 1].set(pulse))
    E = tile_vector_field(E, parameter_set, tile_shape)
    B = tile_vector_field(B, parameter_set, tile_shape)
    J = tile_vector_field(J, parameter_set, tile_shape)
    incident_amplitude = float(jnp.max(jnp.abs(E[1])))

    def step(carry, _step):
        E_pml, B_pml, state, E_wall, B_wall = carry

        B_pml, state = update_B(E_pml, B_pml, static, dynamic, state)
        E_pml, state = update_E(E_pml, B_pml, J, static, dynamic, state)
        B_pml, state = update_B(E_pml, B_pml, static, dynamic, state)

        B_wall, _ = update_B(E_wall, B_wall, static, dynamic, None)
        E_wall, _ = update_E(E_wall, B_wall, J, static, dynamic, None)
        B_wall, _ = update_B(E_wall, B_wall, static, dynamic, None)

        probe = (0, 0, 0, slice(18, 50), 2, 2)
        reflected = jnp.max(jnp.abs(E_pml[1][probe]))
        wall_reflected = jnp.max(jnp.abs(E_wall[1][probe]))
        return (E_pml, B_pml, state, E_wall, B_wall), (reflected, wall_reflected)

    initial_state = (E, B, pml_state, E, B)
    _, history = jax.jit(
        lambda state: jax.lax.scan(step, state, None, length=550)
    )(initial_state)
    reflected, wall_reflected = history
    return (
        incident_amplitude,
        float(jnp.max(reflected[300:])),
        float(jnp.max(wall_reflected[300:])),
    )


class TestFMRPMLReflection(unittest.TestCase):

    def test_fine_and_coarse_spacing_reflection_is_below_one_percent(self):
        for name, spacing_scale in (("coarse", 1.0), ("fine", 0.5)):
            with self.subTest(grid=name):
                incident, reflected, wall_reflected = _reflection_ratio(spacing_scale)
                message = (
                    f"{name}: incident={incident:.8e}, reflected={reflected:.8e}, "
                    f"wall={wall_reflected:.8e}"
                )
                self.assertLess(reflected, 1.0e-2*incident, msg=message)
                self.assertLess(reflected, 0.1*wall_reflected, msg=message)


if __name__ == "__main__":
    unittest.main()
