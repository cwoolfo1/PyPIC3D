"""Resolved short-run interface gate for the annular FMR demonstration."""

import tempfile
import unittest

import jax
import jax.numpy as jnp
import toml

from PyPIC3D.initialization import initialize_simulation
from PyPIC3D.solvers.yee.fmr.transfers import interpolate_fields
from demos.fmr_annular_wave_2d.run_fmr_annular_wave import (
    CONFIG_PATH,
    PULSE_WAVELENGTH,
    initialize_annular_wave,
)


jax.config.update("jax_enable_x64", True)


class TestFMRAnnularWave(unittest.TestCase):

    def test_resolved_short_run_has_no_large_auxiliary_interface_jump(self):
        config = toml.load(CONFIG_PATH)
        with tempfile.TemporaryDirectory() as output_dir:
            config["simulation_parameters"]["output_dir"] = output_dir
            result = initialize_simulation(config)

        evolve, particles, fields, static, dynamic, _plotting, _plasma, species = result
        fields = initialize_annular_wave(fields, static, dynamic)

        self.assertGreaterEqual(PULSE_WAVELENGTH / float(dynamic.dx), 8.0)
        self.assertGreaterEqual(PULSE_WAVELENGTH / static.fmr_patches[1].spacing[0], 16.0)

        def advance(_step, field_state):
            return evolve(particles, species, field_state, static, dynamic)[1]

        fields = jax.jit(
            lambda field_state: jax.lax.fori_loop(0, 8, advance, field_state)
        )(fields)

        self.assertEqual(len(fields[0]), 3)
        self.assertEqual(len(fields[6].patch_pairs), 2)
        E_root = fields[0][0]
        E_aux = fields[0][1]
        pair = fields[6].patch_pairs[0]
        runtime = dynamic.fmr.patches[1]
        E_root_coarse = interpolate_fields(
            E_root,
            tuple(jnp.zeros_like(component) for component in pair.E_coarse),
            runtime.parent_to_coarse_e_maps,
        )
        E_root_aux = interpolate_fields(
            E_root_coarse,
            tuple(jnp.zeros_like(component) for component in E_aux),
            runtime.coarse_to_aux_e_maps,
        )

        patch = static.fmr_patches[1]
        g = int(static.guard_cells)
        nx, ny, nz = patch.shape
        z_index = g + nz // 2
        auxiliary_plane = E_aux[2][0, 0, 0, g:g + nx, g:g + ny, z_index]
        difference = auxiliary_plane - E_root_aux[2][
            0,
            0,
            0,
            g:g + nx,
            g:g + ny,
            z_index,
        ]

        edge_width = 2
        edge_mask = jnp.zeros((nx, ny), dtype=bool)
        edge_mask = edge_mask.at[:edge_width, :].set(True)
        edge_mask = edge_mask.at[-edge_width:, :].set(True)
        edge_mask = edge_mask.at[:, :edge_width].set(True)
        edge_mask = edge_mask.at[:, -edge_width:].set(True)
        edge_rms = jnp.sqrt(jnp.mean(difference[edge_mask] ** 2))
        amplitude = jnp.max(jnp.abs(auxiliary_plane))
        normalized_edge_rms = float(edge_rms / amplitude)

        self.assertLess(
            normalized_edge_rms,
            2.0e-2,
            msg=(
                f"edge_rms={float(edge_rms):.8e}, "
                f"amplitude={float(amplitude):.8e}, "
                f"normalized={normalized_edge_rms:.8e}"
            ),
        )


if __name__ == "__main__":
    unittest.main()
