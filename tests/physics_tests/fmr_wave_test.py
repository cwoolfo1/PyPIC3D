"""Jitted root-seeded trajectory for the WarpX-style FMR patch pair."""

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


jax.config.update("jax_enable_x64", True)


def _configuration(output_dir):
    return {
        "simulation_parameters": {
            "name": "FMR PML trajectory",
            "output_dir": output_dir,
            "solver": "electrodynamic_yee",
            "Nx": 20,
            "Ny": 12,
            "Nz": 12,
            "x_min": 0.0,
            "x_max": 20.0,
            "y_min": 0.0,
            "y_max": 12.0,
            "z_min": 0.0,
            "z_max": 12.0,
            "Nt": 48,
            "dt": 0.1,
            "C": 1.0,
            "eps": 1.0,
            "mu": 1.0,
            "guard_cells": 2,
            "particle_tile_nx": 20,
            "particle_tile_ny": 12,
            "particle_tile_nz": 12,
            "filter_j": "none",
        },
        "fmr": {
            "enabled": True,
            "pml_cells": [2, 2, 2],
            "pml_order": 3.0,
            "pml_target_reflection": 1.0e-8,
            "patches": [{
                "parent": 0,
                "refinement_ratio": 2,
                "coarse_start": [4, 4, 4],
                "coarse_stop": [16, 8, 8],
            }],
        },
    }


class TestFMRPMLTrajectory(unittest.TestCase):

    def test_root_seeded_packet_advances_finitely_and_drives_both_pml_memories(self):
        with tempfile.TemporaryDirectory() as output_dir:
            (
                evolve,
                particles,
                fields,
                static,
                dynamic,
                _plotting,
                _plasma,
                species_config,
            ) = initialize_simulation(_configuration(output_dir))

        E_root, B_root, J_root = (patches[0] for patches in fields[:3])
        g = int(static.guard_cells)
        active = (slice(None), slice(None), slice(None), slice(g, -g), slice(g, -g), slice(g, -g))

        x_Ey, y_Ey, z_Ey = component_tiled_coordinates(dynamic.grids, E_FIELD_LOCATIONS[1])
        x_Bz, y_Bz, z_Bz = component_tiled_coordinates(dynamic.grids, B_FIELD_LOCATIONS[2])
        pulse_E = jnp.exp(-0.5*((x_Ey - 13.0)/0.8)**2) + 0.0*(y_Ey + z_Ey)
        pulse_B = jnp.exp(-0.5*((x_Bz - 13.0)/0.8)**2) + 0.0*(y_Bz + z_Bz)
        E_root = E_root[:1] + (E_root[1].at[active].set(pulse_E[active]),) + E_root[2:]
        B_root = B_root[:2] + (B_root[2].at[active].set(pulse_B[active]),)

        E, B, J, fmr_state = initialize_fmr_fields_from_root(
            E_root, B_root, J_root, static, dynamic
        )
        fields = (E, B, J, *fields[3:6], fmr_state, fields[7])

        def advance_one_step(_step, field_state):
            return evolve(
                particles,
                species_config,
                field_state,
                static,
                dynamic,
            )[1]

        advance = jax.jit(
            lambda field_state: jax.lax.fori_loop(0, 48, advance_one_step, field_state)
        )
        fields = advance(fields)

        leaves = jax.tree_util.tree_leaves((fields[0], fields[1], fields[6]))
        self.assertTrue(all(bool(jnp.all(jnp.isfinite(array))) for array in leaves))

        pair = fields[6].patch_pairs[0]
        fine_e_memory, fine_b_memory, _profiles = pair.fine_pml
        coarse_e_memory, coarse_b_memory, _profiles = pair.coarse_pml
        self.assertGreater(
            float(sum(jnp.max(jnp.abs(memory)) for memory in fine_e_memory + fine_b_memory)),
            0.0,
        )
        self.assertGreater(
            float(sum(jnp.max(jnp.abs(memory)) for memory in coarse_e_memory + coarse_b_memory)),
            0.0,
        )

        self.assertTrue(all(jnp.all(component == 0.0) for patch in fields[2] for component in patch))


if __name__ == "__main__":
    unittest.main()
