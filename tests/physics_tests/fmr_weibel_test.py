"""Focused diagnostics and short-run gate for the two-level Weibel demo."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import jax.numpy as jnp
import numpy as np
import toml

from demos.fmr_weibel_2d.run_fmr_weibel_2d import (
    CONFIG_PATH,
    composite_magnetic_energy,
    evaluate_growth,
    run_demo,
)


class TestFMRWeibel(unittest.TestCase):

    def test_composite_energy_uses_fine_over_coarse_ownership(self):
        root = SimpleNamespace(
            shape=(4, 4, 4),
            tile_shape=(4, 4, 4),
            spacing=(1.0, 1.0, 1.0),
        )
        fine = SimpleNamespace(
            shape=(4, 4, 4),
            tile_shape=(4, 4, 4),
            spacing=(0.5, 0.5, 0.5),
            parent_start=(1, 1, 1),
            parent_stop=(3, 3, 3),
        )
        static = SimpleNamespace(fmr_patches=(root, fine), guard_cells=1)
        dynamic = SimpleNamespace(mu=2.0)

        scalar_shape = (1, 1, 1, 6, 6, 6)
        root_B = (
            jnp.ones(scalar_shape),
            jnp.zeros(scalar_shape),
            jnp.zeros(scalar_shape),
        )
        fine_B = (
            jnp.ones(scalar_shape),
            jnp.zeros(scalar_shape),
            jnp.zeros(scalar_shape),
        )

        energy = np.asarray(composite_magnetic_energy(
            (root_B, fine_B),
            static,
            dynamic,
        ))

        # 56 uncovered root cells plus 64 fine cells with volume 1/8.
        expected_Bx = 0.5 * (56.0 + 64.0 / 8.0) / dynamic.mu
        np.testing.assert_allclose(energy, (expected_Bx, 0.0, 0.0, expected_Bx, expected_Bx))

    def test_growth_gate_accepts_exponential_growth_and_rejects_flat_energy(self):
        tau = np.linspace(0.0, 40.0, 81)
        growing_rows = [
            {"omega_pe_t": value, "transverse_B_energy": np.exp(0.2 * value)}
            for value in tau
        ]
        flat_rows = [
            {"omega_pe_t": value, "transverse_B_energy": 1.0}
            for value in tau
        ]

        growing = evaluate_growth(growing_rows)
        flat = evaluate_growth(flat_rows)

        self.assertTrue(growing["passed"])
        self.assertAlmostEqual(growing["log_slope"], 0.2)
        self.assertFalse(flat["passed"])

    def test_short_two_level_run_preserves_all_particles(self):
        config = deepcopy(toml.load(CONFIG_PATH))
        simulation = config["simulation_parameters"]
        simulation.update({
            "Nt": 1,
            "Nx": 16,
            "Ny": 16,
            "Nz": 8,
            "particle_tile_nx": 16,
            "particle_tile_ny": 16,
            "particle_tile_nz": 8,
        })
        config["plotting"]["plotting_interval"] = 1
        config["fmr"]["pml_cells"] = [2, 2, 2]
        config["fmr"]["patches"][0].update({
            "coarse_start": [4, 4, 2],
            "coarse_stop": [12, 12, 6],
        })
        config["particle1"]["N_per_cell"] = 1
        config["particle2"]["N_per_cell"] = 1

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            config_path = output_dir / "short_fmr_weibel.toml"
            with config_path.open("w") as config_file:
                toml.dump(config, config_file)

            static, _dynamic, particles, fields, rows, growth = run_demo(
                output_dir=output_dir,
                number_of_steps=1,
                seed=0,
                write_fields=False,
                config_path=config_path,
            )

            active_particles = sum(
                int(np.asarray(level.active).sum()) for level in particles
            )
            self.assertEqual(len(static.fmr_patches), 2)
            self.assertEqual(len(particles), 2)
            self.assertEqual(len(fields[0]), 2)
            self.assertEqual(active_particles, 2 * 16 * 16 * 8)
            self.assertFalse(bool(np.asarray(fields[7])))
            self.assertEqual(len(rows), 2)
            self.assertIsNone(growth)
            self.assertTrue((output_dir / "data" / "weibel_growth.csv").is_file())
            self.assertTrue((output_dir / "data" / "weibel_growth.png").is_file())


if __name__ == "__main__":
    unittest.main()
