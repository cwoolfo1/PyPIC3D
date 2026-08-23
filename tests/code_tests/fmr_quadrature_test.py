import unittest

import jax
import jax.numpy as jnp

from PyPIC3D.solvers.yee.fmr.grids import component_tiled_coordinates
from PyPIC3D.solvers.yee.fmr.quadrature import build_fmr_quadrature_weights
from PyPIC3D.solvers.yee.fmr.types import B_FIELD_LOCATIONS, E_FIELD_LOCATIONS
from tests.code_tests.fmr_test import _case, _nested_patches, _sibling_patches


jax.config.update("jax_enable_x64", True)


class TestFMRCompositeQuadrature(unittest.TestCase):
    def _weights(self, patch_specs):
        static, dynamic, *_ = _case(patch_specs, root_tile_shape=(6, 12, 12))
        weights = build_fmr_quadrature_weights(
            static.fmr_patches,
            dynamic.fmr.patches,
            static.guard_cells,
        )
        return static, dynamic, weights

    def test_constant_fields_partition_the_root_for_siblings_and_nesting(self):
        for name, patch_specs in (
            ("siblings", _sibling_patches()),
            ("nested", _nested_patches()),
        ):
            with self.subTest(topology=name):
                _, _, (e_weights, b_weights) = self._weights(patch_specs)
                for component in range(3):
                    e_total = sum(jnp.sum(weights[component]) for weights in e_weights)
                    b_total = sum(jnp.sum(weights[component]) for weights in b_weights)
                    self.assertAlmostEqual(float(e_total), 1.0, places=12)
                    self.assertAlmostEqual(float(b_total), 1.0, places=12)

    def test_active_weights_are_positive_and_constrained_weights_are_zero(self):
        static, dynamic, (e_weights, b_weights) = self._weights(_nested_patches())
        for patch_index, runtime in enumerate(dynamic.fmr.patches):
            for weights, active_mask in zip(e_weights[patch_index], runtime.e_active_masks):
                self.assertTrue(jnp.all(weights[active_mask] > 0.0))
                if patch_index > 0:
                    self.assertTrue(jnp.all(weights[~active_mask] == 0.0))
            for weights, active_mask in zip(b_weights[patch_index], runtime.b_active_masks):
                self.assertTrue(jnp.all(weights[active_mask] > 0.0))
                self.assertTrue(jnp.all(weights[~active_mask] == 0.0))

    def test_smooth_periodic_integral_is_consistent_across_yee_components(self):
        static, dynamic, (e_weights, b_weights) = self._weights(_sibling_patches())
        exact_integral = 1.0 + 0.1**2 / 8.0
        component_integrals = []
        for locations_tuple, vector_weights in (
            (E_FIELD_LOCATIONS, e_weights),
            (B_FIELD_LOCATIONS, b_weights),
        ):
            for component, locations in enumerate(locations_tuple):
                total = 0.0
                for runtime, weights in zip(dynamic.fmr.patches, vector_weights):
                    x, y, z = component_tiled_coordinates(runtime.grids, locations)
                    g = static.guard_cells
                    field = (
                        1.0
                        + 0.1
                        * jnp.sin(2.0*jnp.pi*x + 0.2)
                        * jnp.cos(2.0*jnp.pi*y + 0.4)
                        * jnp.sin(2.0*jnp.pi*z + 0.7)
                    )
                    field = field[:, :, :, g:-g, g:-g, g:-g]
                    total += jnp.sum(weights[component] * field**2)
                component_integrals.append(float(total))

        for value in component_integrals:
            self.assertLess(abs(value - exact_integral), 1.2e-5)


if __name__ == "__main__":
    unittest.main()
