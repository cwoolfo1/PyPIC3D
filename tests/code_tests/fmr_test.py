"""Focused tests for WarpX-style field-only FMR."""

import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding

from PyPIC3D.boundary_conditions.ghost_cells import SCALAR_TILE_SPEC
from PyPIC3D.diagnostics.async_writer import _copy_array_to_host_shards
from PyPIC3D.initialization import initialize_simulation
from PyPIC3D.solvers.yee.fmr import (
    B_FIELD_LOCATIONS,
    E_FIELD_LOCATIONS,
    compose_fmr_auxiliary_fields,
    initialize_fmr_fields_from_root,
    load_fmr_patches,
)
from PyPIC3D.solvers.yee.fmr.grids import component_tiled_coordinates, patch_storage_shape
from PyPIC3D.solvers.yee.fmr.transfers import interpolate_fields
from PyPIC3D.solvers.yee.fmr.hierarchy import (
    _solver_dynamic_parameters,
    _solver_static_parameters,
)
from PyPIC3D.solvers.yee.first_order_yee import update_B, update_E


jax.config.update("jax_enable_x64", True)


def _config(output_dir):
    return {
        "simulation_parameters": {
            "name": "WarpX-style FMR unit test",
            "output_dir": output_dir,
            "solver": "electrodynamic_yee",
            "Nx": 12,
            "Ny": 12,
            "Nz": 12,
            "x_min": 0.0,
            "x_max": 12.0,
            "y_min": 0.0,
            "y_max": 12.0,
            "z_min": 0.0,
            "z_max": 12.0,
            "Nt": 2,
            "dt": 0.05,
            "C": 1.0,
            "eps": 1.0,
            "mu": 1.0,
            "guard_cells": 2,
            "particle_tile_nx": 6,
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
                "coarse_start": [3, 3, 3],
                "coarse_stop": [9, 9, 9],
            }],
        },
    }


def _initialized_runtime():
    temporary_directory = tempfile.TemporaryDirectory()
    result = initialize_simulation(_config(temporary_directory.name))
    return temporary_directory, result


def _active(component, guard_cells):
    g = int(guard_cells)
    return component[:, :, :, g:-g, g:-g, g:-g]


class FMRConfigurationTests(unittest.TestCase):

    def test_requires_one_ratio_two_patch_and_padded_pml(self):
        config = _config("unused")
        geometry = {
            "Nx": 12, "Ny": 12, "Nz": 12,
            "dx": 1.0, "dy": 1.0, "dz": 1.0,
            "x_min": 0.0, "x_max": 12.0,
            "y_min": 0.0, "y_max": 12.0,
            "z_min": 0.0, "z_max": 12.0,
        }
        patches = load_fmr_patches(config, geometry, root_tile_shape=(12, 12, 12))

        self.assertEqual(len(patches), 2)
        self.assertEqual(patches[1].shape, (12, 12, 12))
        self.assertEqual(patches[1].fine_solver.shape, (20, 20, 20))
        self.assertEqual(patches[1].coarse_solver.shape, (10, 10, 10))
        self.assertEqual(patches[1].pml_cells, (2, 2, 2))
        self.assertEqual(patches[1].fine_solver.pml_cells, (4, 4, 4))
        self.assertEqual(patches[1].coarse_solver.pml_cells, (2, 2, 2))
        self.assertEqual(patches[1].fine_solver.lower, patches[1].coarse_solver.lower)
        self.assertEqual(patches[1].fine_solver.upper, patches[1].coarse_solver.upper)

        invalid = _config("unused")
        invalid["fmr"]["patches"].append(dict(invalid["fmr"]["patches"][0]))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            load_fmr_patches(invalid, geometry, root_tile_shape=(12, 12, 12))

        invalid = _config("unused")
        invalid["fmr"]["pml_cells"] = [1, 2, 2]
        with self.assertRaisesRegex(ValueError, "at least two"):
            load_fmr_patches(invalid, geometry, root_tile_shape=(12, 12, 12))


class FMRTransferAndCompositionTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temporary_directory, result = _initialized_runtime()
        (
            evolve,
            cls.particles,
            cls.fields,
            cls.static,
            cls.dynamic,
            _plotting,
            _plasma,
            cls.species_config,
        ) = result
        cls.evolve = staticmethod(evolve)

    @classmethod
    def tearDownClass(cls):
        cls.temporary_directory.cleanup()

    def test_initial_auxiliary_field_is_the_seeded_fine_core(self):
        E_root, B_root, J_root = (patches[0] for patches in self.fields[:3])
        active = (slice(None), slice(None), slice(None), slice(2, -2), slice(2, -2), slice(2, -2))
        E_root = tuple(
            component.at[active].set(
                (component_index + 1.0)
                * jnp.arange(component[active].size, dtype=component.dtype).reshape(component[active].shape)
            )
            for component_index, component in enumerate(E_root)
        )
        E, B, _J, state = initialize_fmr_fields_from_root(
            E_root, B_root, J_root, self.static, self.dynamic
        )
        pair = state.patch_pair
        patch = self.static.fmr_patches[1]
        g = int(self.static.guard_cells)
        px, py, pz = patch.fine_solver.pml_cells
        nx, ny, nz = patch.shape

        fine_core = tuple(
            component[:, :, :, g + px:g + px + nx, g + py:g + py + ny, g + pz:g + pz + nz]
            for component in pair.E_fine
        )
        for auxiliary, fine in zip(E[1], fine_core):
            np.testing.assert_allclose(_active(auxiliary, g), fine, rtol=0.0, atol=2.0e-14)

        self.assertTrue(all(jnp.all(component == 0.0) for component in B[1]))

    def test_independent_patch_pair_matches_ordinary_yee_pml_stages(self):
        patch = self.static.fmr_patches[1]
        runtime = self.dynamic.fmr.patches[1]
        pair = self.fields[6].patch_pair
        pair = pair._replace(
            E_fine=tuple(
                component
                + (index + 1.0)*jnp.arange(component.size).reshape(component.shape)/component.size
                for index, component in enumerate(pair.E_fine)
            ),
            B_fine=tuple(
                component
                - (index + 1.0)*jnp.arange(component.size).reshape(component.shape)/component.size
                for index, component in enumerate(pair.B_fine)
            ),
            E_coarse=tuple(
                component
                + (index + 1.0)*jnp.arange(component.size).reshape(component.shape)/component.size
                for index, component in enumerate(pair.E_coarse)
            ),
            B_coarse=tuple(
                component
                - (index + 1.0)*jnp.arange(component.size).reshape(component.shape)/component.size
                for index, component in enumerate(pair.B_coarse)
            ),
        )
        fine_static = _solver_static_parameters(self.static, patch.fine_solver)
        coarse_static = _solver_static_parameters(self.static, patch.coarse_solver)
        fine_reference_static = fine_static._replace(field_mesh=patch.fine_solver.field_mesh)
        coarse_reference_static = coarse_static._replace(field_mesh=patch.coarse_solver.field_mesh)
        fine_dynamic = _solver_dynamic_parameters(self.dynamic, patch.fine_solver, runtime.fine_grids)
        coarse_dynamic = _solver_dynamic_parameters(self.dynamic, patch.coarse_solver, runtime.coarse_grids)

        fine_sharding = NamedSharding(patch.fine_solver.field_mesh, SCALAR_TILE_SPEC)
        coarse_sharding = NamedSharding(patch.coarse_solver.field_mesh, SCALAR_TILE_SPEC)
        E_fine, B_fine, fine_pml = jax.tree_util.tree_map(
            lambda array: jax.device_put(array, fine_sharding),
            (pair.E_fine, pair.B_fine, pair.fine_pml),
        )
        E_coarse, B_coarse, coarse_pml = jax.tree_util.tree_map(
            lambda array: jax.device_put(array, coarse_sharding),
            (pair.E_coarse, pair.B_coarse, pair.coarse_pml),
        )

        fine_B, fine_pml = update_B(
            E_fine, B_fine, fine_reference_static, fine_dynamic, fine_pml
        )
        coarse_B, coarse_pml = update_B(
            E_coarse, B_coarse, coarse_reference_static, coarse_dynamic, coarse_pml
        )
        fine_E, fine_pml = update_E(
            E_fine,
            fine_B,
            tuple(jnp.zeros_like(component) for component in E_fine),
            fine_reference_static,
            fine_dynamic,
            fine_pml,
        )
        coarse_E, coarse_pml = update_E(
            E_coarse,
            coarse_B,
            tuple(jnp.zeros_like(component) for component in E_coarse),
            coarse_reference_static,
            coarse_dynamic,
            coarse_pml,
        )
        fine_B, fine_pml = update_B(
            fine_E, fine_B, fine_reference_static, fine_dynamic, fine_pml
        )
        coarse_B, coarse_pml = update_B(
            coarse_E, coarse_B, coarse_reference_static, coarse_dynamic, coarse_pml
        )

        fields = (*self.fields[:6], self.fields[6]._replace(patch_pair=pair), self.fields[7])
        evolved = self.evolve(
            self.particles, self.species_config, fields, self.static, self.dynamic
        )[1][6].patch_pair
        for actual, expected in zip(
            (*evolved.E_fine, *evolved.B_fine, *evolved.E_coarse, *evolved.B_coarse),
            (*fine_E, *fine_B, *coarse_E, *coarse_B),
        ):
            np.testing.assert_array_equal(actual, expected)
        for actual, expected in zip(
            jax.tree_util.tree_leaves((evolved.fine_pml, evolved.coarse_pml)),
            jax.tree_util.tree_leaves((fine_pml, coarse_pml)),
        ):
            np.testing.assert_array_equal(actual, expected)
        for pml_state in (evolved.fine_pml, evolved.coarse_pml):
            self.assertTrue(any(jnp.any(memory != 0.0) for memory in pml_state[0]))
            self.assertTrue(any(jnp.any(memory != 0.0) for memory in pml_state[1]))

    def test_equal_physical_widths_produce_matching_pml_conductivity(self):
        pair = self.fields[6].patch_pair
        fine_profiles = pair.fine_pml[2]
        coarse_profiles = pair.coarse_pml[2]

        for fine_sigma, coarse_sigma in zip(fine_profiles, coarse_profiles):
            self.assertAlmostEqual(
                float(jnp.max(fine_sigma)),
                float(jnp.max(coarse_sigma)),
                places=12,
            )

    def test_replicated_auxiliary_output_has_one_logical_host_chunk(self):
        auxiliary_component = self.fields[0][1][0]
        self.assertEqual(len(auxiliary_component.addressable_shards), 2)
        self.assertEqual(len(_copy_array_to_host_shards(auxiliary_component)), 1)

    def test_fourth_order_transfer_is_exact_for_degree_three_fields(self):
        patch = self.static.fmr_patches[1]
        runtime = self.dynamic.fmr.patches[1]
        g = int(self.static.guard_cells)

        target_shape = patch_storage_shape(patch.fine_solver, g)
        for field_locations, transfer_maps in (
            (E_FIELD_LOCATIONS, runtime.coarse_to_fine_e_maps),
            (B_FIELD_LOCATIONS, runtime.coarse_to_fine_b_maps),
        ):
            source = []
            expected = []
            target = []
            for locations in field_locations:
                x, y, z = component_tiled_coordinates(runtime.coarse_grids, locations)
                source.append(1.0 + x + 2.0*y - z + x*y + y*z + x**3 - 0.5*z**3)

                x, y, z = component_tiled_coordinates(runtime.fine_grids, locations)
                expected.append(1.0 + x + 2.0*y - z + x*y + y*z + x**3 - 0.5*z**3)
                target.append(jnp.zeros(target_shape, dtype=jnp.float64))

            transferred = interpolate_fields(
                tuple(source),
                tuple(target),
                transfer_maps,
            )
            for actual, exact in zip(transferred, expected):
                np.testing.assert_allclose(
                    _active(actual, g),
                    _active(exact, g),
                    rtol=0.0,
                    atol=2.0e-11,
                )

    def test_root_to_coarse_maps_are_exact_coincident_copies(self):
        runtime = self.dynamic.fmr.patches[1]
        pair = self.fields[6].patch_pair
        for source_fields, target_fields, transfer_maps in (
            (
                self.fields[0][0],
                pair.E_coarse,
                runtime.root_to_coarse_e_maps,
            ),
            (
                self.fields[1][0],
                pair.B_coarse,
                runtime.root_to_coarse_b_maps,
            ),
        ):
            copied = interpolate_fields(
                source_fields,
                tuple(jnp.zeros_like(component) for component in target_fields),
                transfer_maps,
            )
            for source, target, transfer_map in zip(source_fields, copied, transfer_maps):
                np.testing.assert_array_equal(
                    target.reshape(-1)[transfer_map.target_indices],
                    source.reshape(-1)[transfer_map.source_indices[:, 0]],
                )

    def test_auxiliary_composition_matches_the_direct_formula(self):
        E, B, J, _rho, _phi, _external, state, _overflow = self.fields
        pair = state.patch_pair
        perturbed_pair = pair._replace(
            E_coarse=tuple(component + 0.25 for component in pair.E_coarse),
            B_coarse=tuple(component - 0.125 for component in pair.B_coarse),
        )
        perturbed_state = state._replace(patch_pair=perturbed_pair)

        E_aux, B_aux = compose_fmr_auxiliary_fields(
            E[0], B[0], perturbed_state, self.static, self.dynamic
        )
        runtime = self.dynamic.fmr.patches[1]
        zero_E = tuple(jnp.zeros_like(component) for component in E_aux)
        zero_B = tuple(jnp.zeros_like(component) for component in B_aux)
        E_correction = interpolate_fields(
            tuple(-0.25*jnp.ones_like(component) for component in pair.E_coarse),
            zero_E,
            runtime.coarse_to_aux_e_maps,
        )
        B_correction = interpolate_fields(
            tuple(0.125*jnp.ones_like(component) for component in pair.B_coarse),
            zero_B,
            runtime.coarse_to_aux_b_maps,
        )

        for actual, seeded, correction in zip(E_aux, E[1], E_correction):
            np.testing.assert_allclose(actual, seeded + correction, rtol=0.0, atol=2.0e-14)
        for actual, seeded, correction in zip(B_aux, B[1], B_correction):
            np.testing.assert_allclose(actual, seeded + correction, rtol=0.0, atol=2.0e-14)
        self.assertTrue(all(jnp.all(component == 0.0) for component in J[1]))

    def test_patch_perturbation_cannot_modify_the_root(self):
        E, B, J, rho, phi, external, state, overflow = self.fields
        pair = state.patch_pair
        perturbed_pair = pair._replace(
            E_fine=tuple(component.at[..., 6, 6, 6].add(0.1) for component in pair.E_fine)
        )
        perturbed_fields = (E, B, J, rho, phi, external, state._replace(patch_pair=perturbed_pair), overflow)

        advance = jax.jit(lambda fields: self.evolve(
            self.particles, self.species_config, fields, self.static, self.dynamic
        )[1])
        reference = advance(self.fields)
        perturbed = advance(perturbed_fields)

        for reference_root, perturbed_root in zip((*reference[0][0], *reference[1][0]),
                                                   (*perturbed[0][0], *perturbed[1][0])):
            np.testing.assert_array_equal(reference_root, perturbed_root)

    def test_zero_fields_remain_exactly_zero_under_jit(self):
        E_root, B_root, J_root = (field[0] for field in self.fields[:3])
        E, B, J, state = initialize_fmr_fields_from_root(
            tuple(jnp.zeros_like(component) for component in E_root),
            tuple(jnp.zeros_like(component) for component in B_root),
            tuple(jnp.zeros_like(component) for component in J_root),
            self.static,
            self.dynamic,
        )
        zero_fields = (E, B, J, *self.fields[3:6], state, self.fields[7])
        advance = jax.jit(lambda fields: self.evolve(
            self.particles, self.species_config, fields, self.static, self.dynamic
        )[1])
        result = advance(zero_fields)

        for field in (*result[0], *result[1], *result[2]):
            self.assertTrue(all(jnp.all(component == 0.0) for component in field))


if __name__ == "__main__":
    unittest.main()
