import inspect
import unittest
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

import PyPIC3D.solvers.yee.fmr.curls as curls_module
from PyPIC3D.initialization import initialize_fields
from PyPIC3D.solvers.yee.fmr import (
    B_FIELD_LOCATIONS,
    E_FIELD_LOCATIONS,
    build_fmr_hierarchy,
    initialize_fmr_patch_fields,
    load_fmr_patches,
    synchronize_b_patches,
    synchronize_e_patches,
    validate_fmr_configuration,
)
from PyPIC3D.solvers.yee.fmr.curls import fmr_curl_b_to_e, fmr_curl_e_to_b
from PyPIC3D.solvers.yee.fmr.grids import component_tiled_coordinates
from PyPIC3D.solvers.yee.fmr.time_loop import update_B_fmr, update_E_fmr
from PyPIC3D.solvers.yee.fmr.transfers import (
    _canonical_storage_indices,
    _flat_storage_indices,
    interpolate_coarse_to_fine,
    interpolate_fine_to_coarse,
)
from tests.kernel_fixtures import kernel_parameters


jax.config.update("jax_enable_x64", True)


def _geometry(n=12):
    return {
        "Nx": n,
        "Ny": n,
        "Nz": n,
        "dx": 1.0/n,
        "dy": 1.0/n,
        "dz": 1.0/n,
        "x_min": 0.0,
        "x_max": 1.0,
        "y_min": 0.0,
        "y_max": 1.0,
        "z_min": 0.0,
        "z_max": 1.0,
    }


def _config(patches):
    return {"fmr": {"enabled": True, "patches": patches}}


def _one_patch(tile_shape=None):
    patch = {
        "parent": 0,
        "refinement_ratio": 2,
        "coarse_start": [3, 3, 3],
        "coarse_stop": [9, 9, 9],
    }
    if tile_shape is not None:
        patch["tile_shape"] = list(tile_shape)
    return [patch]


def _sibling_patches():
    return [
        {
            "parent": 0,
            "refinement_ratio": 2,
            "coarse_start": [1, 1, 1],
            "coarse_stop": [4, 4, 4],
            "tile_shape": [3, 6, 6],
        },
        {
            "parent": 0,
            "refinement_ratio": 2,
            "coarse_start": [8, 8, 8],
            "coarse_stop": [11, 11, 11],
            "tile_shape": [3, 6, 6],
        },
    ]


def _nested_patches():
    return [
        {
            "parent": 0,
            "refinement_ratio": 2,
            "coarse_start": [2, 2, 2],
            "coarse_stop": [10, 10, 10],
            "tile_shape": [8, 16, 16],
        },
        {
            "parent": 1,
            "refinement_ratio": 2,
            "coarse_start": [4, 4, 4],
            "coarse_stop": [12, 12, 12],
            "tile_shape": [8, 16, 16],
        },
    ]


def _case(patch_specs, root_tile_shape=(12, 12, 12)):
    n = 12
    static_parameters, dynamic_parameters = kernel_parameters(
        Nx=n,
        Ny=n,
        Nz=n,
        x_wind=1.0,
        y_wind=1.0,
        z_wind=1.0,
        x_min=0.0,
        y_min=0.0,
        z_min=0.0,
        tile_shape=root_tile_shape,
        guard_cells=2,
        dt=1.0e-3,
        C=1.0,
        eps=1.0,
        mu=1.0,
    )
    patches = load_fmr_patches(
        _config(patch_specs),
        _geometry(n),
        root_tile_shape,
    )
    static_parameters = static_parameters._replace(
        fmr_enabled=True,
        fmr_patches=patches,
        field_mesh=patches[0].field_mesh,
    )
    dynamic_parameters = dynamic_parameters._replace(
        fmr=build_fmr_hierarchy(static_parameters, dynamic_parameters)
    )
    E0, B0, J0, phi, rho = initialize_fields(static_parameters, dynamic_parameters)
    E, B, J = initialize_fmr_patch_fields(
        E0,
        B0,
        J0,
        static_parameters,
        dynamic_parameters,
    )
    return static_parameters, dynamic_parameters, E, B, J, rho, phi


@lru_cache(maxsize=1)
def _single_tile_case():
    return _case(_one_patch())


@lru_cache(maxsize=1)
def _sibling_case():
    return _case(_sibling_patches(), root_tile_shape=(6, 12, 12))


def _polynomial_vector(runtime, locations, degree=3):
    result = []
    for component, component_locations in enumerate(locations):
        x, y, z = component_tiled_coordinates(runtime.grids, component_locations)
        value = 1.0 + (component + 1.0)*x - 0.3*y + 0.2*z + x*y + y*z + x*z
        value += x**2 - 0.5*y**2 + 0.25*z**2
        if degree == 3:
            value += 0.2*x**3 - 0.1*y**3 + 0.05*z**3 + 0.3*x*y*z
        result.append(value)
    return tuple(result)


def _map_values(component, transfer_map):
    return component.reshape((-1,))[transfer_map.target_indices]


def _assemble_tiles(values):
    ntx, nty, ntz, nx, ny, nz = values.shape
    return values.transpose((0, 3, 1, 4, 2, 5)).reshape(
        (ntx*nx, nty*ny, ntz*nz)
    )


def _assemble_patch(component, guard_cells):
    g = int(guard_cells)
    return _assemble_tiles(component[:, :, :, g:-g, g:-g, g:-g])


class TestFMRPatchConfiguration(unittest.TestCase):
    def test_patch_tree_derives_depth_geometry_and_independent_tiles(self):
        patches = load_fmr_patches(
            _config(_nested_patches()),
            _geometry(),
            (6, 12, 12),
        )
        self.assertEqual(tuple(patch.index for patch in patches), (0, 1, 2))
        self.assertEqual(tuple(patch.parent for patch in patches), (-1, 0, 1))
        self.assertEqual(tuple(patch.depth for patch in patches), (0, 1, 2))
        self.assertEqual(patches[1].spacing, (1/24, 1/24, 1/24))
        self.assertEqual(patches[2].spacing, (1/48, 1/48, 1/48))
        self.assertEqual(patches[1].field_mesh.devices.shape, (2, 1, 1))

    def test_patch_schema_has_no_levels_alias(self):
        config = {"fmr": {"enabled": True, "levels": _one_patch()}}
        with self.assertRaisesRegex(NotImplementedError, "levels"):
            validate_fmr_configuration(config, {"solver": "electrodynamic_yee"}, {})

    def test_invalid_parent_ratio_and_tile_shape_are_rejected(self):
        cases = (
            ({**_one_patch()[0], "parent": 1}, "earlier integer"),
            ({**_one_patch()[0], "refinement_ratio": 4}, "refinement_ratio = 2"),
            ({**_one_patch()[0], "tile_shape": [5, 12, 12]}, "divide the patch shape"),
        )
        for patch, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    load_fmr_patches(_config([patch]), _geometry(), (12, 12, 12))

    def test_patch_mesh_rejects_unavailable_device_capacity(self):
        with self.assertRaisesRegex(ValueError, "one logical tile per device"):
            load_fmr_patches(
                _config(_one_patch()),
                _geometry(),
                (1, 1, 1),
            )

    def test_sibling_overlap_and_contact_are_rejected(self):
        first = {
            "parent": 0,
            "refinement_ratio": 2,
            "coarse_start": [2, 2, 2],
            "coarse_stop": [6, 6, 6],
        }
        for second_start in (5, 6):
            second = {
                "parent": 0,
                "refinement_ratio": 2,
                "coarse_start": [second_start, 2, 2],
                "coarse_stop": [10, 6, 6],
            }
            with self.subTest(second_start=second_start):
                with self.assertRaisesRegex(ValueError, "disjoint and non-touching"):
                    load_fmr_patches(_config([first, second]), _geometry(), (12, 12, 12))


class TestFMRTiledTransfers(unittest.TestCase):
    def test_fourth_order_transfers_are_exact_on_tiled_sibling_patches(self):
        _, dynamic, E, B, *_ = _sibling_case()
        for interface in dynamic.fmr.interfaces:
            parent_runtime = dynamic.fmr.patches[interface.parent]
            child_runtime = dynamic.fmr.patches[interface.child]
            for locations, templates, coarse_maps, fine_maps in (
                (
                    E_FIELD_LOCATIONS,
                    E,
                    interface.e_coarse_to_fine_maps,
                    interface.e_fine_to_coarse_maps,
                ),
                (
                    B_FIELD_LOCATIONS,
                    B,
                    interface.b_coarse_to_fine_maps,
                    interface.b_fine_to_coarse_maps,
                ),
            ):
                parent = _polynomial_vector(parent_runtime, locations)
                child = _polynomial_vector(child_runtime, locations)
                interpolated_child = interpolate_coarse_to_fine(
                    parent,
                    tuple(jnp.zeros_like(component) for component in templates[interface.child]),
                    coarse_maps,
                )
                interpolated_parent = interpolate_fine_to_coarse(
                    child,
                    tuple(jnp.zeros_like(component) for component in templates[interface.parent]),
                    fine_maps,
                )
                for computed, exact, transfer_map in zip(interpolated_child, child, coarse_maps):
                    self.assertEqual(transfer_map.source_indices.shape[1], 64)
                    self.assertTrue(jnp.allclose(
                        _map_values(computed, transfer_map),
                        _map_values(exact, transfer_map),
                        rtol=2.0e-12,
                        atol=2.0e-12,
                    ))
                for computed, exact, transfer_map in zip(interpolated_parent, parent, fine_maps):
                    self.assertTrue(jnp.allclose(
                        _map_values(computed, transfer_map),
                        _map_values(exact, transfer_map),
                        rtol=2.0e-12,
                        atol=2.0e-12,
                    ))

    def test_sibling_synchronization_is_idempotent_and_independent(self):
        static, dynamic, E, *_ = _sibling_case()
        fields = tuple(
            _polynomial_vector(runtime, E_FIELD_LOCATIONS)
            for runtime in dynamic.fmr.patches
        )
        synchronized = synchronize_e_patches(fields, static, dynamic)
        synchronized_twice = synchronize_e_patches(synchronized, static, dynamic)
        for actual, expected in zip(
            jax.tree_util.tree_leaves(synchronized),
            jax.tree_util.tree_leaves(synchronized_twice),
        ):
            self.assertTrue(jnp.allclose(actual, expected, rtol=0.0, atol=2.0e-13))

        perturbed = list(fields)
        perturbed[2] = tuple(component + 1000.0 for component in perturbed[2])
        synchronized_perturbed = synchronize_e_patches(tuple(perturbed), static, dynamic)
        for reference, actual, transfer_map in zip(
            synchronized[1],
            synchronized_perturbed[1],
            dynamic.fmr.interfaces[0].e_coarse_to_fine_maps,
        ):
            self.assertTrue(jnp.allclose(
                _map_values(reference, transfer_map),
                _map_values(actual, transfer_map),
                rtol=0.0,
                atol=2.0e-13,
            ))

    def test_nested_synchronization_runs_deepest_to_root(self):
        static, dynamic, *_ = _case(_nested_patches(), root_tile_shape=(6, 12, 12))
        fields = tuple(
            _polynomial_vector(runtime, E_FIELD_LOCATIONS)
            for runtime in dynamic.fmr.patches
        )
        synchronized = synchronize_e_patches(fields, static, dynamic)
        synchronized_twice = synchronize_e_patches(synchronized, static, dynamic)
        for actual, expected in zip(
            jax.tree_util.tree_leaves(synchronized),
            jax.tree_util.tree_leaves(synchronized_twice),
        ):
            self.assertTrue(jnp.allclose(actual, expected, rtol=0.0, atol=3.0e-13))

    def test_restriction_leaves_nontransfer_parent_shadow_untouched(self):
        static, dynamic, E, *_ = _single_tile_case()
        fields = (
            tuple(jnp.zeros_like(component) for component in E[0]),
            tuple(jnp.ones_like(component) for component in E[1]),
        )
        synchronized = synchronize_e_patches(fields, static, dynamic)
        interface = dynamic.fmr.interfaces[0]
        parent_patch = static.fmr_patches[0]
        storage, _ = _canonical_storage_indices(parent_patch, static.guard_cells)
        canonical = _flat_storage_indices(storage, parent_patch, static.guard_cells)

        for component, transfer_map in zip(
            synchronized[0],
            interface.e_fine_to_coarse_maps,
        ):
            untouched = jnp.setdiff1d(
                canonical,
                transfer_map.target_indices,
                assume_unique=True,
            )
            self.assertTrue(jnp.all(component.reshape(-1)[untouched] == 0.0))
            self.assertTrue(jnp.allclose(
                component.reshape(-1)[transfer_map.target_indices],
                1.0,
                rtol=0.0,
                atol=2.0e-13,
            ))


class TestFMRExplicitCurlsAndUpdates(unittest.TestCase):
    def test_production_fmr_modules_have_no_generated_transpose(self):
        source = inspect.getsource(curls_module)
        for forbidden in ("linear_transpose", "jax.vjp", "jacobian"):
            self.assertNotIn(forbidden, source)

    def test_tiled_multi_patch_beb_step_is_jittable_and_finite(self):
        static, dynamic, E, B, J, *_ = _sibling_case()
        shapes = tuple(leaf.shape for leaf in jax.tree_util.tree_leaves((E, B)))
        dtypes = tuple(leaf.dtype for leaf in jax.tree_util.tree_leaves((E, B)))

        @jax.jit
        def step(E_now, B_now, J_now):
            B_now = update_B_fmr(E_now, B_now, static, dynamic)
            E_now = update_E_fmr(E_now, B_now, J_now, static, dynamic)
            B_now = update_B_fmr(E_now, B_now, static, dynamic)
            return E_now, B_now

        E_after, B_after = step(E, B, J)
        jax.block_until_ready((E_after, B_after))
        self.assertEqual(tuple(leaf.shape for leaf in jax.tree_util.tree_leaves((E_after, B_after))), shapes)
        self.assertEqual(tuple(leaf.dtype for leaf in jax.tree_util.tree_leaves((E_after, B_after))), dtypes)
        self.assertTrue(all(
            bool(jnp.all(jnp.isfinite(leaf)))
            for leaf in jax.tree_util.tree_leaves((E_after, B_after))
        ))

        E_synchronized = synchronize_e_patches(E_after, static, dynamic)
        B_synchronized = synchronize_b_patches(B_after, static, dynamic)
        for actual, expected in zip(
            jax.tree_util.tree_leaves((E_after, B_after)),
            jax.tree_util.tree_leaves((E_synchronized, B_synchronized)),
        ):
            self.assertTrue(jnp.allclose(actual, expected, rtol=0.0, atol=2.0e-13))

    def test_single_tile_and_multi_tile_patch_storage_match(self):
        single = _case(_one_patch())
        tiled = _case(
            _one_patch(tile_shape=(6, 12, 12)),
            root_tile_shape=(6, 12, 12),
        )

        results = []
        for static, dynamic, _, _, J, *_ in (single, tiled):
            E = tuple(
                _polynomial_vector(runtime, E_FIELD_LOCATIONS)
                for runtime in dynamic.fmr.patches
            )
            B = tuple(
                _polynomial_vector(runtime, B_FIELD_LOCATIONS)
                for runtime in dynamic.fmr.patches
            )
            E_sync = synchronize_e_patches(E, static, dynamic)
            B_sync = synchronize_b_patches(B, static, dynamic)
            curl_E = fmr_curl_e_to_b(E, static, dynamic)
            curl_B = fmr_curl_b_to_e(B, static, dynamic)

            @jax.jit
            def step(E_now, B_now, J_now):
                B_now = update_B_fmr(E_now, B_now, static, dynamic)
                E_now = update_E_fmr(E_now, B_now, J_now, static, dynamic)
                return E_now, update_B_fmr(E_now, B_now, static, dynamic)

            E_after, B_after = step(E, B, J)
            jax.block_until_ready((E_after, B_after))
            results.append((E_sync, B_sync, curl_E, curl_B, E_after, B_after))

        g = single[0].guard_cells
        for stage, (single_fields, tiled_fields) in enumerate(zip(*results)):
            for single_patch, tiled_patch in zip(single_fields, tiled_fields):
                for single_component, tiled_component in zip(single_patch, tiled_patch):
                    self.assertEqual(single_component.dtype, tiled_component.dtype)
                    assemble = _assemble_tiles if stage in (2, 3) else (
                        lambda values: _assemble_patch(values, g)
                    )
                    np.testing.assert_allclose(
                        np.asarray(assemble(single_component)),
                        np.asarray(assemble(tiled_component)),
                        rtol=2.0e-13,
                        atol=2.0e-13,
                    )

        for single_runtime, tiled_runtime in zip(
            single[1].fmr.patches,
            tiled[1].fmr.patches,
        ):
            for single_mask, tiled_mask in zip(
                (*single_runtime.e_active_masks, *single_runtime.b_active_masks),
                (*tiled_runtime.e_active_masks, *tiled_runtime.b_active_masks),
            ):
                np.testing.assert_array_equal(
                    np.asarray(_assemble_tiles(single_mask)),
                    np.asarray(_assemble_tiles(tiled_mask)),
                )

    def test_manufactured_patch_curls_preserve_shapes(self):
        static, dynamic, *_ = _single_tile_case()
        E = tuple(_polynomial_vector(runtime, E_FIELD_LOCATIONS) for runtime in dynamic.fmr.patches)
        B = tuple(_polynomial_vector(runtime, B_FIELD_LOCATIONS) for runtime in dynamic.fmr.patches)
        curl_E = fmr_curl_e_to_b(E, static, dynamic)
        curl_B = fmr_curl_b_to_e(B, static, dynamic)
        for curls in (curl_E, curl_B):
            for curl in curls:
                self.assertTrue(all(
                    bool(jnp.all(jnp.isfinite(component)))
                    for component in curl
                ))


if __name__ == "__main__":
    unittest.main()
