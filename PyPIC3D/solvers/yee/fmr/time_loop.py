"""Independent root/fine/coarse B-E-B evolution for WarpX-style FMR."""

import jax.numpy as jnp

from PyPIC3D.solvers.yee.first_order_yee import update_B, update_E

from .hierarchy import (
    _replicate_patch_pair,
    _solver_dynamic_parameters,
    _solver_static_parameters,
    compose_fmr_auxiliary_fields,
)
from .types import FMRPatchPairState, FMRState


def _zero_current(E):
    return tuple(jnp.zeros_like(component) for component in E)


def time_loop_electrodynamic_fmr_fields(
    particles,
    species_config,
    fields,
    static_parameters,
    dynamic_parameters,
):
    """Advance one root and one PML-terminated fine/coarse correction pair."""

    del species_config
    E_patches, B_patches, J_patches, rho, phi, external_fields, fmr_state, overflow = fields
    E_root, _E_aux = E_patches
    B_root, _B_aux = B_patches
    J_root, J_aux = J_patches
    J_root = _zero_current(E_root)
    J_aux = _zero_current(_E_aux)

    patch = static_parameters.fmr_patches[1]
    runtime = dynamic_parameters.fmr.patches[1]
    pair = fmr_state.patch_pair

    fine_static = _solver_static_parameters(static_parameters, patch.fine_solver)
    coarse_static = _solver_static_parameters(static_parameters, patch.coarse_solver)
    fine_dynamic = _solver_dynamic_parameters(
        dynamic_parameters,
        patch.fine_solver,
        runtime.fine_grids,
    )
    coarse_dynamic = _solver_dynamic_parameters(
        dynamic_parameters,
        patch.coarse_solver,
        runtime.coarse_grids,
    )

    # Faraday half step on every independent Maxwell grid.
    B_root, root_pml = update_B(
        E_root,
        B_root,
        static_parameters,
        dynamic_parameters,
        fmr_state.root_pml,
    )
    B_fine, fine_pml = update_B(
        pair.E_fine,
        pair.B_fine,
        fine_static,
        fine_dynamic,
        pair.fine_pml,
    )
    B_coarse, coarse_pml = update_B(
        pair.E_coarse,
        pair.B_coarse,
        coarse_static,
        coarse_dynamic,
        pair.coarse_pml,
    )

    # Ampere full step. The correction currents stay zero in the field-only phase.
    E_root, root_pml = update_E(
        E_root,
        B_root,
        J_root,
        static_parameters,
        dynamic_parameters,
        root_pml,
    )
    E_fine, fine_pml = update_E(
        pair.E_fine,
        B_fine,
        _zero_current(pair.E_fine),
        fine_static,
        fine_dynamic,
        fine_pml,
    )
    E_coarse, coarse_pml = update_E(
        pair.E_coarse,
        B_coarse,
        _zero_current(pair.E_coarse),
        coarse_static,
        coarse_dynamic,
        coarse_pml,
    )

    # Complete the leapfrog magnetic update on all three grids.
    B_root, root_pml = update_B(
        E_root,
        B_root,
        static_parameters,
        dynamic_parameters,
        root_pml,
    )
    B_fine, fine_pml = update_B(
        E_fine,
        B_fine,
        fine_static,
        fine_dynamic,
        fine_pml,
    )
    B_coarse, coarse_pml = update_B(
        E_coarse,
        B_coarse,
        coarse_static,
        coarse_dynamic,
        coarse_pml,
    )

    pair = FMRPatchPairState(
        E_fine=E_fine,
        B_fine=B_fine,
        E_coarse=E_coarse,
        B_coarse=B_coarse,
        fine_pml=fine_pml,
        coarse_pml=coarse_pml,
    )
    local_fmr_state = FMRState(root_pml=root_pml, patch_pair=pair)
    E_aux, B_aux = compose_fmr_auxiliary_fields(
        E_root,
        B_root,
        local_fmr_state,
        static_parameters,
        dynamic_parameters,
    )
    fmr_state = FMRState(
        root_pml=root_pml,
        patch_pair=_replicate_patch_pair(pair, static_parameters.field_mesh)
    )

    fields = (
        (E_root, E_aux),
        (B_root, B_aux),
        (J_root, J_aux),
        rho,
        phi,
        external_fields,
        fmr_state,
        overflow,
    )
    return particles, fields
