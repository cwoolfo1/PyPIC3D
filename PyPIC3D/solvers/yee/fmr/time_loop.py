"""Independent root/fine/coarse B-E-B evolution for nested FMR."""

from PyPIC3D.solvers.yee.first_order_yee import update_B, update_E

from .currents import deposit_fmr_current
from .hierarchy import (
    _solver_dynamic_parameters,
    _solver_static_parameters,
    compose_fmr_auxiliary_fields,
)
from .particles import advance_fmr_particle_positions, push_fmr_particles
from .types import FMRPatchPairState, FMRState


def time_loop_electrodynamic_fmr_fields(
    particles,
    species_config,
    fields,
    static_parameters,
    dynamic_parameters,
):
    """Advance patch-major particles and every PML-terminated field pair."""

    (
        E_patches,
        B_patches,
        J_templates,
        rho,
        phi,
        external_fields,
        fmr_state,
        overflow_previous,
    ) = fields
    E_root = E_patches[0]
    B_root = B_patches[0]

    particles, push_overflow = push_fmr_particles(
        particles,
        species_config,
        E_patches,
        B_patches,
        static_parameters,
        dynamic_parameters,
    )
    particles, centered_overflow = advance_fmr_particle_positions(
        particles,
        species_config,
        dynamic_parameters.dt / 2,
        static_parameters,
        dynamic_parameters,
    )
    (
        J_patches,
        J_fine_patches,
        J_coarse_patches,
        current_overflow,
    ) = deposit_fmr_current(
        particles,
        species_config,
        J_templates,
        static_parameters,
        dynamic_parameters,
    )
    particles, fullstep_overflow = advance_fmr_particle_positions(
        particles,
        species_config,
        dynamic_parameters.dt / 2,
        static_parameters,
        dynamic_parameters,
    )
    overflow = (
        overflow_previous
        | push_overflow
        | centered_overflow
        | current_overflow
        | fullstep_overflow
    )
    J_root = J_patches[0]

    patch_solvers = tuple(
        (
            _solver_static_parameters(static_parameters, patch.fine_solver),
            _solver_static_parameters(static_parameters, patch.coarse_solver),
            _solver_dynamic_parameters(
                dynamic_parameters,
                patch.fine_solver,
                runtime.fine_grids,
            ),
            _solver_dynamic_parameters(
                dynamic_parameters,
                patch.coarse_solver,
                runtime.coarse_grids,
            ),
        )
        for patch, runtime in zip(
            static_parameters.fmr_patches[1:],
            dynamic_parameters.fmr.patches[1:],
        )
    )

    # Faraday half step on every independent Maxwell grid.
    B_root, root_pml = update_B(
        E_root,
        B_root,
        static_parameters,
        dynamic_parameters,
        fmr_state.root_pml,
    )
    half_step_pairs = []
    for pair, solvers in zip(fmr_state.patch_pairs, patch_solvers):
        fine_static, coarse_static, fine_dynamic, coarse_dynamic = solvers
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
        half_step_pairs.append((B_fine, B_coarse, fine_pml, coarse_pml))

    # Ampere full step with the same restricted current on each coarse patch
    # and its parent. This is the source cancellation required by composition.
    E_root, root_pml = update_E(
        E_root,
        B_root,
        J_root,
        static_parameters,
        dynamic_parameters,
        root_pml,
    )
    full_step_pairs = []
    for pair, half_step, J_fine, J_coarse, solvers in zip(
        fmr_state.patch_pairs,
        half_step_pairs,
        J_fine_patches,
        J_coarse_patches,
        patch_solvers,
    ):
        B_fine, B_coarse, fine_pml, coarse_pml = half_step
        fine_static, coarse_static, fine_dynamic, coarse_dynamic = solvers
        E_fine, fine_pml = update_E(
            pair.E_fine,
            B_fine,
            J_fine,
            fine_static,
            fine_dynamic,
            fine_pml,
        )
        E_coarse, coarse_pml = update_E(
            pair.E_coarse,
            B_coarse,
            J_coarse,
            coarse_static,
            coarse_dynamic,
            coarse_pml,
        )
        full_step_pairs.append(
            (E_fine, E_coarse, B_fine, B_coarse, fine_pml, coarse_pml)
        )

    # Complete the leapfrog magnetic update on every independent grid.
    B_root, root_pml = update_B(
        E_root,
        B_root,
        static_parameters,
        dynamic_parameters,
        root_pml,
    )
    patch_pairs = []
    for full_step, solvers in zip(full_step_pairs, patch_solvers):
        E_fine, E_coarse, B_fine, B_coarse, fine_pml, coarse_pml = full_step
        fine_static, coarse_static, fine_dynamic, coarse_dynamic = solvers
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
        patch_pairs.append(FMRPatchPairState(
            E_fine=E_fine,
            B_fine=B_fine,
            E_coarse=E_coarse,
            B_coarse=B_coarse,
            fine_pml=fine_pml,
            coarse_pml=coarse_pml,
        ))

    fmr_state = FMRState(root_pml=root_pml, patch_pairs=tuple(patch_pairs))
    E_patches, B_patches = compose_fmr_auxiliary_fields(
        E_root,
        B_root,
        fmr_state,
        static_parameters,
        dynamic_parameters,
    )
    fields = (
        E_patches,
        B_patches,
        J_patches,
        rho,
        phi,
        external_fields,
        fmr_state,
        overflow,
    )
    return particles, fields
