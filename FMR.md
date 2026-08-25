# WarpX-style field-only fixed mesh refinement

PyPIC3D now uses one static fine/coarse correction pair behind PML boundaries.
The root grid, the fine correction grid, and a same-region coarse correction
grid advance Maxwell's equations independently.  The physical refined output is

\[
F_{\mathrm{aux}} = F_{\mathrm{fine}}
    + I\!\left(F_{\mathrm{root}}-F_{\mathrm{coarse}}\right).
\]

This is the WarpX electromagnetic field organization, using PyPIC3D's existing
ADE PML rather than WarpX's split-field PML.

## Configuration

The root is implicit and exactly one ratio-2 child is required.  The configured
`coarse_start/coarse_stop` box is the physical refined core.  `pml_cells` is
the PML thickness measured in coarse-grid cells, and the coarse PML extent must
remain inside the root.

```toml
[fmr]
enabled = true
pml_cells = [8, 8, 8]
pml_order = 3.0
pml_target_reflection = 1.0e-8

[[fmr.patches]]
parent = 0
refinement_ratio = 2
coarse_start = [12, 12, 12]
coarse_stop = [28, 28, 28]
```

Every configured PML width must be at least two coarse cells.  A ratio-2 fine
solver receives twice as many PML cells in each axis, so the fine and coarse
correction grids have identical physical PML bounds.  This equality is needed
for the two independently damped fields to cancel in
`I(F_root - F_coarse)` near the refined-core boundary.  Conductivity is
calculated from each solver's own spacing and physical thickness.  The root
keeps its configured tile topology; fine, coarse, and auxiliary grids are one
logical tile in this milestone.  When the root uses more than one JAX device,
that logical patch tile is replicated over the root device set so the complete
field tuple can remain under one `jax.jit`; its halo update is still the same
single-tile boundary operation.  Automatic CFL selection uses the fine
spacing, while an explicit `dt` is preserved.

## Runtime state and timestep

Output fields remain patch-major with exactly two blocks:

- `E = (E_root, E_aux)` and `B = (B_root, B_aux)`;
- `J = (J_root, J_aux)`, with both currents zero in this phase;
- `FMRState(FMRPatchPairState(...))` occupies the ordinary field tuple's PML
  state slot.

`FMRPatchPairState` owns `E_fine`, `B_fine`, `E_coarse`, `B_coarse`, and the two
ADE PML states.  Raw correction fields and their PML cells are not output.

Initialization first refreshes the root halos.  The coincident coarse grid is
copied from the root over its core and PML extent, then the fine grid is seeded
with component-staggered fourth-order interpolation.  ADE memories start at
zero.  Demos that assign analytic root data call
`initialize_fmr_fields_from_root` again after that assignment.

One global step is performed in this visible order:

1. advance root, fine, and coarse `B` by `dt/2`;
2. advance all three `E` fields by `dt` with zero correction current;
3. advance all three `B` fields by the second `dt/2`;
4. compose the auxiliary E and B fields on the refined core.

There is no restriction, interface synchronization, ownership mask, metric
weighting, subcycling, or patch-driven modification of the root.

## Output and examples

The normal asynchronous openPMD writer emits root plus auxiliary fields only.
Both blocks preserve Cartesian geometry, Yee component positions, C ordering,
timing, aliases, and FMR parent metadata.  `fields.visit` therefore uses
`!NBLOCKS 2`.

The primary acceptance example is:

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=1 \
python demos/fmr_linear_wave_2d/run_fmr_linear_wave.py
```

The larger visualization is:

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=1 \
python demos/fmr_annular_wave_2d/run_fmr_annular_wave.py
```

## Retired interface baseline

The deleted synchronized-interface algorithm had a strict periodic fine-region
convergence gate of order 1.8.  Its last multi-patch baseline reached only
`1.69019`; it was retained as a known failure rather than relaxed.  That
algorithm, its reverse transfers, ownership masks, FMR curls, and composite
quadrature have now been removed.  Their replacement gates test fourth-order
staggered transfer, the auxiliary identity, independent ordinary Yee/ADE
stages, PML reflection, root isolation, JIT trajectories, and two-block output.

## Convergence baseline

The current x64 CPU baseline uses resolutions 16, 32, and 64 for FMR transfers
and evolution, and 32, 64, and 128 for the ordinary Yee curls.  Errors are L2
norms.  The y- and z-directed transfer experiments agree with the x-directed
values to roundoff.

| diagnostic | errors, coarse to fine | observed orders |
| --- | --- | --- |
| E-to-B curl | `1.13534e-3, 2.83937e-4, 7.09905e-5` | `1.99948, 1.99987` |
| B-to-E curl | `1.13534e-3, 2.83937e-4, 7.09905e-5` | `1.99948, 1.99987` |
| coarse-to-fine E | `2.04651e-3, 8.89299e-5, 3.89757e-6` | `4.52435, 4.51202` |
| coarse-to-fine B | `1.71136e-3, 7.52840e-5, 3.42035e-6` | `4.50666, 4.46013` |
| coarse-to-auxiliary E | `4.81525e-4, 3.03879e-5, 1.90384e-6` | `3.98604, 3.99651` |
| coarse-to-auxiliary B | `4.86459e-4, 3.07002e-5, 1.92343e-6` | `3.98600, 3.99650` |

The fixed-geometry correction-pair study keeps one physical PML thickness
across the resolution sequence.  Its first refinement includes a large coarse
PML transient, so acceptance uses the last-pair asymptotic order without
hiding the coarsest error.

| evolved subset | errors at 16, 32, 64 | observed orders |
| --- | --- | --- |
| root on auxiliary grid | `1.07342e-3, 2.51067e-4, 6.24938e-5` | `2.09607, 2.00629` |
| coarse correction | `1.97193e-2, 3.12725e-4, 6.99375e-5` | `5.97857, 2.16076` |
| fine correction | `4.87572e-4, 7.50793e-5, 2.23576e-5` | `2.69913, 1.74765` |
| auxiliary full core | `1.99069e-2, 1.69168e-4, 2.08755e-5` | `6.87866, 3.01858` |
| auxiliary middle | `4.23982e-4, 8.25032e-5, 1.95289e-5` | `2.36148, 2.07884` |
| auxiliary boundary | `5.60807e-2, 6.18242e-4, 7.86383e-5` | `6.50319, 2.97487` |
| boundary correction | `5.59206e-2, 6.57952e-4, 8.95913e-5` | `6.40925, 2.87655` |

At fixed spatial resolution, successive B-E-B timestep refinements have
self-errors `7.60490e-6` and `1.90108e-6`, giving order `2.00011`.  The ADE
PML reflection ratio is `0.003876` at both tested spacings.  Exact coincident
root-to-coarse copies, the curl adjoint identity, and the auxiliary composition
formula pass at their roundoff tolerances.

For the resolved annular demonstration, root-versus-auxiliary edge RMS values
at steps 8, 16, 24, and 32 are `3.43512e-3`, `3.13579e-3`, `3.02622e-3`, and
`6.66239e-3`.  Composite rendering still requires the owning
`vtkOverlappingAMR` view; raw overlapping `.visit` blocks are not a numerical
continuity diagnostic.

## Explicitly unsupported

- particles, deposition, current/gather buffers;
- siblings, nesting, moving patches, and subcycling;
- external or restart fields;
- root PML and the super-Gaussian absorber; and
- raw fine/coarse correction output.

A wave arriving later solely from outside the correction grids is represented
by the interpolated root contribution.  Producing new fine-grid corrections
from later particle/current sources is deferred to the particle phase.
