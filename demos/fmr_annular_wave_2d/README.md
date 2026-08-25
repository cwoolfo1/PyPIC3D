# Inward FMR annular electromagnetic wave

This demo evolves a source-free, z-invariant TMz electromagnetic wave packet
on the production Yee FMR timestep. The initial electric field is an annulus,

```text
Ez(r) = exp[-(r - r0)^2 / (2 sigma^2)] cos[2 pi (r - r0) / wavelength],
```

with `r0 = 0.68`, `sigma = 0.06`, and `wavelength = 0.16`. The pulse begins in
the root-only coarse region outside the refined core. Its
azimuthal magnetic field has `Bphi = Ez / c`; this sign selects inward
propagation. It crosses into the origin-centered fine patch, focuses near the
origin, and then expands back through the coarse-fine interface. Eight-cell
PMLs on the four outer x-y boundaries absorb the outgoing pulse; z remains
periodic for this z-invariant slab.

From the repository root, run:

```bash
python demos/fmr_annular_wave_2d/run_fmr_annular_wave.py
```

For a short headless smoke run without writing into the repository:

```bash
python demos/fmr_annular_wave_2d/run_fmr_annular_wave.py --steps 8 --output-dir /tmp/fmr-annular
```

The runner resolves its configuration and output directory relative to its own
location, so it can also be invoked by its path from another working directory.
It writes the initial state plus 24 evolved output times to:

```text
demos/fmr_annular_wave_2d/data/
```

## Composite view in ParaView

Open `simulation.fmr.json` with the **openPMD FMR Reader** and color the source
directly by `E_z`. The manifest evaluates every staggered component on the
physical `z=0` plane and emits a coplanar `vtkOverlappingAMR`; covered root
cells are marked hidden before rendering. No Slice filter is needed.

The per-patch ParaView helpers are written as
`fields_level_00_patch_000.pmd` and `fields_level_01_patch_001.pmd`. If the
manifest needs to be regenerated, run:

```bash
openpmd-fmr generate demos/fmr_annular_wave_2d/data \
  --output demos/fmr_annular_wave_2d/simulation.fmr.json --plane z=0
```

## Overlapping diagnostic view in VisIt

`data/fields.visit` groups the full root block and the interior fine block, but
the `.visit` format does not remove root cells covered by the fine patch. It is
useful for inspecting either block separately. Do not render both blocks as a
physical composite; that double rendering makes the square patch visible even
when the numerical solution is correct.
