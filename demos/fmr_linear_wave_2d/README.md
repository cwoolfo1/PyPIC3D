# WarpX-style field-only FMR 2D linear wave

This primary acceptance demo evolves the source-free plane wave

```text
Ez = cos(2 pi x + 2 pi y)
Bx =  cos(2 pi x + 2 pi y) / sqrt(2)
By = -cos(2 pi x + 2 pi y) / sqrt(2)
```

on the root grid and seeds one fine/coarse correction pair from that root.  The
two correction grids evolve independently behind ADE PMLs.  Saved fields are
the root plus the composed auxiliary fine core; raw correction and PML fields
are not written.

Run from the repository root:

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=1 \
python demos/fmr_linear_wave_2d/run_fmr_linear_wave.py
```

For a short smoke run outside the checkout:

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=1 \
python demos/fmr_linear_wave_2d/run_fmr_linear_wave.py \
  --steps 8 --output-dir /tmp/fmr-linear
```

The generated `fields.visit` collection has two blocks per saved time: the
root grid and physical auxiliary patch.  The `.pmd` helpers are
`fields_level_00_patch_000.pmd` and `fields_level_01_patch_001.pmd`.
