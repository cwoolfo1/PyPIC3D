"""Configuration for a nested chain of WarpX-style FMR patch pairs."""

from numbers import Integral, Real

from PyPIC3D.boundary_conditions.ghost_cells import make_field_mesh

from .types import FMRPatch, FMRSolverPatch


def _three_ints(values, name):
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError(f"FMR {name} must contain exactly three integer indices.")
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in values):
        raise ValueError(f"FMR {name} must contain exactly three integer indices.")
    return tuple(int(value) for value in values)


def _fmr_enabled(config):
    raw_fmr = config.get("fmr")
    if not raw_fmr:
        return False

    enabled = raw_fmr.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("FMR enabled must be true or false.")
    return enabled


def _validate_fmr_options(raw_fmr):
    supported = {
        "enabled",
        "patches",
        "pml_cells",
        "pml_order",
        "pml_target_reflection",
    }
    unsupported_options = sorted(set(raw_fmr) - supported)
    if unsupported_options:
        names = ", ".join(unsupported_options)
        raise NotImplementedError(f"Unsupported FMR option(s): {names}.")


def validate_fmr_configuration(config, static_config, plotting_parameters):
    """Reject combinations outside the direct-current particle milestone."""

    raw_fmr = config.get("fmr")
    enabled = _fmr_enabled(config)
    if raw_fmr:
        _validate_fmr_options(raw_fmr)
    if not enabled:
        return

    if static_config["solver"] != "electrodynamic_yee":
        raise NotImplementedError("FMR currently supports only solver='electrodynamic_yee'.")
    if static_config["current_calculation"] != "j_from_rhov":
        raise NotImplementedError(
            "FMR particles currently require current_calculation='j_from_rhov'."
        )
    if config.get("supergaussian"):
        raise NotImplementedError("The supergaussian absorber is not supported with FMR yet.")
    if any(key.startswith("field") for key in config):
        raise NotImplementedError("External or loaded fields cannot populate FMR patches yet.")
    if any(key.startswith("previous_field") for key in config):
        raise NotImplementedError("Previous-field restart cannot populate FMR patches yet.")

    unsupported_diagnostics = (
        "dump_fields",
        "dump_particles",
        "plot_openpmd_particles",
        "plotvelocities",
        "plotchargedensity",
    )
    enabled_diagnostics = [
        name for name in unsupported_diagnostics if plotting_parameters.get(name, False)
    ]
    if enabled_diagnostics:
        names = ", ".join(enabled_diagnostics)
        raise NotImplementedError(f"FMR diagnostics are not patch-aware yet: {names}.")


def _tile_shape(values, shape, name):
    tile_shape = _three_ints(values, name)
    if any(width <= 0 for width in tile_shape):
        raise ValueError(f"FMR {name} entries must be positive.")
    if any(cells % width != 0 for cells, width in zip(shape, tile_shape)):
        raise ValueError(f"FMR {name} must divide the patch shape exactly.")
    return tile_shape


def _patch_mesh(shape, tile_shape):
    tile_grid_shape = tuple(cells // width for cells, width in zip(shape, tile_shape))
    return make_field_mesh(tile_grid_shape)


def _positive_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or float(value) <= 0.0:
        raise ValueError(f"FMR {name} must be positive.")
    return float(value)


def _solver_patch(shape, spacing, lower, pml_cells, tile_counts, field_mesh):
    upper = tuple(origin + cells * ds for origin, cells, ds in zip(lower, shape, spacing))
    if any(cells % count != 0 for cells, count in zip(shape, tile_counts)):
        raise ValueError(
            "FMR padded solver shapes must divide the patch tile topology exactly."
        )
    tile_shape = tuple(cells // count for cells, count in zip(shape, tile_counts))
    return FMRSolverPatch(
        shape=shape,
        spacing=spacing,
        lower=lower,
        upper=upper,
        pml_cells=pml_cells,
        tile_shape=tile_shape,
        field_mesh=field_mesh,
    )


def load_fmr_patches(config, dynamic_config, root_tile_shape):
    """Parse an implicit root plus an ordered ratio-2 refinement chain."""

    raw_fmr = config.get("fmr")
    enabled = _fmr_enabled(config)
    if raw_fmr:
        _validate_fmr_options(raw_fmr)
    if not enabled:
        return ()

    raw_patches = raw_fmr.get("patches", ())
    if not raw_patches:
        raise ValueError("WarpX-style FMR requires at least one [[fmr.patches]] entry.")

    pml_cells = _three_ints(raw_fmr.get("pml_cells"), "pml_cells")
    if any(cells < 2 for cells in pml_cells):
        raise ValueError("FMR pml_cells entries must each be at least two.")
    pml_order = _positive_real(raw_fmr.get("pml_order", 3.0), "pml_order")
    pml_target_reflection = _positive_real(
        raw_fmr.get("pml_target_reflection", 1.0e-8),
        "pml_target_reflection",
    )
    if pml_target_reflection >= 1.0:
        raise ValueError("FMR pml_target_reflection must be less than one.")

    root_shape = tuple(int(dynamic_config[name]) for name in ("Nx", "Ny", "Nz"))
    root_tile_shape = _tile_shape(root_tile_shape, root_shape, "root tile_shape")
    root_spacing = tuple(float(dynamic_config[name]) for name in ("dx", "dy", "dz"))
    root_lower = tuple(float(dynamic_config[f"{axis}_min"]) for axis in ("x", "y", "z"))
    root_upper = tuple(float(dynamic_config[f"{axis}_max"]) for axis in ("x", "y", "z"))

    root_field_mesh = _patch_mesh(root_shape, root_tile_shape)
    root_patch = FMRPatch(
        index=0,
        depth=0,
        parent=-1,
        refinement_ratio=1,
        parent_start=(0, 0, 0),
        parent_stop=root_shape,
        shape=root_shape,
        spacing=root_spacing,
        lower=root_lower,
        upper=root_upper,
        tile_shape=root_tile_shape,
        field_mesh=root_field_mesh,
        pml_cells=(0, 0, 0),
        pml_order=0.0,
        pml_target_reflection=0.0,
        fine_solver=None,
        coarse_solver=None,
    )

    patch_keys = {
        "parent",
        "refinement_ratio",
        "coarse_start",
        "coarse_stop",
        "tile_shape",
    }
    root_tile_counts = tuple(
        cells // width for cells, width in zip(root_shape, root_tile_shape)
    )

    patches = [root_patch]
    for patch_index, raw_patch in enumerate(raw_patches, start=1):
        unsupported_options = sorted(set(raw_patch) - patch_keys)
        if unsupported_options:
            names = ", ".join(unsupported_options)
            raise NotImplementedError(f"Unsupported FMR patch option(s): {names}.")

        parent_index = patch_index - 1
        if raw_patch.get("parent") != parent_index:
            raise ValueError(
                f"FMR patch {patch_index} must use parent = {parent_index}; "
                "siblings and skipped levels are not supported."
            )
        if raw_patch.get("refinement_ratio") != 2:
            raise ValueError("The FMR implementation requires refinement_ratio = 2.")

        parent = patches[parent_index]
        parent_start = _three_ints(raw_patch.get("coarse_start"), "coarse_start")
        parent_stop = _three_ints(raw_patch.get("coarse_stop"), "coarse_stop")
        for start, stop, cells, pml_width in zip(
            parent_start,
            parent_stop,
            parent.shape,
            pml_cells,
        ):
            if not 0 <= start < stop <= cells:
                raise ValueError(
                    "FMR bounds must satisfy 0 <= coarse_start < coarse_stop "
                    "<= parent shape."
                )
            if stop - start < 4:
                raise ValueError(
                    "The refined core must span at least four parent cells per axis."
                )
            if start < pml_width or stop + pml_width > cells:
                raise ValueError(
                    "The coarse-patch PML extent must remain inside the parent patch."
                )

        ratio = 2
        coarse_pml_cells = pml_cells
        fine_pml_cells = tuple(ratio * cells for cells in coarse_pml_cells)
        coarse_core_shape = tuple(
            stop - start for start, stop in zip(parent_start, parent_stop)
        )
        fine_core_shape = tuple(ratio * cells for cells in coarse_core_shape)
        fine_spacing = tuple(ds / ratio for ds in parent.spacing)
        core_lower = tuple(
            lower + start * ds
            for lower, start, ds in zip(parent.lower, parent_start, parent.spacing)
        )
        core_upper = tuple(
            lower + stop * ds
            for lower, stop, ds in zip(parent.lower, parent_stop, parent.spacing)
        )

        coarse_solver_shape = tuple(
            cells + 2 * pml
            for cells, pml in zip(coarse_core_shape, coarse_pml_cells)
        )
        coarse_solver_lower = tuple(
            lower - pml * ds
            for lower, pml, ds in zip(core_lower, coarse_pml_cells, parent.spacing)
        )
        fine_solver_shape = tuple(
            cells + 2 * pml
            for cells, pml in zip(fine_core_shape, fine_pml_cells)
        )
        fine_solver_lower = tuple(
            lower - pml * ds
            for lower, pml, ds in zip(core_lower, fine_pml_cells, fine_spacing)
        )

        if any(
            cells % count != 0
            for cells, count in zip(fine_core_shape, root_tile_counts)
        ):
            raise ValueError(
                "FMR patch shapes must divide the root device topology exactly."
            )
        default_tile_shape = tuple(
            cells // count for cells, count in zip(fine_core_shape, root_tile_counts)
        )
        tile_shape = _tile_shape(
            raw_patch.get("tile_shape", default_tile_shape),
            fine_core_shape,
            f"patch {patch_index} tile_shape",
        )
        tile_counts = tuple(
            cells // width for cells, width in zip(fine_core_shape, tile_shape)
        )
        if tile_counts != root_tile_counts:
            raise ValueError(
                "FMR patch tile topology must match the root device topology."
            )

        patches.append(FMRPatch(
            index=patch_index,
            depth=patch_index,
            parent=parent_index,
            refinement_ratio=ratio,
            parent_start=parent_start,
            parent_stop=parent_stop,
            shape=fine_core_shape,
            spacing=fine_spacing,
            lower=core_lower,
            upper=core_upper,
            tile_shape=tile_shape,
            field_mesh=root_field_mesh,
            pml_cells=pml_cells,
            pml_order=pml_order,
            pml_target_reflection=pml_target_reflection,
            fine_solver=_solver_patch(
                fine_solver_shape,
                fine_spacing,
                fine_solver_lower,
                fine_pml_cells,
                tile_counts,
                root_field_mesh,
            ),
            coarse_solver=_solver_patch(
                coarse_solver_shape,
                parent.spacing,
                coarse_solver_lower,
                coarse_pml_cells,
                tile_counts,
                root_field_mesh,
            ),
        ))

    return tuple(patches)
