"""Configuration parsing and validation for the FMR patch tree."""

from numbers import Integral

from PyPIC3D.boundary_conditions.ghost_cells import make_field_mesh

from .types import FMRPatch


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
    unsupported_options = sorted(set(raw_fmr) - {"enabled", "patches"})
    if unsupported_options:
        names = ", ".join(unsupported_options)
        raise NotImplementedError(f"Unsupported FMR option(s): {names}.")


def validate_fmr_configuration(config, static_config, plotting_parameters):
    """Reject runtime combinations outside the first field-only FMR scope."""

    raw_fmr = config.get("fmr")
    enabled = _fmr_enabled(config)
    if raw_fmr:
        _validate_fmr_options(raw_fmr)
    if not enabled:
        return

    if static_config["solver"] != "electrodynamic_yee":
        raise NotImplementedError("FMR currently supports only solver='electrodynamic_yee'.")
    if config.get("pml"):
        raise NotImplementedError("PML is not supported with FMR yet.")
    if config.get("supergaussian"):
        raise NotImplementedError("The supergaussian absorber is not supported with FMR yet.")
    if any(key.startswith("particle") for key in config):
        raise NotImplementedError("Particle species cannot be coupled to FMR fields yet.")
    if any(key.startswith("field") for key in config):
        raise NotImplementedError("External or loaded fields cannot populate FMR patches yet.")
    if any(key.startswith("previous_field") for key in config):
        raise NotImplementedError("Previous-field restart cannot populate FMR patches yet.")

    unsupported_diagnostics = (
        "dump_fields",
        "plotvelocities",
        "plotchargedensity",
    )
    enabled_diagnostics = [name for name in unsupported_diagnostics if plotting_parameters.get(name, False)]
    if enabled_diagnostics:
        names = ", ".join(enabled_diagnostics)
        raise NotImplementedError(f"FMR field diagnostics are not patch-aware yet: {names}.")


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


def _siblings_are_separated(first, second):
    return any(
        first_stop < second_start or second_stop < first_start
        for first_start, first_stop, second_start, second_stop in zip(
            first.parent_start,
            first.parent_stop,
            second.parent_start,
            second.parent_stop,
        )
    )


def load_fmr_patches(config, dynamic_config, root_tile_shape):
    """Parse the implicit root and ordered parent-linked refinement patches."""

    raw_fmr = config.get("fmr")
    enabled = _fmr_enabled(config)
    if raw_fmr:
        _validate_fmr_options(raw_fmr)
    if not enabled:
        return ()
    raw_patches = raw_fmr.get("patches", ())
    if not raw_patches:
        raise ValueError("Field-only FMR requires at least one [[fmr.patches]] entry.")

    root_shape = tuple(int(dynamic_config[name]) for name in ("Nx", "Ny", "Nz"))
    root_tile_shape = tuple(int(width) for width in root_tile_shape)

    spacing = tuple(float(dynamic_config[name]) for name in ("dx", "dy", "dz"))
    lower = tuple(float(dynamic_config[f"{axis}_min"]) for axis in ("x", "y", "z"))
    upper = tuple(float(dynamic_config[f"{axis}_max"]) for axis in ("x", "y", "z"))

    root_tile_shape = _tile_shape(root_tile_shape, root_shape, "root tile_shape")
    root_patch = FMRPatch(
        index=0,
        depth=0,
        parent=-1,
        refinement_ratio=1,
        parent_start=(0, 0, 0),
        parent_stop=root_shape,
        shape=root_shape,
        spacing=spacing,
        lower=lower,
        upper=upper,
        tile_shape=root_tile_shape,
        field_mesh=_patch_mesh(root_shape, root_tile_shape),
    )
    patches = [root_patch]

    for index, raw_patch in enumerate(raw_patches, start=1):
        patch_keys = {
            "parent",
            "refinement_ratio",
            "coarse_start",
            "coarse_stop",
            "tile_shape",
        }
        unsupported_options = sorted(set(raw_patch) - patch_keys)
        if unsupported_options:
            names = ", ".join(unsupported_options)
            raise NotImplementedError(f"Unsupported FMR patch option(s): {names}.")

        parent = raw_patch.get("parent", -1)
        if isinstance(parent, bool) or not isinstance(parent, Integral):
            raise ValueError("FMR patch parent must be an earlier integer patch index.")
        parent = int(parent)
        if not 0 <= parent < index:
            raise ValueError("FMR patch parent must be an earlier integer patch index.")
        parent_patch = patches[parent]

        refinement_ratio = raw_patch.get("refinement_ratio")
        if isinstance(refinement_ratio, bool) or not isinstance(refinement_ratio, Integral):
            raise ValueError("The field-only FMR implementation requires refinement_ratio = 2.")
        refinement_ratio = int(refinement_ratio)
        if refinement_ratio != 2:
            raise ValueError("The field-only FMR implementation requires refinement_ratio = 2.")

        parent_start = _three_ints(raw_patch.get("coarse_start"), "coarse_start")
        parent_stop = _three_ints(raw_patch.get("coarse_stop"), "coarse_stop")
        for start, stop, cells in zip(parent_start, parent_stop, parent_patch.shape):
            if not 0 <= start < stop <= cells:
                raise ValueError(
                    "FMR bounds must satisfy 0 <= coarse_start < coarse_stop <= parent shape."
                )
            if start == 0 or stop == cells:
                raise ValueError("Every FMR patch must be strictly interior to its parent patch.")
            if stop - start < 3:
                raise ValueError(
                    "The fixed fourth-order FMR transfer requires every patch "
                    "to span at least three parent cells along every axis."
                )

        shape = tuple(
            refinement_ratio * (stop - start)
            for start, stop in zip(parent_start, parent_stop)
        )
        patch_lower = tuple(
            parent_lower + start * parent_spacing
            for parent_lower, start, parent_spacing in zip(
                parent_patch.lower,
                parent_start,
                parent_patch.spacing,
            )
        )
        patch_upper = tuple(
            parent_lower + stop * parent_spacing
            for parent_lower, stop, parent_spacing in zip(
                parent_patch.lower,
                parent_stop,
                parent_patch.spacing,
            )
        )
        patch_spacing = tuple(value / refinement_ratio for value in parent_patch.spacing)
        tile_shape = _tile_shape(
            raw_patch.get("tile_shape", shape),
            shape,
            f"patch {index} tile_shape",
        )

        patch = FMRPatch(
            index=index,
            depth=parent_patch.depth + 1,
            parent=parent,
            refinement_ratio=refinement_ratio,
            parent_start=parent_start,
            parent_stop=parent_stop,
            shape=shape,
            spacing=patch_spacing,
            lower=patch_lower,
            upper=patch_upper,
            tile_shape=tile_shape,
            field_mesh=_patch_mesh(shape, tile_shape),
        )
        for sibling in patches[1:]:
            if sibling.parent == parent and not _siblings_are_separated(sibling, patch):
                raise ValueError("FMR sibling patches must be disjoint and non-touching.")
        patches.append(patch)

    return tuple(patches)
