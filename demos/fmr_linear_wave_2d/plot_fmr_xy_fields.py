#!/usr/bin/env python3
"""Animate cell-centered x-y cuts through the saved FMR electric and magnetic fields."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pypic3d-fmr-midplane-matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import openpmd_api as io
from tqdm import tqdm


DEMO_DIR = Path(__file__).resolve().parent
COMPONENTS = (
    ("E", "x", r"$E_x$"),
    ("E", "y", r"$E_y$"),
    ("E", "z", r"$E_z$"),
    ("B", "x", r"$B_x$"),
    ("B", "y", r"$B_y$"),
    ("B", "z", r"$B_z$"),
)
BOUNDARY_COLORS = ("black", "darkorange", "limegreen", "magenta", "cyan")


@dataclass
class PatchSeries:
    """One parent-linked FMR patch and its openPMD series."""

    helper_path: Path
    series: object
    level: int
    patch: int
    parent_patch: int
    refinement_ratio: int
    origin: np.ndarray
    spacing: np.ndarray
    shape: tuple[int, int, int]
    axis_labels: tuple[str, str, str]
    iteration_keys: tuple[int, ...]

    @property
    def upper(self):
        return self.origin + np.asarray(self.shape) * self.spacing

    def close(self):
        self.series.close()


def _attribute(iteration, name):
    """Read one required FMR iteration attribute."""

    if name not in iteration.attributes:
        raise ValueError(f"Iteration is missing required FMR attribute {name!r}.")
    return iteration.get_attribute(name)


def _series_pattern(helper_path):
    """Resolve the file pattern stored in a PyPIC3D .pmd helper."""

    lines = [line.strip() for line in helper_path.read_text().splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f"Expected one openPMD pattern in {helper_path}.")
    return helper_path.parent / lines[0]


def open_patch_series(data_dir):
    """Discover the saved patches and order them using FMR metadata."""

    helper_paths = sorted(Path(data_dir).glob("fields_level_*.pmd"))
    if not helper_paths:
        raise FileNotFoundError(f"No fields_level_*.pmd series found in {data_dir}.")

    patches = []
    try:
        for helper_path in helper_paths:
            series = io.Series(str(_series_pattern(helper_path)), io.Access.read_only)
            iteration_keys = tuple(int(key) for key in series.iterations)
            if not iteration_keys:
                series.close()
                raise ValueError(f"Series {helper_path} contains no iterations.")

            iteration = series.iterations[iteration_keys[0]]
            for record_name in ("E", "B"):
                if record_name not in iteration.meshes:
                    raise ValueError(f"Series {helper_path} has no {record_name} mesh.")
                if any(component not in iteration.meshes[record_name] for component in "xyz"):
                    raise ValueError(
                        f"Series {helper_path} does not contain all {record_name} components."
                    )

            mesh = iteration.meshes["E"]
            axis_labels = tuple(str(label) for label in mesh.axis_labels)
            if set(axis_labels) != {"x", "y", "z"} or len(axis_labels) != 3:
                raise ValueError(
                    f"Series {helper_path} must use three Cartesian x, y, z axes."
                )

            shape = tuple(int(width) for width in mesh["x"].shape)
            patches.append(
                PatchSeries(
                    helper_path=helper_path,
                    series=series,
                    level=int(_attribute(iteration, "fmrLevel")),
                    patch=int(_attribute(iteration, "fmrPatch")),
                    parent_patch=int(_attribute(iteration, "fmrParent")),
                    refinement_ratio=int(_attribute(iteration, "refinementRatio")),
                    origin=np.asarray(mesh.grid_global_offset, dtype=float),
                    spacing=np.asarray(mesh.grid_spacing, dtype=float),
                    shape=shape,
                    axis_labels=axis_labels,
                    iteration_keys=iteration_keys,
                )
            )
    except BaseException:
        for patch in patches:
            patch.close()
        raise

    patches.sort(key=lambda patch: (patch.level, patch.patch))
    validate_patch_topology(patches)
    return patches


def validate_patch_topology(patches):
    """Check parent links, refinement spacing, and physical containment."""

    roots = [patch for patch in patches if patch.parent_patch < 0]
    if len(roots) != 1 or roots[0].level != 0:
        raise ValueError("FMR output must contain exactly one level-0 root patch.")

    patches_by_id = {}
    for patch in patches:
        if patch.patch in patches_by_id:
            raise ValueError(f"Duplicate FMR patch id {patch.patch}.")
        patches_by_id[patch.patch] = patch

        for record_name in ("E", "B"):
            iteration = patch.series.iterations[patch.iteration_keys[0]]
            mesh = iteration.meshes[record_name]
            if tuple(str(label) for label in mesh.axis_labels) != patch.axis_labels:
                raise ValueError(f"{record_name} axis labels differ in {patch.helper_path}.")
            if not np.allclose(mesh.grid_global_offset, patch.origin):
                raise ValueError(f"{record_name} origin differs in {patch.helper_path}.")
            if not np.allclose(mesh.grid_spacing, patch.spacing):
                raise ValueError(f"{record_name} spacing differs in {patch.helper_path}.")
            for component in "xyz":
                if tuple(int(width) for width in mesh[component].shape) != patch.shape:
                    raise ValueError(
                        f"{record_name}/{component} shape differs in {patch.helper_path}."
                    )

    for patch in patches:
        if patch.parent_patch < 0:
            continue
        if patch.parent_patch not in patches_by_id:
            raise ValueError(
                f"Patch {patch.patch} refers to missing parent patch {patch.parent_patch}."
            )
        parent = patches_by_id[patch.parent_patch]
        if patch.level != parent.level + 1:
            raise ValueError(f"Patch {patch.patch} is not one level below its parent.")
        if patch.refinement_ratio <= 1:
            raise ValueError(f"Patch {patch.patch} has an invalid refinement ratio.")
        if not np.allclose(
            patch.spacing * patch.refinement_ratio,
            parent.spacing,
        ):
            raise ValueError(f"Patch {patch.patch} spacing disagrees with its parent.")
        if np.any(patch.origin < parent.origin) or np.any(patch.upper > parent.upper):
            raise ValueError(f"Patch {patch.patch} is not contained by its parent.")


def synchronized_iterations(patches, stride):
    """Return common iteration keys and verify their physical times."""

    common = set(patches[0].iteration_keys)
    for patch in patches[1:]:
        patch_iterations = set(patch.iteration_keys)
        if patch_iterations != common:
            missing = sorted(common - patch_iterations)
            extra = sorted(patch_iterations - common)
            raise ValueError(
                f"Patch {patch.patch} iteration keys differ from the root "
                f"(missing={missing[:5]}, extra={extra[:5]})."
            )
    iteration_keys = tuple(sorted(common))[::stride]
    if not iteration_keys:
        raise ValueError("The FMR patch series have no selected common iterations.")

    times = []
    for iteration_key in iteration_keys:
        patch_times = np.asarray(
            [patch.series.iterations[iteration_key].time for patch in patches],
            dtype=float,
        )
        if not np.allclose(patch_times, patch_times[0], rtol=1.0e-12, atol=1.0e-14):
            raise ValueError(f"FMR patch times disagree at iteration {iteration_key}.")
        times.append(float(patch_times[0]))
    return iteration_keys, np.asarray(times)


def _interpolate_axis(values, native_coordinates, target, axis):
    """Interpolate one array to a physical coordinate without extrapolation."""

    tolerance = 32.0 * np.finfo(float).eps * max(1.0, abs(float(target)))
    if target < native_coordinates[0] - tolerance or target > native_coordinates[-1] + tolerance:
        raise ValueError(
            f"Requested plane {target:.16g} is outside component support "
            f"[{native_coordinates[0]:.16g}, {native_coordinates[-1]:.16g}]."
        )

    nearest = int(np.argmin(np.abs(native_coordinates - target)))
    if abs(native_coordinates[nearest] - target) <= tolerance:
        return np.take(values, nearest, axis=axis)

    upper = int(np.searchsorted(native_coordinates, target))
    lower = upper - 1
    fraction = (target - native_coordinates[lower]) / (
        native_coordinates[upper] - native_coordinates[lower]
    )
    lower_values = np.take(values, lower, axis=axis)
    upper_values = np.take(values, upper, axis=axis)
    return (1.0 - fraction) * lower_values + fraction * upper_values


def _center_display_axis(values, position, axis):
    """Center a Yee axis while retaining only points with interpolation support."""

    if np.isclose(position, 0.0):
        lower = np.take(values, np.arange(values.shape[axis] - 1), axis=axis)
        upper = np.take(values, np.arange(1, values.shape[axis]), axis=axis)
        return 0.5 * (lower + upper)
    if np.isclose(position, 0.5):
        return np.take(values, np.arange(values.shape[axis] - 1), axis=axis)
    raise ValueError(f"Unsupported Yee position {position}; expected 0 or 0.5.")


def load_patch_planes(patch, iteration_key, plane_z):
    """Load and cell-center all six field components for one patch."""

    iteration = patch.series.iterations[iteration_key]
    pending = {}
    positions = {}
    for record_name, component, _ in COMPONENTS:
        record = iteration.meshes[record_name][component]
        pending[(record_name, component)] = record.load_chunk()
        positions[(record_name, component)] = np.asarray(record.position, dtype=float)
    patch.series.flush()

    axis_index = {label: index for index, label in enumerate(patch.axis_labels)}
    planes = {}
    for record_name, component, _ in COMPONENTS:
        values = np.array(pending[(record_name, component)], copy=True)
        position = positions[(record_name, component)]

        z_axis = axis_index["z"]
        z_coordinates = patch.origin[z_axis] + (
            np.arange(values.shape[z_axis]) + position[z_axis]
        ) * patch.spacing[z_axis]
        plane = _interpolate_axis(values, z_coordinates, plane_z, z_axis)

        remaining_labels = [label for label in patch.axis_labels if label != "z"]
        plane = np.transpose(
            plane,
            (remaining_labels.index("x"), remaining_labels.index("y")),
        )
        plane = _center_display_axis(plane, position[axis_index["x"]], axis=0)
        plane = _center_display_axis(plane, position[axis_index["y"]], axis=1)
        planes[(record_name, component)] = plane

    return planes


def patches_on_plane(patches, plane_z):
    """Select patches intersected by the requested physical z plane."""

    selected = []
    for patch in patches:
        z_axis = patch.axis_labels.index("z")
        if patch.origin[z_axis] <= plane_z <= patch.upper[z_axis]:
            selected.append(patch)
    if not selected or selected[0].level != 0:
        raise ValueError("The requested z plane does not intersect the root patch.")
    return selected


def component_limits(patches, iteration_keys, plane_z):
    """Scan selected frames for fixed symmetric component color limits."""

    maxima = {component[:2]: 0.0 for component in COMPONENTS}
    for iteration_key in tqdm(iteration_keys, desc="Scanning color limits"):
        for patch in patches:
            planes = load_patch_planes(patch, iteration_key, plane_z)
            for key, plane in planes.items():
                maxima[key] = max(maxima[key], float(np.max(np.abs(plane))))

    return {
        key: maximum if maximum > 0.0 else 1.0e-15
        for key, maximum in maxima.items()
    }


def _cell_edges(patch, axis_label, centered_width):
    axis = patch.axis_labels.index(axis_label)
    return patch.origin[axis] + np.arange(centered_width + 1) * patch.spacing[axis]


def create_animation(patches, iteration_keys, times, plane_z, limits):
    """Build the six-panel Matplotlib animation."""

    root = patches[0]
    x_axis = root.axis_labels.index("x")
    y_axis = root.axis_labels.index("y")
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    axes = axes.ravel()
    artists = {}

    initial_planes = {
        patch.patch: load_patch_planes(patch, iteration_keys[0], plane_z)
        for patch in patches
    }

    for axis, (record_name, component, label) in zip(axes, COMPONENTS):
        key = (record_name, component)
        norm = Normalize(vmin=-limits[key], vmax=limits[key])
        component_artists = []
        for patch in patches:
            plane = initial_planes[patch.patch][key]
            x_edges = _cell_edges(patch, "x", plane.shape[0])
            y_edges = _cell_edges(patch, "y", plane.shape[1])
            image = axis.pcolormesh(
                x_edges,
                y_edges,
                plane.T,
                cmap="RdBu_r",
                norm=norm,
                shading="flat",
                rasterized=True,
                zorder=patch.level,
            )
            component_artists.append(image)

            boundary = Rectangle(
                (patch.origin[x_axis], patch.origin[y_axis]),
                patch.upper[x_axis] - patch.origin[x_axis],
                patch.upper[y_axis] - patch.origin[y_axis],
                fill=False,
                color=BOUNDARY_COLORS[patch.level % len(BOUNDARY_COLORS)],
                linewidth=1.5 if patch.level else 1.0,
                linestyle="-" if patch.level < 2 else "--",
                zorder=20 + patch.level,
            )
            axis.add_patch(boundary)

        artists[key] = component_artists
        axis.set_title(label)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_xlim(root.origin[x_axis], root.upper[x_axis])
        axis.set_ylim(root.origin[y_axis], root.upper[y_axis])
        axis.set_aspect("equal")
        figure.colorbar(component_artists[-1], ax=axis, shrink=0.82)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=BOUNDARY_COLORS[patch.level % len(BOUNDARY_COLORS)],
            linewidth=1.5 if patch.level else 1.0,
            linestyle="-" if patch.level < 2 else "--",
            label=f"level {patch.level}, patch {patch.patch}",
        )
        for patch in patches
    ]
    figure.legend(handles=legend_handles, loc="outside upper right")
    title = figure.suptitle("")

    def update(frame_index):
        iteration_key = iteration_keys[frame_index]
        frame_planes = {
            patch.patch: load_patch_planes(patch, iteration_key, plane_z)
            for patch in patches
        }
        updated = []
        for record_name, component, _ in COMPONENTS:
            key = (record_name, component)
            for patch, image in zip(patches, artists[key]):
                image.set_array(frame_planes[patch.patch][key].T.ravel())
                updated.append(image)
        title.set_text(
            f"FMR x-y field cut at z = {plane_z:.6g}   "
            f"t = {times[frame_index]:.6g}   iteration = {iteration_key}"
        )
        return (*updated, title)

    animation = FuncAnimation(
        figure,
        update,
        frames=len(iteration_keys),
        interval=50,
        blit=False,
    )
    update(0)
    return figure, animation


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Animate ownership-composed x-y cuts through PyPIC3D FMR fields."
    )
    parser.add_argument("--data-dir", type=Path, default=DEMO_DIR / "data")
    parser.add_argument("--output", type=Path, default=DEMO_DIR / "fmr_xy_fields.mp4")
    parser.add_argument(
        "--plane-z",
        type=float,
        help="Physical z coordinate; defaults to the root-domain midpoint.",
    )
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--dpi", type=int, default=120)
    arguments = parser.parse_args()
    if arguments.stride < 1:
        parser.error("--stride must be at least 1")
    if arguments.fps < 1:
        parser.error("--fps must be at least 1")
    if arguments.dpi < 1:
        parser.error("--dpi must be at least 1")
    return arguments


def main():
    arguments = parse_arguments()
    all_patches = open_patch_series(arguments.data_dir)
    try:
        root = all_patches[0]
        z_axis = root.axis_labels.index("z")
        plane_z = arguments.plane_z
        if plane_z is None:
            plane_z = 0.5 * (root.origin[z_axis] + root.upper[z_axis])

        patches = patches_on_plane(all_patches, plane_z)
        iteration_keys, times = synchronized_iterations(patches, arguments.stride)
        limits = component_limits(patches, iteration_keys, plane_z)
        figure, animation = create_animation(
            patches,
            iteration_keys,
            times,
            plane_z,
            limits,
        )

        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        writer = FFMpegWriter(fps=arguments.fps, metadata={"title": "FMR xy fields"})
        animation.save(
            arguments.output,
            writer=writer,
            dpi=arguments.dpi,
            progress_callback=lambda frame, total: print(
                f"Rendering frame {frame + 1}/{total}",
                end="\r",
                flush=True,
            ),
        )
        plt.close(figure)
        print(f"\nWrote {arguments.output}")
    finally:
        for patch in all_patches:
            patch.close()


if __name__ == "__main__":
    main()
