"""Run a small z-invariant x-y plane wave on the static FMR hierarchy."""

import argparse
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import toml
from tqdm import tqdm


DEMO_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = DEMO_DIR.parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from PyPIC3D.diagnostics.async_writer import (
    create_async_fmr_openpmd_field_writer,
    enqueue_fmr_openpmd_field_output,
)
from PyPIC3D.initialization import initialize_simulation
from PyPIC3D.solvers.yee.fmr import (
    B_FIELD_LOCATIONS,
    E_FIELD_LOCATIONS,
    initialize_fmr_fields_from_root,
)
from PyPIC3D.solvers.yee.fmr.grids import component_tiled_coordinates


CONFIG_PATH = DEMO_DIR / "fmr_linear_wave_2d.toml"


def component_coordinates(grids, locations):
    """Return broadcastable coordinates for one live Yee component grid."""

    return component_tiled_coordinates(grids, locations)


def linear_wave_fields(grids, wave_speed):
    """Evaluate Ez and its transverse B field on the staggered Yee grids."""

    kx = 2.0 * jnp.pi
    ky = 2.0 * jnp.pi
    omega = wave_speed * jnp.sqrt(kx**2 + ky**2)

    E = []
    for amplitude, locations in zip((0.0, 0.0, 1.0), E_FIELD_LOCATIONS):
        x, y, z = component_coordinates(grids, locations)
        phase = kx * x + ky * y + 0.0 * z
        E.append(amplitude * jnp.cos(phase))

    B = []
    magnetic_amplitudes = (ky / omega, -kx / omega, 0.0)
    for amplitude, locations in zip(magnetic_amplitudes, B_FIELD_LOCATIONS):
        x, y, z = component_coordinates(grids, locations)
        phase = kx * x + ky * y + 0.0 * z
        B.append(amplitude * jnp.cos(phase))

    return tuple(E), tuple(B)


def initialize_linear_wave(fields, static_parameters, dynamic_parameters):
    """Seed the root wave, then construct the nested correction pairs."""

    E_root = fields[0][0]
    B_root = fields[1][0]
    J_root = fields[2][0]
    g = int(static_parameters.guard_cells)
    active = slice(g, -g)
    exact_E, exact_B = linear_wave_fields(dynamic_parameters.grids, dynamic_parameters.C)

    E_root = tuple(
        component.at[:, :, :, active, active, active].set(
            exact[:, :, :, active, active, active]
        )
        for component, exact in zip(E_root, exact_E)
    )
    B_root = tuple(
        component.at[:, :, :, active, active, active].set(
            exact[:, :, :, active, active, active]
        )
        for component, exact in zip(B_root, exact_B)
    )
    E, B, J, fmr_state = initialize_fmr_fields_from_root(
        E_root,
        B_root,
        J_root,
        static_parameters,
        dynamic_parameters,
    )
    return (E, B, J, *fields[3:6], fmr_state, fields[7])


def run_demo(output_dir=None, number_of_steps=None, config_path=CONFIG_PATH):
    """Initialize, evolve, and write the complete openPMD FMR series."""

    config = toml.load(config_path)
    config["simulation_parameters"]["output_dir"] = str(DEMO_DIR)

    (
        evolve_loop,
        particles,
        fields,
        static_parameters,
        dynamic_parameters,
        plotting_parameters,
        _plasma_parameters,
        species_config,
    ) = initialize_simulation(config)
    fields = initialize_linear_wave(fields, static_parameters, dynamic_parameters)

    def advance_one_step(particles_now, fields_now):
        return evolve_loop(
            particles_now,
            species_config,
            fields_now,
            static_parameters,
            dynamic_parameters,
        )

    advance_one_step_jit = jax.jit(advance_one_step)
    output_dir = DEMO_DIR / "data" if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    field_writer = create_async_fmr_openpmd_field_writer(
        static_parameters,
        dynamic_parameters,
        str(output_dir),
        queue_size=int(plotting_parameters["openpmd_field_queue_size"]),
    )

    loop_error = None
    try:
        plotting_interval = int(plotting_parameters["plotting_interval"])
        if number_of_steps is None:
            number_of_steps = int(static_parameters.Nt)
        number_of_steps = min(int(number_of_steps), int(static_parameters.Nt))
        for timestep in tqdm(range(number_of_steps), desc="FMR linear wave"):
            if timestep % plotting_interval == 0:
                plot_num = timestep // plotting_interval
                E_patches, B_patches, J_patches = fields[:3]
                enqueue_fmr_openpmd_field_output(
                    field_writer,
                    {"E": E_patches, "B": B_patches, "J": J_patches},
                    dynamic_parameters,
                    plot_num,
                    timestep,
                )

            particles, fields = advance_one_step_jit(particles, fields)

        jax.block_until_ready(fields)
    except BaseException as exc:
        loop_error = exc
        raise
    finally:
        field_writer.close(raise_errors=loop_error is None)

    print(f"\nVisIt collection: {output_dir / 'fields.visit'}")
    return static_parameters, dynamic_parameters, fields


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    arguments = parser.parse_args()

    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platform_name", "cpu")
    run_demo(arguments.output_dir, arguments.steps, arguments.config)


if __name__ == "__main__":
    main()
