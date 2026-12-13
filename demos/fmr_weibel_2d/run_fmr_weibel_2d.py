"""Run a deterministic thin-slab 2D3V Weibel instability with FMR."""

import argparse
import csv
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pypic3d-fmr-weibel-matplotlib")

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import toml
from tqdm import tqdm


jax.config.update("jax_enable_x64", True)


DEMO_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = DEMO_DIR.parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from PyPIC3D.diagnostics.async_writer import (
    create_async_fmr_openpmd_field_writer,
    enqueue_fmr_openpmd_field_output,
)
from PyPIC3D.initialization import initialize_simulation


CONFIG_PATH = DEMO_DIR / "fmr_weibel_2d.toml"
CSV_COLUMNS = (
    "step",
    "time",
    "omega_pe_t",
    "Bx_energy",
    "By_energy",
    "Bz_energy",
    "transverse_B_energy",
    "total_B_energy",
)


def tiled_core_to_global(component, tile_shape, guard_cells):
    """Assemble one guard-free tiled component into a global array."""

    g = int(guard_cells)
    ntx, nty, ntz = component.shape[:3]
    tx, ty, tz = (int(width) for width in tile_shape)
    core = component[:, :, :, g:g + tx, g:g + ty, g:g + tz]
    return core.transpose((0, 3, 1, 4, 2, 5)).reshape(
        (ntx * tx, nty * ty, ntz * tz)
    )


def composite_magnetic_energy(B_patches, static_parameters, dynamic_parameters):
    """Integrate B with fine-over-coarse ownership on the two-level hierarchy."""

    root, fine = static_parameters.fmr_patches
    g = int(static_parameters.guard_cells)
    root_mask = jnp.ones(root.shape, dtype=bool)
    covered = tuple(
        slice(start, stop)
        for start, stop in zip(fine.parent_start, fine.parent_stop)
    )
    root_mask = root_mask.at[covered].set(False)

    root_volume = np.prod(root.spacing)
    fine_volume = np.prod(fine.spacing)
    component_energies = []
    for root_component, fine_component in zip(B_patches[0], B_patches[1]):
        root_global = tiled_core_to_global(root_component, root.tile_shape, g)
        fine_global = tiled_core_to_global(fine_component, fine.tile_shape, g)
        integral = (
            jnp.sum(jnp.where(root_mask, root_global**2, 0.0)) * root_volume
            + jnp.sum(fine_global**2) * fine_volume
        )
        component_energies.append(0.5 * integral / dynamic_parameters.mu)

    Bx_energy, By_energy, Bz_energy = component_energies
    transverse_energy = Bx_energy + By_energy
    total_energy = transverse_energy + Bz_energy
    return jnp.stack((
        Bx_energy,
        By_energy,
        Bz_energy,
        transverse_energy,
        total_energy,
    ))


def evaluate_growth(rows):
    """Evaluate the deterministic full-run Weibel growth acceptance gates."""

    tau = np.asarray([row["omega_pe_t"] for row in rows], dtype=float)
    energy = np.asarray([row["transverse_B_energy"] for row in rows], dtype=float)
    early = (tau >= 2.0) & (tau <= 6.0)
    linear = (tau >= 8.0) & (tau <= 20.0)
    late = (tau >= 25.0) & (tau <= 40.0)
    if min(np.count_nonzero(early), np.count_nonzero(linear), np.count_nonzero(late)) < 2:
        raise RuntimeError("The run does not contain enough samples for the Weibel growth gate")

    positive = energy[energy > 0.0]
    early_energy = float(np.median(energy[early]))
    if (
        positive.size == 0
        or not np.all(np.isfinite(tau))
        or not np.all(np.isfinite(energy))
        or early_energy <= 0.0
    ):
        return {"growth_factor": 0.0, "log_slope": float("nan"), "passed": False}

    energy_floor = max(float(np.min(positive)) * 1.0e-12, np.finfo(float).tiny)
    growth_factor = float(np.max(energy[late]) / early_energy)
    log_slope = float(np.polyfit(
        tau[linear],
        np.log(np.maximum(energy[linear], energy_floor)),
        1,
    )[0])
    return {
        "growth_factor": growth_factor,
        "log_slope": log_slope,
        "passed": bool(growth_factor >= 10.0 and log_slope > 0.0),
    }


def write_growth_outputs(rows, output_dir):
    """Write the magnetic-energy history and its semilog growth plot."""

    csv_path = output_dir / "weibel_growth.csv"
    with csv_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    tau = np.asarray([row["omega_pe_t"] for row in rows])
    transverse = np.asarray([row["transverse_B_energy"] for row in rows])
    total = np.asarray([row["total_B_energy"] for row in rows])
    positive = np.concatenate((transverse[transverse > 0.0], total[total > 0.0]))
    energy_floor = max(
        float(np.min(positive)) * 1.0e-6 if positive.size else np.finfo(float).tiny,
        np.finfo(float).tiny,
    )

    figure, axis = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
    axis.semilogy(tau, np.maximum(transverse, energy_floor), label=r"$W_{B_x}+W_{B_y}$")
    axis.semilogy(tau, np.maximum(total, energy_floor), label=r"$W_B$")
    axis.set_xlabel(r"$\omega_{pe}t$")
    axis.set_ylabel("magnetic energy [J]")
    axis.set_title("Two-level FMR Weibel magnetic growth")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.savefig(output_dir / "weibel_growth.png", dpi=160)
    plt.close(figure)
    return csv_path, output_dir / "weibel_growth.png"


def run_demo(
    output_dir=None,
    number_of_steps=None,
    seed=0,
    write_fields=True,
    config_path=CONFIG_PATH,
):
    """Initialize, evolve, diagnose, and optionally write the Weibel run."""

    np.random.seed(int(seed))
    config = toml.load(config_path)
    output_root = DEMO_DIR if output_dir is None else Path(output_dir)
    data_dir = output_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    config["simulation_parameters"]["output_dir"] = str(output_root)

    (
        evolve_loop,
        particles,
        fields,
        static_parameters,
        dynamic_parameters,
        plotting_parameters,
        plasma_parameters,
        species_config,
    ) = initialize_simulation(config)

    output_interval = int(plotting_parameters["plotting_interval"])
    configured_steps = int(static_parameters.Nt)
    if number_of_steps is None:
        number_of_steps = configured_steps
    number_of_steps = min(int(number_of_steps), configured_steps)
    omega_pe = float(plasma_parameters["Theoretical Plasma Frequency"])

    def advance_steps(state, steps):
        def advance_one_step(_step, state_now):
            particles_now, fields_now = state_now
            return evolve_loop(
                particles_now,
                species_config,
                fields_now,
                static_parameters,
                dynamic_parameters,
            )

        return jax.lax.fori_loop(0, steps, advance_one_step, state)

    advance_steps = jax.jit(advance_steps)
    magnetic_energy = jax.jit(lambda B: composite_magnetic_energy(
        B,
        static_parameters,
        dynamic_parameters,
    ))

    field_writer = None
    if write_fields:
        field_writer = create_async_fmr_openpmd_field_writer(
            static_parameters,
            dynamic_parameters,
            str(data_dir),
            queue_size=int(plotting_parameters["openpmd_field_queue_size"]),
        )

    rows = []

    def record(step):
        energies = magnetic_energy(fields[1])
        energies = np.asarray(jax.device_get(energies), dtype=float)
        time = step * float(dynamic_parameters.dt)
        rows.append({
            "step": int(step),
            "time": time,
            "omega_pe_t": omega_pe * time,
            "Bx_energy": energies[0],
            "By_energy": energies[1],
            "Bz_energy": energies[2],
            "transverse_B_energy": energies[3],
            "total_B_energy": energies[4],
        })

    def enqueue_fields(output_index, step):
        if field_writer is None:
            return
        E_patches, B_patches, J_patches = fields[:3]
        enqueue_fmr_openpmd_field_output(
            field_writer,
            {"E": E_patches, "B": B_patches, "J": J_patches},
            dynamic_parameters,
            output_index,
            step,
        )

    loop_error = None
    try:
        record(0)
        enqueue_fields(0, 0)
        completed_steps = 0
        output_index = 0
        with tqdm(total=number_of_steps, desc="Two-level FMR Weibel") as progress:
            while completed_steps < number_of_steps:
                interval = min(output_interval, number_of_steps - completed_steps)
                particles, fields = advance_steps((particles, fields), interval)
                jax.block_until_ready((particles, fields))
                completed_steps += interval
                output_index += 1
                progress.update(interval)

                if bool(jax.device_get(fields[7])):
                    raise RuntimeError("FMR particle capacity overflowed during the Weibel run")
                record(completed_steps)
                enqueue_fields(output_index, completed_steps)
    except BaseException as exc:
        loop_error = exc
        raise
    finally:
        if field_writer is not None:
            field_writer.close(raise_errors=loop_error is None)

    csv_path, plot_path = write_growth_outputs(rows, data_dir)
    growth = None
    reached_growth_window = rows[-1]["omega_pe_t"] >= 40.0
    if number_of_steps == configured_steps and reached_growth_window:
        growth = evaluate_growth(rows)
        print(
            "Weibel growth gate: "
            f"factor={growth['growth_factor']:.6g}, "
            f"log-slope={growth['log_slope']:.6g}"
        )
        if not growth["passed"]:
            raise RuntimeError(
                "Weibel growth gate failed: require growth factor >= 10 and positive log-slope"
            )
    else:
        print("Shortened run: wrote diagnostics without applying the full Weibel growth gate")

    print(f"Growth history: {csv_path}")
    print(f"Growth plot: {plot_path}")
    return static_parameters, dynamic_parameters, particles, fields, rows, growth


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-fields", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    arguments = parser.parse_args()
    if arguments.steps is not None and arguments.steps < 1:
        parser.error("--steps must be positive")
    return arguments


def main():
    arguments = parse_arguments()
    run_demo(
        output_dir=arguments.output_dir,
        number_of_steps=arguments.steps,
        seed=arguments.seed,
        write_fields=not arguments.no_fields,
        config_path=arguments.config,
    )


if __name__ == "__main__":
    main()
