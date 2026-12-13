"""Run a deterministic three-level FMR particle/current smoke test."""

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import toml


jax.config.update("jax_enable_x64", True)


DEMO_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = DEMO_DIR.parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from PyPIC3D.initialization import initialize_simulation


CONFIG_PATH = DEMO_DIR / "fmr_particles.toml"


def run_demo(number_of_steps=None):
    """Advance the hierarchy and report level ownership and current norms."""

    config = toml.load(CONFIG_PATH)
    config["simulation_parameters"]["output_dir"] = str(DEMO_DIR)
    (
        evolve_loop,
        particles,
        fields,
        static_parameters,
        dynamic_parameters,
        _plotting_parameters,
        _plasma_parameters,
        species_config,
    ) = initialize_simulation(config)

    def advance_one_step(particles_now, fields_now):
        return evolve_loop(
            particles_now,
            species_config,
            fields_now,
            static_parameters,
            dynamic_parameters,
        )

    advance_one_step = jax.jit(advance_one_step)
    if number_of_steps is None:
        number_of_steps = int(static_parameters.Nt)

    for step in range(number_of_steps):
        particles, fields = advance_one_step(particles, fields)
        jax.block_until_ready((particles, fields))

        counts = [int(jnp.sum(level.active)) for level in particles]
        current_norms = [
            float(jnp.sqrt(sum(jnp.sum(component**2) for component in level)))
            for level in fields[2]
        ]
        print(f"step {step + 1}: particles={counts}, current_l2={current_norms}")

    return particles, fields


if __name__ == "__main__":
    run_demo()
