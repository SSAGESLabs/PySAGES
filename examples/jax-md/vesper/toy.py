# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Shared pieces of the VESPER examples: one overdamped particle on the Mueller-Brown surface.

The surface is scaled so that its barriers are of a few ``kT``. The collective variables are the
``x`` and ``y`` coordinates of the particle, so the free energy that VESPER learns is the potential
itself and can be compared with it.
"""

import jax
import numpy
from jax import numpy as np
from jax import random
from jax_md import dataclasses

import pysages
from pysages.backends.contexts import JaxMDContext, JaxMDContextState
from pysages.colvars import Component
from pysages.methods import CVRestraints
from pysages.methods.vesper import VESPER, AuxiliaryWalkers, Exchange, Training

KT = 1.0
LOWER, UPPER = (-1.5, -0.5), (1.0, 2.0)

CENTERS = np.array([[1.0, 0.0], [0.0, 0.5], [-0.5, 1.5], [-1.0, 1.0]])
AMPLITUDES = np.array([-20.0, -10.0, -17.0, 1.5])
QUADRATIC = np.array([[-1.0, 0.0, -10.0], [-1.0, 0.0, -10.0], [-6.5, 11.0, -6.5], [0.7, 0.6, 0.7]])
MINIMA = ((-0.558, 1.442), (0.623, 0.028), (-0.050, 0.467))


def potential(position):
    """Mueller-Brown energy, in units of ``kT``, of a point ``(x, y)``."""
    dx, dy = (position[..., i, None] - CENTERS[:, i] for i in (0, 1))
    exponent = QUADRATIC[:, 0] * dx * dx + QUADRATIC[:, 1] * dx * dy + QUADRATIC[:, 2] * dy * dy
    return np.sum(AMPLITUDES * np.exp(exponent), axis=-1)


force = jax.grad(lambda position: -potential(position).sum())


@dataclasses.dataclass
class BrownianState:
    position: np.ndarray
    velocity: np.ndarray
    force: np.ndarray
    mass: np.ndarray
    rng: np.ndarray


def generate_simulation(timestep=1e-3, friction=1.0, seed=0, replica_num=0, **_):
    """
    Context generator for PySAGES. The step reads ``state.force``, which includes the bias that
    the backend adds after each step, and then stores the force of the potential alone. The
    replicas of a ladder get ``replica_num`` and start from different random streams.

    VESPER runs on JAX MD with ``jit_compile=False`` (its step counter lives on the host), so the
    backend does not compile the simulation step; the step is compiled here instead.
    """

    def init_fn(**_):
        position = np.array([[-0.558, 1.442]])
        key = random.PRNGKey(seed + replica_num)
        state = BrownianState(position, np.zeros_like(position), force(position), np.ones(1), key)
        return JaxMDContextState(state, None)

    def step_fn(context_state):
        s = context_state.state
        key, subkey = random.split(s.rng)
        noise = random.normal(subkey, s.position.shape)
        position = s.position + timestep * s.force / friction
        position = position + np.sqrt(2 * KT * timestep / friction) * noise
        state = dataclasses.replace(s, position=position, force=force(position), rng=key)
        return context_state._replace(state=state)

    return JaxMDContext(init_fn, jax.jit(step_fn), np.eye(2) * 10.0, timestep)


def build_method(args, alphas=(0.5,), exchange=None):
    """A VESPER method for the surface; ``alphas`` has one level per replica."""
    cvs = [Component([0], 0), Component([0], 1)]
    grid = pysages.Grid(lower=LOWER, upper=UPPER, shape=(32, 32))
    walls = CVRestraints(np.array(LOWER), np.array(UPPER), np.full(2, 100.0), np.full(2, 100.0))
    walkers = AuxiliaryWalkers(n=args.walkers, friction=1.0, timestep=2e-3, restraints=walls)
    training = Training(learning_rate=args.learning_rate, max_iters=args.max_iters)
    return VESPER(
        cvs,
        grid,
        topology=(32, 32),
        kT=KT,
        alphas=list(alphas),
        restraints=walls,
        steps_per_epoch=args.steps_per_epoch,
        epochs=args.epochs,
        walkers=walkers,
        training=training,
        exchange=exchange,
        seed=args.seed,
    )


def exact_free_energy(points):
    """The potential (the exact free energy of the collective variables) at ``points``."""
    return numpy.asarray(potential(np.asarray(points)))


def add_arguments(parser, epochs=40, steps_per_epoch=250, walkers=64):
    """Options shared by the examples."""
    parser.add_argument("--epochs", type=int, default=epochs, help="number of epochs")
    parser.add_argument(
        "--steps-per-epoch", type=int, default=steps_per_epoch, help="steps per epoch"
    )
    parser.add_argument("--walkers", type=int, default=walkers, help="auxiliary walkers")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="learning rate")
    parser.add_argument("--max-iters", type=int, default=50, help="fit iterations per epoch")
    parser.add_argument("--seed", type=int, default=0, help="seed of the network and the method")


def print_minima(label, learned):
    """Prints a learned free energy at the minima next to the exact one, relative to the first."""
    exact = exact_free_energy(numpy.array(MINIMA))
    learned = numpy.asarray(learned)
    print(f"free energy at the minima, relative to the first ({label}, exact) [kT]:")
    for point, g, u in zip(MINIMA, learned - learned[0], exact - exact[0]):
        print(f"  ({point[0]:+.2f}, {point[1]:+.2f})  {g:+7.2f}  {u:+7.2f}")


def add_ladder_arguments(parser):
    """Options of the ladder examples."""
    parser.add_argument("--levels", type=int, default=3, help="number of replicas (levels)")
    parser.add_argument(
        "--max-alpha-ratio", type=float, default=6.0, help="ratio of the first to the last alpha^-1"
    )


def ladder_alphas(args):
    """alpha_k = 1 / gamma_k with gamma geometric from 1 to ``--max-alpha-ratio``.

    The first level has alpha = 1: its physical system feels no bias and its auxiliary walkers feel
    all of it. The last level has the strongest bias on the physical system.
    """
    return [float(a) for a in 1.0 / numpy.geomspace(1.0, args.max_alpha_ratio, args.levels)]


def ladder_method(args):
    """A ladder with exchanges between neighboring levels at the end of every epoch."""
    return build_method(args, ladder_alphas(args), Exchange(interval=1))
