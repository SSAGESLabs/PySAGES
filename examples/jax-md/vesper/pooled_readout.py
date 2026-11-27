#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Free energy from the pooled physical samples of all levels of a VESPER ladder.

After a ladder run, the collective variables that the physical system of each level visited are in
the history of the method. The levels sample different laws, ``exp(-(F - (1 - alpha_k) G) / kT)``,
and the network changes from epoch to epoch, so each pair (epoch, level) is a state of its own with
the bias ``b = -(1 - alpha_k) G_epoch``. MBAR (``pysages.replicas``) pools the samples of the last
epochs with the reduced energies ``level_reduced_energies`` and weighs them to the unbiased
system. The pooled free energy of a disc around each minimum is printed next to the learned ``G``
and the exact value.

The example runs on the CPU in about two minutes.
"""

import argparse

import numpy
from jax import numpy as np
from toy import (
    KT,
    MINIMA,
    add_arguments,
    add_ladder_arguments,
    exact_free_energy,
    generate_simulation,
    ladder_method,
)

import pysages
from pysages.methods.vesper import analyze, free_energy, level_reduced_energies
from pysages.replicas import pool


def disc_free_energies(xi, weights, radius):
    """Free energy, in ``kT``, of the discs of a radius around the minima, from weighted samples."""
    out = []
    for center in MINIMA:
        inside = numpy.linalg.norm(xi - numpy.asarray(center), axis=1) < radius
        out.append(-KT * numpy.log(numpy.sum(weights[inside])))
    return numpy.asarray(out)


def exact_disc_free_energies(radius, n=201):
    """The same, from the Boltzmann weight of the potential on a grid inside each disc."""
    out = []
    for center in MINIMA:
        axis = numpy.linspace(-radius, radius, n)
        gx, gy = numpy.meshgrid(axis, axis)
        inside = gx**2 + gy**2 < radius**2
        points = numpy.stack([gx[inside] + center[0], gy[inside] + center[1]], axis=1)
        out.append(-KT * numpy.log(numpy.sum(numpy.exp(-exact_free_energy(points) / KT))))
    return numpy.asarray(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_arguments(parser, epochs=20, steps_per_epoch=250, walkers=32)
    add_ladder_arguments(parser)
    parser.add_argument("--pool-epochs", type=int, default=10, help="last epochs to pool")
    parser.add_argument("--radius", type=float, default=0.15, help="radius of the discs")
    args = parser.parse_args(argv)

    method = ladder_method(args)
    result = pysages.run(method, generate_simulation, 0, jit_compile=False)
    history = analyze(result)
    xi, params = np.asarray(history["xi"]), np.asarray(history["params"])
    n_epochs, n_levels = xi.shape[:2]
    first = max(n_epochs - args.pool_epochs, 1)  # epoch e was sampled with the fit of epoch e - 1

    # One sample set and one reduced-energy function per state (epoch, level)
    states = [(e, k) for e in range(first, n_epochs) for k in range(n_levels)]
    samples = [xi[e, k, :, 0, :] for e, k in states]

    def reduced_energy(state, points):
        e, k = states[state]
        return level_reduced_energies(result, points, params=params[e - 1])[k]

    points, weights = pool(
        samples, reduced_energy, lambda points: np.zeros(len(points)), tol=1e-6, maxiter=2000
    )
    print(
        f"pooled {len(points)} samples of {n_levels} levels over epochs {first}-{n_epochs - 1}; "
        f"effective sample size {float(weights.ess):.0f}"
    )

    pooled = disc_free_energies(numpy.asarray(points), numpy.asarray(weights.weights), args.radius)
    exact = exact_disc_free_energies(args.radius)
    g = numpy.asarray(free_energy(result, np.asarray(numpy.array(MINIMA))))
    print(f"free energy of the minima, relative to the first, [kT] (disc radius {args.radius}):")
    print("  minimum            G (learned)   pooled MBAR   exact")
    for i, center in enumerate(MINIMA):
        print(
            f"  ({center[0]:+.2f}, {center[1]:+.2f})  {g[i] - g[0]:+11.2f}  "
            f"{pooled[i] - pooled[0]:+11.2f}  {exact[i] - exact[0]:+7.2f}"
        )
    return result


if __name__ == "__main__":
    main()
