#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Single-replica VESPER on the Mueller-Brown surface.

One overdamped particle moves in 2D under the Mueller-Brown potential (scaled so that the
barriers are of a few ``kT``). The collective variables are its ``x`` and ``y`` coordinates, so
the free-energy surface that VESPER learns is the potential itself and can be compared with it.

The example runs on the CPU in about a minute. It prints the loss of the fit every few epochs and
the learned free energy at the minima, and it saves a figure only with ``--plot``. The default
run is short, a demonstration of the workflow rather than a converged estimate. Increase
``--epochs`` to improve the learned values.
"""

import argparse

import numpy
from jax import numpy as np
from toy import (
    LOWER,
    MINIMA,
    UPPER,
    add_arguments,
    build_method,
    exact_free_energy,
    generate_simulation,
    print_minima,
)

import pysages
from pysages.methods.vesper import analyze, free_energy


def plot(result, history, filename):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gx, gy = numpy.meshgrid(
        numpy.linspace(LOWER[0], UPPER[0], 80), numpy.linspace(LOWER[1], UPPER[1], 80)
    )
    points = numpy.stack([gx.ravel(), gy.ravel()], axis=1)
    learned = numpy.asarray(free_energy(result, points)).reshape(gx.shape)
    exact = exact_free_energy(points).reshape(gx.shape)
    learned = learned - learned.min()
    exact = exact - exact.min()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, values, title in zip(axes, (exact, learned), ("Potential", "Learned")):
        image = ax.contourf(gx, gy, values, levels=numpy.linspace(0, 20, 21), extend="max")
        ax.set(title=title, xlabel="x")
    axes[0].set_ylabel("y")
    xi = numpy.asarray(history["xi"]).reshape(-1, 2)
    axes[1].plot(xi[:, 0], xi[:, 1], ".", ms=1, color="white", alpha=0.5)
    fig.colorbar(image, ax=axes, label="kT")
    fig.savefig(filename, dpi=150)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_arguments(parser)
    parser.add_argument("--plot", metavar="FILE", help="save a figure of the learned surface")
    args = parser.parse_args(argv)

    method = build_method(args)
    # VESPER keeps its step counter on the host, so the JAX MD step must not be compiled.
    result = pysages.run(method, generate_simulation, 0, jit_compile=False)
    history = analyze(result)

    loss = numpy.asarray(history["loss"]).reshape(-1)
    print(f"loss per epoch (every 5th): {numpy.round(loss[::5], 4).tolist()}")

    # The network G is the estimate of the free energy, up to a constant.
    print_minima("learned", free_energy(result, np.asarray(numpy.array(MINIMA))))

    if args.plot:
        plot(result, history, args.plot)
    return result


if __name__ == "__main__":
    main()
