#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
A ladder of VESPER replicas with exchanges, on the Mueller-Brown surface.

``K`` replicas of one overdamped particle share one network. Level ``k`` has ``alpha_k``: the
physical particle feels the bias ``-(1 - alpha_k) G`` and the auxiliary walkers of the level
``+alpha_k G``. At the end of every epoch the network is fit on the data of all replicas and the
configurations of neighboring levels are exchanged with a Metropolis criterion.

The example runs on the CPU in about two minutes. It prints the fraction of accepted exchanges of
each pair of neighbors and the learned free energy at the minima. The replicas run in lockstep in
this process; with ``mpi4py`` the same script can distribute them over ranks, see ``--mpi``.
"""

import argparse

import numpy
from jax import numpy as np
from toy import (
    MINIMA,
    add_arguments,
    add_ladder_arguments,
    generate_simulation,
    ladder_alphas,
    ladder_method,
    print_minima,
)

import pysages
from pysages.methods.vesper import analyze, free_energy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_arguments(parser, epochs=20, steps_per_epoch=250, walkers=32)
    add_ladder_arguments(parser)
    parser.add_argument("--mpi", action="store_true", help="distribute the replicas over MPI ranks")
    args = parser.parse_args(argv)

    comm = None
    if args.mpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    method = ladder_method(args)
    result = pysages.run(method, generate_simulation, 0, comm=comm, jit_compile=False)
    if comm is not None and comm.Get_rank() != 0:
        return result

    print("alpha per level:", numpy.round(ladder_alphas(args), 3).tolist())
    state = method.exchange_state
    rate = state.accepted / numpy.maximum(state.attempted, 1)
    for i, (accepted, attempted) in enumerate(zip(state.accepted, state.attempted)):
        print(f"exchange levels {i}-{i + 1}: {accepted}/{attempted} accepted ({rate[i]:.2f})")
    loss = numpy.asarray(analyze(result)["loss"]).reshape(-1)
    print(f"loss per epoch (every 5th): {numpy.round(loss[::5], 4).tolist()}")
    print_minima("learned", free_energy(result, np.asarray(numpy.array(MINIMA))))
    return result


if __name__ == "__main__":
    main()
