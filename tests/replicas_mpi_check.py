# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Checks that replicas distributed over MPI ranks reproduce the single process result.

Run with ``mpirun -n <ranks> python replicas_mpi_check.py``. Four replicas with bias exchange are
run with and without a communicator, on the fake context and on the jax-md backend, and the states,
snapshots and exchange state must be bitwise equal. At least one accepted exchange must have crossed
ranks. The exit code is nonzero on failure.
"""

import sys

import jax
import numpy
from mpi4py import MPI
from replicas_fakes import FakeContext, FakeMethod, generate_fake
from test_replicas_core import _method, generate_context

from pysages.replicas import core
from pysages.replicas.core import run_replicas
from pysages.replicas.exchange import BiasExchange

K, STEPS, INTERVAL = 4, 40, 2
COMM = MPI.COMM_WORLD


def _exchange():
    return BiasExchange(lambda k, x: 0.5 * 2.0 * (x - 0.5 * k) ** 2, 1.0, INTERVAL, seed=5)


def _equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(numpy.array_equal(x, y) for x, y in zip(la, lb))


def _positions(snapshot):
    return numpy.asarray(snapshot.positions), numpy.asarray(getattr(snapshot, "counter", 0))


def _same(a, b, label):
    assert a.timestep == b.timestep, label
    assert _equal(a.states, b.states), f"{label}: states differ"
    assert _equal(a.exchange_state, b.exchange_state), f"{label}: exchange state differs"
    for k, (x, y) in enumerate(zip(a.snapshots, b.snapshots)):
        assert _equal(_positions(x), _positions(y)), f"{label}: snapshot {k} differs"


def _crossing_accepted(exchange_state):
    blocks = numpy.array_split(numpy.arange(K), COMM.Get_size())
    owner = {int(k): r for r, block in enumerate(blocks) for k in block}
    return sum(int(exchange_state.accepted[i]) for i in range(K - 1) if owner[i] != owner[i + 1])


def _fake_args():
    return [dict(mean=0.5 * k, seed=k + 1, x0=2.0 - k) for k in range(K)]


def _run_fake(steps, previous=None, **kw):
    methods = [FakeMethod()] * K if previous is None else previous
    return run_replicas(
        methods, generate_fake, steps, exchange=_exchange(), context_args=_fake_args(), **kw
    )


def _run_jax_md(**kw):
    args = [dict(mean=0.5 * k, seed=k + 1) for k in range(K)]
    methods = [_method() for _ in range(K)]
    return run_replicas(
        methods, generate_context, STEPS, exchange=_exchange(), context_args=args, **kw
    )


def _check_gather_and_pair_swap():
    """Per-replica payloads move between replicas, across ranks or not, and values gather."""
    from types import SimpleNamespace

    from pysages.replicas.mpi import MPIReplicaSet

    blocks = numpy.array_split(numpy.arange(K), COMM.Get_size())
    mine = [int(k) for k in blocks[COMM.Get_rank()]]

    def payload(k):
        return {"a": jax.numpy.full((2,), float(k)), "n": numpy.arange(3) + 10 * k, "tag": k}

    contexts = [SimpleNamespace(payload=payload(k)) for k in mine]
    replicas = MPIReplicaSet(contexts, COMM, mine, K)
    assert replicas.gather([10 * k for k in mine]) == [10 * k for k in range(K)]
    local = dict(zip(mine, contexts))

    def get(k):
        return local[k].payload

    def put(k, own, other):
        assert own is local[k].payload
        local[k].payload = other

    for i, j in [(0, 1), (1, 2), (2, 3), (0, 3)]:
        replicas.pair_swap(i, j, get, put)
        for k, partner in ((i, j), (j, i)):
            if k in local:
                assert isinstance(local[k].payload["a"], jax.Array), "payloads become jax arrays"
                assert local[k].payload["tag"] == partner
        replicas.pair_swap(i, j, get, put)  # swapping back restores the original payloads
        for k in mine:
            assert local[k].payload["tag"] == k
            assert numpy.array_equal(local[k].payload["n"], payload(k)["n"])
    # one real exchange: replica 0 and K - 1 trade payloads
    replicas.pair_swap(0, K - 1, get, put)
    for k in mine:
        expected = payload({0: K - 1, K - 1: 0}.get(k, k))
        assert numpy.array_equal(numpy.asarray(local[k].payload["a"]), expected["a"])
        assert numpy.array_equal(local[k].payload["n"], expected["n"])
        assert local[k].payload["tag"] == expected["tag"]


def main():
    _check_gather_and_pair_swap()
    original = core.SamplingContext
    core.SamplingContext = FakeContext
    local = _run_fake(STEPS)
    mpi = _run_fake(STEPS, comm=COMM)
    _same(local, mpi, "fake")
    assert _crossing_accepted(mpi.exchange_state) > 0, "no accepted exchange crossed ranks"
    # restart, with each rank restoring its own block
    half = _run_fake(STEPS // 2, comm=COMM)
    resumed = run_replicas(
        half,
        generate_fake,
        STEPS // 2,
        exchange=_exchange(),
        context_args=_fake_args(),
        comm=COMM,
    )
    _same(local, resumed, "fake restart")

    core.SamplingContext = original
    local = _run_jax_md()
    mpi = _run_jax_md(comm=COMM)
    _same(local, mpi, "jax-md")
    assert _crossing_accepted(mpi.exchange_state) > 0, "no accepted exchange crossed ranks (jax-md)"
    if COMM.Get_rank() == 0:
        print(f"ok on {COMM.Get_size()} ranks")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        COMM.Abort(1)
