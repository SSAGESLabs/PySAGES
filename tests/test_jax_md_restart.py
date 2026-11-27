# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Restarting from a `Result` on the JAX MD backend continues the integrator state (positions,
velocities, random key) and not a fresh one, with and without jit compilation.
"""

import argparse
import os
import sys

import dill
import numpy
import pytest
from test_replicas_core import _leaves_equal, _method, generate_context

import pysages
from pysages.backends.contexts import JaxMDContextState
from pysages.backends.snapshot import Box
from pysages.replicas.core import run_replicas
from pysages.utils import ToCPU, copy

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples", "jax-md", "vesper")


def _equal(a, b):
    return _leaves_equal(a, b)


def _integrator(result):
    return result.snapshots[0].extras["context_state"].state


def _check_same(full, restarted):
    assert _equal(_integrator(full), _integrator(restarted))
    assert _equal(full.states, restarted.states)
    assert _equal(full.snapshots, restarted.snapshots)


@pytest.mark.parametrize("jit_compile", [True, False])
def test_restart_is_bitwise(jit_compile):
    full = pysages.run(_method(), generate_context, 20, jit_compile=jit_compile)
    first = pysages.run(_method(), generate_context, 10, jit_compile=jit_compile)
    second = pysages.run(first, generate_context, 10, jit_compile=jit_compile)
    _check_same(full, second)


@pytest.mark.parametrize("jit_compile", [True, False])
def test_restart_starts_at_the_stored_configuration(jit_compile):
    first = pysages.run(_method(), generate_context, 7, jit_compile=jit_compile)
    stored = _integrator(first)
    assert not numpy.array_equal(stored.position, generate_context().init_fn().state.position)
    seen = []

    def generator(**kwargs):
        return generate_context(**kwargs)

    def callback(snapshot, state, step):
        seen.append(snapshot)

    first.callbacks = [callback]
    pysages.run(first, generator, 1, jit_compile=jit_compile)
    # the snapshot given to the method update at the first step is the stored configuration
    assert numpy.array_equal(seen[0].positions, stored.position)
    assert numpy.array_equal(seen[0].vel_mass[0], stored.velocity)


def test_snapshot_fields():
    result = pysages.run(_method(), generate_context, 3)
    snapshot = result.snapshots[0]
    assert isinstance(snapshot.box, Box)
    assert numpy.array_equal(snapshot.box.H, 10.0 * numpy.eye(3))
    assert snapshot.dt == 0.01
    assert isinstance(snapshot.extras["context_state"], JaxMDContextState)
    # the snapshot is that of the live integrator state
    assert numpy.array_equal(snapshot.positions, _integrator(result).position)


def test_copies_keep_the_context_state():
    snapshot = pysages.run(_method(), generate_context, 3).snapshots[0]
    for other in (copy(snapshot), copy(snapshot, ToCPU())):
        assert isinstance(other.extras["context_state"], JaxMDContextState)
        assert _equal(other, snapshot)
    host = copy(snapshot, ToCPU())
    assert isinstance(host.positions, numpy.ndarray)
    assert isinstance(host.extras["context_state"].state.position, numpy.ndarray)


def test_restore_without_context_state():
    first = pysages.run(_method(), generate_context, 5)
    stored = _integrator(first).position
    first.snapshots = [first.snapshots[0]._replace(extras=None)]
    second = pysages.run(first, generate_context, 0)
    assert numpy.array_equal(_integrator(second).position, stored)


@pytest.mark.parametrize("jit_compile", [True, False])
def test_restart_after_pickling(jit_compile):
    full = pysages.run(_method(), generate_context, 12, jit_compile=jit_compile)
    first = pysages.run(_method(), generate_context, 6, jit_compile=jit_compile)
    back = dill.loads(dill.dumps(first))
    second = pysages.run(back, generate_context, 6, jit_compile=jit_compile)
    _check_same(full, second)


def test_replicas_restart_is_bitwise():
    args = [dict(mean=2.0, seed=1), dict(mean=-2.0, seed=2)]

    def run(steps, methods):
        return run_replicas(methods, generate_context, steps, context_args=args)

    full = run(20, [_method(), _method()])
    first = run(10, [_method(), _method()])
    second = run_replicas(first, generate_context, 10, context_args=args)
    assert second.timestep == full.timestep == 20
    assert _equal(full.states, second.states)
    for a, b in zip(full.snapshots, second.snapshots):
        assert _equal(a, b)
        assert _equal(a.extras["context_state"].state, b.extras["context_state"].state)


def test_vesper_restart_without_jit():
    sys.path.insert(0, EXAMPLES)
    try:
        import toy
    finally:
        sys.path.remove(EXAMPLES)
    parser = argparse.ArgumentParser()
    toy.add_arguments(parser, epochs=2, steps_per_epoch=20, walkers=8)
    args = parser.parse_args([])
    args.max_iters = 3

    def run(method):
        # the length of a VESPER run is set by the method: `epochs` of `steps_per_epoch` steps
        return pysages.run(method, toy.generate_simulation, 0, jit_compile=False)

    full = run(toy.build_method(args))
    args.epochs = 1
    first = run(toy.build_method(args))
    second = run(first)
    assert full.states[0].ncalls == second.states[0].ncalls == 40
    assert numpy.array_equal(second.snapshots[0].positions, full.snapshots[0].positions)
    assert _equal(_integrator(second), _integrator(full))


def test_vesper_ladder_restart_without_jit():
    sys.path.insert(0, EXAMPLES)
    try:
        import toy
    finally:
        sys.path.remove(EXAMPLES)
    parser = argparse.ArgumentParser()
    toy.add_arguments(parser, epochs=2, steps_per_epoch=10, walkers=8)
    toy.add_ladder_arguments(parser)
    args = parser.parse_args(["--levels", "2"])
    args.max_iters = 2

    def run(method):
        return pysages.run(method, toy.generate_simulation, 0, jit_compile=False)

    method = toy.ladder_method(args)
    full = run(method)
    args.epochs = 1
    restarted = toy.ladder_method(args)
    second = run(run(restarted))
    assert [s.ncalls for s in full.states] == [s.ncalls for s in second.states] == [20, 20]
    for a, b in zip(full.snapshots, second.snapshots):
        assert numpy.array_equal(a.positions, b.positions)
        assert _equal(a.extras["context_state"].state, b.extras["context_state"].state)
    assert _equal(method._replicas_exchange_state, restarted._replicas_exchange_state)
