# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Tests of the per-step dispatch of the single-replica update.

A step must neither read device values on the host nor carry the network or the training branch
through the compiled step; the epoch boundary is detected from a host counter.

JAX's transfer guard does nothing on the CPU backend (verified: ``float``, ``.item()``,
``jax.device_get`` and ``numpy.asarray`` of a CPU array do not trip it), so the host reads are
also detected by making the array conversions of ``ArrayImpl`` raise. Both guards are active in
the checks; the transfer guard is the one that matters on a GPU.
"""

import contextlib
import copy

import jax
import numpy
import pytest
from jax._src.array import ArrayImpl

from pysages.methods.vesper import replicas
from pysages.methods.vesper import state as vesper_state

from . import golden_configs, harness

STEPS_PER_EPOCH = 25


@pytest.fixture(scope="module")
def stepper():
    cfg = copy.deepcopy(golden_configs.CONFIGS["adp"])
    assert int(cfg["steps_per_epoch"]) == STEPS_PER_EPOCH
    method = harness.build_method(replicas, cfg)
    md = harness.FakeMD(cfg["system"], cfg["md"], 0)
    snapshot = md.snapshot()
    _, init, update = method.build(snapshot, harness.FakeHelpers())
    state = init()
    # Compile every variant of the step and the epoch function before the checks.
    for _ in range(2 * STEPS_PER_EPOCH):
        state = update(snapshot, state)
    jax.block_until_ready(state.bias)
    return update, state, snapshot


@contextlib.contextmanager
def no_host_reads(monkeypatch):
    """Makes every read of a device array on the host raise."""

    def refuse(*args, **kwargs):
        raise RuntimeError("device array read on the host")

    for name in ("__array__", "item"):
        monkeypatch.setattr(ArrayImpl, name, refuse)
    monkeypatch.setattr(ArrayImpl, "_value", property(refuse))
    with jax.transfer_guard_device_to_host("disallow"):
        yield


def test_guard_trips_on_host_read(stepper, monkeypatch):
    _, state, _ = stepper
    reads = (
        lambda: float(state.bias[0, 0]),
        lambda: state.bias[0, 0].item(),
        lambda: jax.device_get(state.bias),
        lambda: bool(state.bias.any()),
    )
    with no_host_reads(monkeypatch):
        for read in reads:
            with pytest.raises(RuntimeError, match="host"):
                read()


def test_no_host_read_in_steady_state(stepper, monkeypatch):
    update, state, snapshot = stepper
    assert isinstance(state.ncalls, int)
    start = state.ncalls
    with no_host_reads(monkeypatch):
        for _ in range(2 * STEPS_PER_EPOCH - 1):
            state = update(snapshot, state)
    assert state.ncalls == start + 2 * STEPS_PER_EPOCH - 1
    jax.block_until_ready(state.bias)


@pytest.mark.parametrize("xi_log", [True, False])
def test_step_returns_only_step_leaves(stepper, xi_log):
    update, state, snapshot = stepper
    train = state.train
    out = jax.eval_shape(
        lambda *args: update.step(*args, xi_log=xi_log),
        state.step,
        train.nn_packed,
        train.nn.std,
        numpy.ones(2),
        snapshot,
    )
    n_step_leaves = len(jax.tree_util.tree_leaves(state.step))
    assert state.mala_acceptance is None
    assert n_step_leaves == len(vesper_state.StepState._fields) - 1
    # Without a row write the buffer and its index are not returned either.
    assert len(jax.tree_util.tree_leaves(out)) == n_step_leaves - (0 if xi_log else 2)


def _primitives(jaxpr):
    for eqn in jaxpr.eqns:
        yield eqn.primitive.name
        for value in eqn.params.values():
            for item in value if isinstance(value, (list, tuple)) else (value,):
                inner = getattr(item, "jaxpr", item)
                if hasattr(inner, "eqns"):
                    yield from _primitives(inner)


@pytest.mark.parametrize("xi_log", [True, False])
def test_step_has_no_cond(stepper, xi_log):
    update, state, snapshot = stepper
    train = state.train
    # The snapshot is closed over: its constructor does not accept abstract leaves.
    closed = jax.make_jaxpr(lambda *args: update.step(*args, snapshot, xi_log=xi_log))(
        state.step, train.nn_packed, train.nn.std, numpy.ones(2)
    )
    primitives = set(_primitives(closed.jaxpr))
    assert "dot_general" in primitives  # the walk reaches the primitives of the network
    assert "cond" not in primitives
    assert "while" not in primitives


def test_update_refuses_to_be_traced(stepper):
    update, state, snapshot = stepper

    def traced(positions):
        return update(snapshot._replace(positions=positions), state).bias

    with pytest.raises(RuntimeError, match="host"):
        jax.jit(traced)(snapshot.positions)
