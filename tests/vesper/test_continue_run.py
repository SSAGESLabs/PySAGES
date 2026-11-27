# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Tests of ``continue_run`` and ``VESPER.with_training``: continuing a run with other training
settings.

A run continued with unchanged settings must equal one straight run bitwise, for a single
replica and for a ladder with exchange. Changed settings must be in force in the continuation,
the previous method must not change, and settings that change the shape of the run state must
be refused.
"""

import copy
import dataclasses

import dill
import jax
import numpy
import pytest

from pysages.methods.core import Result
from pysages.methods.vesper import VESPER, Training, continue_run, replicas
from pysages.methods.vesper.method import _sync_method_from_single_state
from pysages.methods.vesper.state import empty_history_arrays, reset_epoch_buffers

from . import golden_configs, harness

SPE = 25


def _cfg(name, epochs, **kwargs):
    cfg = copy.deepcopy(golden_configs.CONFIGS[name])
    cfg["epochs"] = cfg["kwargs"]["epochs"] = epochs
    cfg["kwargs"].update(kwargs)
    return cfg


def _leaves(tree):
    leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {jax.tree_util.keystr(p): numpy.asarray(v).tobytes() for p, v in leaves}


class SingleRun:
    """The single-replica part of ``pysages.run`` on a fake MD that outlives the runs."""

    def __init__(self):
        cfg = _cfg("adp", 1)
        self.md = harness.FakeMD(cfg["system"], cfg["md"], 0)
        self.helpers = harness.FakeHelpers()
        self.record = harness.StepRecorder()

    def __call__(self, method_or_result):
        initial = None
        if isinstance(method_or_result, Result):
            method = method_or_result.method
            prev = method_or_result.states[0]
            prev = reset_epoch_buffers(
                prev, prev.nn, prev.nn_packed, prev.opt_state, prev.optimizer_global_step
            )
            loss, fit, snis = empty_history_arrays(int(method.epochs))
            initial = prev.with_(
                loss_history=loss, fit_steps_history=fit, snis_diagnostics_history=snis
            )
        else:
            method = method_or_result
        _, init, update = method.build(self.md.snapshot(), self.helpers, initial_state=initial)
        state = init()
        for _ in range(int(method.epochs) * SPE):
            state = update(self.md.snapshot(), state)
            self.record.add(state, self.md.x)
            self.md.step(state.bias)
        _sync_method_from_single_state(method, state)
        return Result(method, [state], None, [self.md.snapshot()])


@pytest.mark.parametrize("ema", [0.0, 0.99], ids=["no_ema", "ema"])
def test_single_replica_continuation_equals_the_straight_run(ema):
    fixed = dict(ema_decay=ema, ema_epoch=0)
    straight_driver = SingleRun()
    straight = straight_driver(harness.build_method(replicas, _cfg("adp", 4, **fixed)))

    driver = SingleRun()
    first = driver(harness.build_method(replicas, _cfg("adp", 2, **fixed)))
    continued = continue_run(first, first.method.training)
    assert continued.method is not first.method and continued.method.epochs == 2
    second = driver(continued)

    a, b = straight_driver.record.arrays(), driver.record.arrays()
    assert a.keys() == b.keys()
    for key in a:
        assert harness.compare_arrays(a[key], b[key])[0], key
    # The per-run histories of the state restart with each run; the second run holds the last
    # two epochs of the straight one. Everything else in the state is identical.
    ref, got = straight.states[0], second.states[0]
    histories = ("loss_history", "fit_steps_history", "snis_diagnostics_history")
    for name in histories:
        assert numpy.asarray(getattr(got, name)).tobytes() == (
            numpy.asarray(getattr(ref, name))[2:].tobytes()
        ), name
    ref_leaves, got_leaves = _leaves(ref), _leaves(got)
    assert ref_leaves.keys() == got_leaves.keys()
    for key in ref_leaves:
        if not any(key.endswith(name) for name in histories):
            assert ref_leaves[key] == got_leaves[key], key
    assert int(got.ncalls) == 4 * SPE


def test_single_replica_continuation_takes_the_new_settings():
    driver = SingleRun()
    first = driver(harness.build_method(replicas, _cfg("adp", 2, ema_decay=0.0)))
    old = first.method
    old_params = numpy.asarray(old.initial_params).copy()
    old_history = list(old.loss_history)
    training = dataclasses.replace(old.training, learning_rate=1e-3, max_iters=7, ema_decay=0.5)
    continued = continue_run(first, training, epochs=3)
    method = continued.method
    assert isinstance(method, VESPER) and method.training is training
    assert method.learning_rate == 1e-3 and method.ema_decay == 0.5 and method.epochs == 3
    assert method.optimizer.max_iters == 7
    assert continued.states is first.states and continued.snapshots is first.snapshots
    # the previous method is not modified, and the histories are copies
    assert old.learning_rate != 1e-3 and old.epochs == 2 and old.optimizer.max_iters != 7
    assert method.loss_history == old_history and method.loss_history is not old.loss_history
    second = driver(continued)
    fit = numpy.asarray(second.states[0].fit_steps_history)
    assert fit.shape[0] == 3 and (fit <= 7).all() and (fit > 0).all()
    assert numpy.array_equal(numpy.asarray(old.initial_params), old_params)
    assert numpy.isfinite(numpy.asarray(second.method.initial_params)).all()
    assert int(second.states[0].ncalls) == 5 * SPE


def test_continued_method_survives_dill_round_trip():
    driver = SingleRun()
    first = driver(harness.build_method(replicas, _cfg("adp", 1)))
    method = first.method.with_training(dataclasses.replace(first.method.training, max_iters=5))
    clone = dill.loads(dill.dumps(method))
    assert clone.optimizer.max_iters == 5 and clone.training == method.training
    assert numpy.array_equal(
        numpy.asarray(clone.initial_params), numpy.asarray(method.initial_params)
    )


def test_ladder_continuation_equals_the_straight_run():
    fixed = dict(re_acceptance="logged", ema_decay=0.99)
    straight_method = harness.build_method(replicas, _cfg("ladder_perwalker", 3, **fixed))
    straight = harness.run_multi(straight_method, _cfg("ladder_perwalker", 3, **fixed))
    cfg1 = _cfg("ladder_perwalker", 2, **fixed)
    mds = {}
    first = harness.run_multi(harness.build_method(replicas, cfg1), cfg1, mds=mds)
    r1 = first["__result__"]
    continued = continue_run(r1, r1.method.training, epochs=1)
    method = continued.method
    second = harness.run_multi(
        method, _cfg("ladder_perwalker", 1, **fixed), mds=mds, previous=continued
    )
    bad = harness.continuation_mismatches(straight, first, second, 2, SPE, straight_method, method)
    assert not bad, bad
    assert method._replicas_timestep == 3 * SPE
    assert int(method._replicas_exchange_state.attempted.sum()) > 0


def test_refuses_changes_of_the_run_state_shape():
    method = harness.build_method(replicas, _cfg("adp", 1))
    training = method.training
    with pytest.raises(ValueError, match="epoch buffers"):
        method.with_training(dataclasses.replace(training, log_period=training.log_period + 1))
    other = "adam" if training.optimizer == "adamw" else "adamw"
    try:
        method.with_training(dataclasses.replace(training, optimizer=other))
    except ValueError as error:  # refused only when the optimizer state differs in structure
        assert "optimizer state" in str(error)
    with pytest.raises(ValueError, match="epochs"):
        method.with_training(training, epochs=0)
    with pytest.raises(TypeError):
        method.with_training(dict(learning_rate=1e-3))
    with pytest.raises(TypeError):
        continue_run(Result(object(), [], None, []), Training())
