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


# ---------------------------------------------------------------------------
# Decaying step size: lr_k = learning_rate * (1 + k / lr_decay_t0) ** -lr_decay_power, with k the
# global count of committed fit steps (``optimizer_global_step``), kept with the moments.
# ---------------------------------------------------------------------------

DECAY = dict(lr_decay_t0=40.0, lr_decay_power=0.5)


def test_decay_schedule_matches_the_formula():
    from pysages.methods.vesper.optimizers import adamw, build_optimizer, lr_schedule

    lr, t0, power = 3e-4, 40.0, 0.5
    schedule = lr_schedule(lr, t0, power)
    for k in (0, 1, 40, 160, 20000, 10**6):
        expected = numpy.float32(lr) * numpy.float32((1.0 + k / t0) ** -power)
        assert numpy.isclose(float(schedule(k)), expected, rtol=1e-6, atol=0), k
    assert float(schedule(0)) == pytest.approx(lr, rel=1e-6)
    assert float(schedule(t0)) == pytest.approx(lr * 2.0**-power, rel=1e-6)
    assert lr_schedule(lr) == lr  # absent keys: the constant float, as before
    # the optimizer applies it: with zero gradient only the weight decay moves the parameters
    init, update, get_params = adamw(schedule, weight_decay=0.5)
    x0 = numpy.ones(3, dtype=numpy.float32)
    for k in (0, 40, 500):
        x = get_params(update(k, numpy.zeros(3, dtype=numpy.float32), init(x0)))
        assert numpy.allclose(x, x0 * (1.0 - float(schedule(k)) * 0.5), rtol=1e-6), k
    built = build_optimizer("adamw", None, lr, 0.0, 10, None, t0, power)
    assert float(built.params.step_size(40)) == pytest.approx(lr * 2.0**-power, rel=1e-6)
    assert build_optimizer("adamw", None, lr, 0.0, 10, None).params.step_size == lr


def test_decay_needs_persistent_moments():
    with pytest.raises(ValueError, match="damp_lambda"):
        Training(lr_decay_t0=10.0, damp_lambda=0.0)
    with pytest.raises(ValueError, match="lr_decay_t0"):
        Training(lr_decay_t0=0.0, damp_lambda=1.0)
    assert Training().lr_decay_t0 is None


def _ladder_decay(epochs, **extra):
    fixed = dict(
        re_acceptance="logged",
        averaging_mode="running",
        averaging_start_epoch=0,
        optimizer_damp_lambda=1.0,
        **DECAY,
    )
    fixed.update(extra)
    return _cfg("ladder_perwalker", epochs, **fixed)


def test_decay_split_ladder_run_equals_the_uninterrupted_run():
    # N epochs, restart, M epochs against N + M epochs in a row: parameters, moments, keys,
    # averaging state and exchange state are compared bitwise by ``continuation_mismatches``.
    cfg_s = _ladder_decay(3)
    straight_method = harness.build_method(replicas, cfg_s)
    straight = harness.run_multi(straight_method, cfg_s)
    cfg1 = _ladder_decay(2)
    mds = {}
    first = harness.run_multi(harness.build_method(replicas, cfg1), cfg1, mds=mds)
    r1 = first["__result__"]
    continued = continue_run(r1, r1.method.training, epochs=1)
    method = continued.method
    second = harness.run_multi(method, _ladder_decay(1), mds=mds, previous=continued)
    bad = harness.continuation_mismatches(straight, first, second, 2, SPE, straight_method, method)
    assert not bad, bad
    assert method.optimizer_global_step == straight_method.optimizer_global_step > 0
    assert method.averaging_count == straight_method.averaging_count == 3
    # the decay is in force: the constant step size gives other parameters
    cfg_c = _ladder_decay(3, lr_decay_t0=None)
    const = harness.run_multi(harness.build_method(replicas, cfg_c), cfg_c)
    assert not numpy.array_equal(
        numpy.asarray(const["__result__"].method.initial_params),
        numpy.asarray(straight_method.initial_params),
    )


def test_decay_state_is_the_same_right_after_a_restart():
    from pysages.methods.vesper.optimizers import lr_schedule

    cfg = _ladder_decay(2)
    method = harness.build_method(replicas, cfg)
    result = harness.run_multi(method, cfg)["__result__"]
    method = result.method
    clone = dill.loads(dill.dumps(result.method))
    k = method.optimizer_global_step
    assert k > 0 and clone.optimizer_global_step == k
    expected = lr_schedule(
        method.training.learning_rate, DECAY["lr_decay_t0"], DECAY["lr_decay_power"]
    )
    for m in (method, clone):
        assert float(m.optimizer.params.step_size(m.optimizer_global_step)) == pytest.approx(
            float(expected(k)), rel=1e-7
        )
    assert float(clone.optimizer.params.step_size(k)) == float(method.optimizer.params.step_size(k))
    assert _leaves(clone.optimizer_state) == _leaves(method.optimizer_state)  # Adam moments
    assert _leaves(clone.initial_params) == _leaves(method.initial_params)  # deployed
    assert _leaves(clone.key) == _leaves(method.key)  # RNG
    assert clone.averaging_count == method.averaging_count == 2  # averaging accumulator
    assert float(numpy.abs(numpy.asarray(clone.optimizer_state.packed_state[0][1])).max()) > 0


def test_decay_split_single_replica_run_equals_the_uninterrupted_run():
    kw = dict(optimizer_damp_lambda=1.0, **DECAY)
    straight_driver = SingleRun()
    straight = straight_driver(harness.build_method(replicas, _cfg("adp", 4, **kw)))
    driver = SingleRun()
    first = driver(harness.build_method(replicas, _cfg("adp", 2, **kw)))
    second = driver(continue_run(first, first.method.training))
    ref, got = _leaves(straight.states[0]), _leaves(second.states[0])
    histories = ("loss_history", "fit_steps_history", "snis_diagnostics_history")
    for key in ref:
        if not any(key.endswith(name) for name in histories):
            assert ref[key] == got[key], key
    k = int(numpy.asarray(second.states[0].optimizer_global_step))
    assert k == int(numpy.asarray(straight.states[0].optimizer_global_step)) > 0
