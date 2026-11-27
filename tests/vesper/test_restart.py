# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Tests that a VESPER run can be stopped, serialized and continued bit for bit.

The state of a single replica is pickled after ``N`` steps, the method and its bindings are
rebuilt from it, and ``M`` more steps are run. The outcome must equal that of ``N + M`` steps in
a row. Each segment crosses at least one epoch boundary, so the fit, the optimizer state and the
random keys are all exercised. The multi-replica loop is not continued here: it creates and
drives its own sampling contexts, which the harness cannot resume from a saved state.
"""

import copy
import pickle
import warnings

import dill
import jax
import numpy
import pytest

from pysages.methods.vesper import VESPER, replicas
from pysages.methods.vesper.state import VesperState

from . import golden_configs, harness

SPE = 25
STEPS_BEFORE = {"mid_epoch": 30, "on_boundary": 25}
STEPS_AFTER = 40


def make(cap=None):
    cfg = copy.deepcopy(golden_configs.CONFIGS["adp"])
    assert int(cfg["steps_per_epoch"]) == SPE and int(cfg["epochs"]) * SPE >= 70
    cfg["kwargs"]["bias_cap_kT"] = cap
    return cfg, harness.build_method(replicas, cfg)


def drive(update, state, md, n, record):
    for _ in range(n):
        state = update(md.snapshot(), state)
        record.add(state, md.x)
        md.step(state.bias)
    return state


def final_leaves(state):
    """Every array of the state, as bytes with its path, for a bitwise comparison."""
    leaves, _ = jax.tree_util.tree_flatten_with_path(state)
    return {jax.tree_util.keystr(path): numpy.asarray(leaf).tobytes() for path, leaf in leaves}


def straight(cap):
    cfg, method = make(cap)
    md = harness.FakeMD(cfg["system"], cfg["md"], 0)
    _, init, update = method.build(md.snapshot(), harness.FakeHelpers())
    record = harness.StepRecorder()
    state = drive(update, init(), md, STEPS_AFTER + max(STEPS_BEFORE.values()), record)
    return record, state


@pytest.mark.parametrize("serializer", [pickle, dill], ids=["pickle", "dill"])
@pytest.mark.parametrize("cap", [None, 3.0], ids=["no_cap", "cap"])
@pytest.mark.parametrize("where", sorted(STEPS_BEFORE))
def test_restart_is_bitwise_identical(where, cap, serializer):
    n_before = STEPS_BEFORE[where]
    reference, reference_state = straight(cap)
    reference = reference.arrays()

    cfg, method = make(cap)
    md = harness.FakeMD(cfg["system"], cfg["md"], 0)
    helpers = harness.FakeHelpers()
    _, init, update = method.build(md.snapshot(), helpers)
    first = harness.StepRecorder()
    state = drive(update, init(), md, n_before, first)
    assert state.ncalls == n_before

    restored = serializer.loads(serializer.dumps(state))
    assert isinstance(restored, VesperState) and isinstance(restored.ncalls, int)

    # A new method and new bindings, as after loading a saved result.
    _, new_method = make(cap)
    _, init2, update2 = new_method.build(md.snapshot(), helpers, initial_state=restored)
    state2 = init2()
    assert state2.ncalls == n_before
    second = harness.StepRecorder()
    n_after = STEPS_AFTER + max(STEPS_BEFORE.values()) - n_before
    state2 = drive(update2, state2, md, n_after, second)

    joined = {k: numpy.concatenate([v, second.arrays()[k]]) for k, v in first.arrays().items()}
    for key, expected in reference.items():
        equal, diff = harness.compare_arrays(joined[key], expected)
        assert equal, f"{key} differs after restart (max abs diff {diff})"

    assert state2.ncalls == reference_state.ncalls == STEPS_AFTER + max(STEPS_BEFORE.values())
    mine, theirs = final_leaves(state2), final_leaves(reference_state)
    assert mine.keys() == theirs.keys()
    assert all(mine[k] == theirs[k] for k in mine), [k for k in mine if mine[k] != theirs[k]]
    # The network parameters, optimizer state, keys and (with the cap) the reference are in it.
    assert any("opt_state" in k for k in mine) and any("xi_key" in k for k in mine)
    if cap is not None:
        assert any("g_ref" in k for k in mine)


def test_method_survives_dill_round_trip():
    cfg, method = make(3.0)
    clone = dill.loads(dill.dumps(method))
    assert isinstance(clone, VESPER) and type(clone.grid) is type(method.grid)
    assert clone.bias_cap_kT == method.bias_cap_kT and clone.conservative_bias
    points = numpy.array([[0.3, -1.0], [2.0, 1.0]])
    assert numpy.array_equal(
        numpy.asarray(method.model.apply(method.model.parameters, points)),
        numpy.asarray(clone.model.apply(clone.model.parameters, points)),
    )
    # The clone runs and gives the same steps as the original.
    outputs = []
    for m in (method, clone):
        md = harness.FakeMD(cfg["system"], cfg["md"], 0)
        _, init, update = m.build(md.snapshot(), harness.FakeHelpers())
        record = harness.StepRecorder()
        drive(update, init(), md, 30, record)
        outputs.append(record.arrays())
    for key in outputs[0]:
        assert harness.compare_arrays(outputs[0][key], outputs[1][key])[0], key


def test_clip_is_not_stored_as_a_cap_after_round_trip():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cfg = copy.deepcopy(golden_configs.CONFIGS["adp"])
        cfg["kwargs"]["gradient_clip_kT"] = 5.0
        method = harness.build_method(replicas, cfg)
    clone = dill.loads(dill.dumps(method))
    assert clone.force_clip_kT == 5.0 and clone.bias_cap_kT is None
    assert clone.conservative_bias is False


def test_plain_pickle_of_the_method_is_not_supported():
    # The collective variables are closures built by the colvars module; plain pickle cannot
    # store them, dill can (and is what pysages.save uses).
    _, method = make()
    with pytest.raises((AttributeError, pickle.PicklingError)):
        pickle.dumps(method)


def _saved_result(path):
    from pysages.methods.core import Result

    cfg, method = make(3.0)
    md = harness.FakeMD(cfg["system"], cfg["md"], 0)
    snapshot = md.snapshot()
    _, init, update = method.build(snapshot, harness.FakeHelpers())
    state = drive(update, init(), md, 30, harness.StepRecorder())
    import pysages

    pysages.save(Result(method, [state], None, [snapshot]), str(path))
    return cfg, md, state


def test_saved_result_restarts_bitwise(tmp_path):
    from pysages.serialization import CompatUnpickler

    cfg, md, state = _saved_result(tmp_path / "result.pkl")
    with open(tmp_path / "result.pkl", "rb") as f:
        loaded = CompatUnpickler(f).load()
    assert isinstance(loaded.method, VESPER) and loaded.states[0].ncalls == 30
    helpers = harness.FakeHelpers()
    outputs = []
    for method, start in ((loaded.method, loaded.states[0]), (make(3.0)[1], state)):
        twin = copy.deepcopy(md)
        _, init, update = method.build(twin.snapshot(), helpers, initial_state=start)
        record = harness.StepRecorder()
        drive(update, init(), twin, 40, record)
        outputs.append(record.arrays())
    for key in outputs[0]:
        assert harness.compare_arrays(outputs[0][key], outputs[1][key])[0], key


def test_pysages_load_of_a_result(tmp_path):
    import pysages

    _saved_result(tmp_path / "result.pkl")
    assert pysages.load(str(tmp_path / "result.pkl")).states[0].ncalls == 30


def test_pysages_load_of_a_ladder_result(tmp_path):
    import pysages

    cfg = copy.deepcopy(golden_configs.CONFIGS["ladder_perwalker"])
    cfg["epochs"] = cfg["kwargs"]["epochs"] = 1
    method = harness.build_method(replicas, cfg)
    result = harness.run_multi(method, cfg)["__result__"]
    pysages.save(result, str(tmp_path / "ladder.pkl"))
    loaded = pysages.load(str(tmp_path / "ladder.pkl"))
    assert [int(s.ncalls) for s in loaded.states] == [int(s.ncalls) for s in result.states]
    assert all(int(s.ncalls) == int(cfg["steps_per_epoch"]) for s in loaded.states)
