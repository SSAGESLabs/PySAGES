# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Tests of the VESPER ladder on the replica layer beyond the golden runs: acceptance on the current
configurations, exclusions, restarts and the configuration of the exchange.
"""

import copy

import numpy
import pytest

from pysages.colvars.core import build as build_cvs
from pysages.methods.vesper import Exchange, coupling, replicas
from pysages.ml.utils import pack

from . import golden_configs, harness


def _config(name, epochs=None, **kwargs):
    cfg = copy.deepcopy(golden_configs.CONFIGS[name])
    if epochs is not None:
        cfg["epochs"] = cfg["kwargs"]["epochs"] = epochs
    cfg["kwargs"].update(kwargs)
    return cfg


def _run(cfg, **kwargs):
    method = harness.build_method(replicas, cfg)
    out = harness.run_multi(method, cfg, **kwargs)
    return method, out


def test_acceptance_is_validated():
    assert Exchange().acceptance == "current"
    assert Exchange(acceptance="logged").acceptance == "logged"
    with pytest.raises(ValueError):
        Exchange(acceptance="latest")


@pytest.mark.parametrize("name", ["chignolin_lre", "ladder_perwalker"])
def test_current_acceptance_uses_the_configurations_that_are_swapped(monkeypatch, name):
    cfg = _config(name, re_acceptance="current")
    method = harness.build_method(replicas, cfg)
    cv = build_cvs(*method.cvs, differentiate=True)
    helpers = harness.FakeHelpers()
    checked = []
    original = coupling.VesperExchange.__call__

    def call(self, reps, timestep=0):
        pending = self.coupling.pending
        # the configurations before the exchange, evaluated with the network of the next epoch
        packed = pack(numpy.asarray(method.initial_params), method.submethods[0].layout)
        std = float(method.kT)
        expected = []
        for ctx in reps.contexts:
            xi = cv(helpers.query(ctx.md.snapshot()))[0]
            expected.append(
                numpy.asarray(method.model.apply(packed, numpy.reshape(xi, (1, -1))).squeeze())
                * std
            )
        original(self, reps, timestep)
        if self.values is not None:
            checked.append((expected, [numpy.asarray(v) for v in self.values], pending))

    monkeypatch.setattr(coupling.VesperExchange, "__call__", call)
    out = harness.run_multi(method, cfg)
    assert checked, "the exchange was never attempted"
    for expected, used, pending in checked:
        assert all(numpy.array_equal(e, u) for e, u in zip(expected, used))
        logged = numpy.asarray(pending.G[:, 0])
        assert not numpy.array_equal(numpy.asarray(expected), logged)
    pairs = out["epoch_xi_pairs"]
    assert (pairs[..., 0] >= 0).any(), "no physical exchange was accepted"
    assert numpy.isfinite(out["epoch_params"]).all()


def test_the_first_fit_does_not_depend_on_the_acceptance():
    _, logged = _run(_config("chignolin_lre", epochs=1))
    _, current = _run(_config("chignolin_lre", epochs=1, re_acceptance="current"))
    assert numpy.array_equal(logged["epoch_params"], current["epoch_params"])
    assert numpy.array_equal(logged["epoch_opt_state"], current["epoch_opt_state"])


def test_excluded_replicas_are_not_attempted():
    method, out = _run(_config("chignolin_lre", re_exclude_replicas=(1,)))
    pairs = out["epoch_xi_pairs"].reshape(-1, 2)
    assert {tuple(p) for p in pairs if p[0] >= 0} <= {(2, 3)}
    state = method._replicas_exchange_state
    assert list(state.attempted[:2]) == [0, 0] and state.attempted[2] > 0
    si_pairs = out["epoch_si_pairs"].reshape(-1, 2)
    assert {tuple(p) for p in si_pairs if p[0] >= 0} <= {(2, 3)}


def test_restart_from_a_result_continues_the_run_bitwise():
    straight_method, straight = _run(_config("ladder_perwalker", epochs=4))
    straight_result = straight.pop("__result__")
    cfg = _config("ladder_perwalker", epochs=2)
    method = harness.build_method(replicas, cfg)
    mds = {}
    first = harness.run_multi(method, cfg, mds=mds)
    second = harness.run_multi(method, cfg, mds=mds, previous=first.pop("__result__"))
    second_result = second.pop("__result__")
    assert method._replicas_timestep == 4 * int(cfg["steps_per_epoch"])
    stats = method.last_checkpoint_epoch_stats
    assert [s["epoch"] for s in stats] == [1, 2] and [s["epoch_global"] for s in stats] == [2, 3]
    for rid in range(3):
        for key in ("final_xi", "final_si", "final_xi_key", "final_si_key", "final_positions"):
            name = f"r{rid}_{key}"
            assert harness.compare_arrays(straight[name], second[name])[0], name
    assert numpy.array_equal(straight["epoch_params"][2:], second["epoch_params"])
    assert numpy.array_equal(straight["epoch_xi_pairs"][2:], second["epoch_xi_pairs"])
    assert numpy.array_equal(
        numpy.asarray(straight_method.initial_params), numpy.asarray(method.initial_params)
    )
    assert [int(a.ncalls) for a in straight_result.states] == [
        int(b.ncalls) for b in second_result.states
    ]


def _continued(name, epochs_first, epochs_second, **kwargs):
    """Straight run of all epochs, and the same run in two parts continued from the result."""
    total = epochs_first + epochs_second
    straight_method, straight = _run(_config(name, epochs=total, **kwargs))
    cfg = _config(name, epochs=epochs_first, **kwargs)
    method = harness.build_method(replicas, cfg)
    mds = {}
    first = harness.run_multi(method, cfg, mds=mds)
    cfg_second = _config(name, epochs=epochs_second, **kwargs)
    method.epochs = epochs_second
    second = harness.run_multi(method, cfg_second, mds=mds, previous=first["__result__"])
    return straight_method, method, straight, first, second, int(cfg["steps_per_epoch"])


@pytest.mark.parametrize("acceptance", ["logged", "current"])
def test_restart_of_a_block_ladder_equals_the_straight_run(acceptance):
    """
    chignolin_lre (4 replicas, block auxiliary swaps): 2 epochs and 1 more from the result equal
    3 epochs, bitwise, in every per-step array, the parameters, optimizer state and method key of
    each epoch, the pairs exchanged, the final states and the state of the exchange.
    """
    straight_method, method, straight, first, second, spe = _continued(
        "chignolin_lre", 2, 1, re_acceptance=acceptance
    )
    bad = harness.continuation_mismatches(straight, first, second, 2, spe, straight_method, method)
    assert not bad, bad
    assert method._replicas_timestep == 3 * spe
    assert (straight["epoch_xi_pairs"][..., 0] >= 0).any(), "no exchange was accepted"
    assert int(straight_method._replicas_exchange_state.attempted.sum()) > 0


def test_restart_of_a_per_walker_ladder_current_acceptance():
    straight_method, method, straight, first, second, spe = _continued(
        "ladder_perwalker", 2, 1, re_acceptance="current"
    )
    bad = harness.continuation_mismatches(straight, first, second, 2, spe, straight_method, method)
    assert not bad, bad


def test_backend_options_of_run_reach_every_replica(monkeypatch):
    """``run(method, ..., jit_compile=False)`` binds every replica of a ladder with the option."""
    bound = []
    original = harness.FakeSamplingContext.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        bound.append(dict(self.bind_kwargs))

    monkeypatch.setattr(harness.FakeSamplingContext, "__init__", init)
    cfg = _config("ladder_perwalker", epochs=1)
    method = harness.build_method(replicas, cfg)
    out = harness.run_multi(method, cfg, backend_kwargs={"jit_compile": False})
    assert len(bound) == 3 and all(b == {"jit_compile": False} for b in bound)
    assert numpy.isfinite(out["epoch_params"]).all()
