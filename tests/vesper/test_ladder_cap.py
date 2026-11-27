# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Tests of the bias cap in a ladder.

The network is shared, so the cap of every replica has the same reference ``G_ref``: the mean of
``G`` of the new parameters over the physical rows of all replicas of the epoch (before the first
fit, the mean of ``G`` at the initial collective variables of all replicas). The exchange then
uses the energy that is deployed, ``c * tanh((G - G_ref) / c)``, which needs
``Exchange(acceptance="current")``.
"""

import copy

import jax
import jax.numpy as jnp
import numpy
import pytest

from pysages.colvars.core import build as build_cvs
from pysages.methods.vesper import Exchange, coupling, replicas
from pysages.ml.utils import pack

from . import golden_configs, harness
from .test_ladder import _continued

CAP = 0.02  # smaller than the spread of G over the data of the test ladder (about 0.07)
RADIUS = 1.5
N_LOOP = 2000


def _config(epochs=None, **kwargs):
    cfg = copy.deepcopy(golden_configs.CONFIGS["chignolin_lre"])
    if epochs is not None:
        cfg["epochs"] = cfg["kwargs"]["epochs"] = epochs
    cfg["kwargs"].update(gradient_clip_kT=None, bias_cap_kT=CAP, re_acceptance="current")
    cfg["kwargs"].update(kwargs)
    return cfg


class Record:
    """What the cap ladder did, collected by wrapping the coupling and the exchange."""

    def __init__(self):
        self.begin = None  # g_ref of every replica and the CVs it was computed from
        self.epochs = []  # per epoch: g_ref of every replica, parameters, pending g_ref
        self.exchanges = []  # per attempted exchange: values, expected values, pending g_ref


@pytest.fixture(scope="module")
def ladder():
    """A cap ladder run (3 epochs), with the quantities of every epoch recorded."""
    cfg = _config()
    method = harness.build_method(replicas, cfg)
    cv = build_cvs(*method.cvs, differentiate=True)
    helpers = harness.FakeHelpers()
    record = Record()
    originals = (
        coupling.VesperCoupling.begin,
        coupling.VesperCoupling.synchronize,
        coupling.VesperExchange.__call__,
    )
    begin, synchronize, call = originals

    def wrapped_begin(self, reps, timestep):
        xi = [numpy.asarray(x) for x in reps.collective_variables()]
        own = [None if s.g_ref is None else float(s.g_ref) for s in reps.states]
        begin(self, reps, timestep)
        record.begin = dict(
            xi=xi,
            own=own,
            g_ref=[float(s.g_ref) for s in reps.states],
            params=numpy.asarray(method.initial_params),
        )

    def wrapped_synchronize(self, reps, timestep):
        synchronize(self, reps, timestep)
        record.epochs.append(
            dict(
                g_ref=[float(s.g_ref) for s in reps.states],
                params=numpy.asarray(method.initial_params),
                pending=float(self.pending.g_ref),
            )
        )

    def wrapped_call(self, reps, timestep=0):
        pending = self.coupling.pending
        packed = pack(numpy.asarray(method.initial_params), method.submethods[0].layout)
        std = float(method.kT)
        expected = []
        for ctx in reps.contexts:
            xi = cv(helpers.query(ctx.md.snapshot()))[0]
            g = numpy.asarray(method.model.apply(packed, numpy.reshape(xi, (1, -1)))).squeeze()
            expected.append(CAP * numpy.tanh((g - float(pending.g_ref)) / CAP) * std)
        call(self, reps, timestep)
        if self.values is not None:
            record.exchanges.append((expected, [numpy.asarray(v) for v in self.values]))

    coupling.VesperCoupling.begin = wrapped_begin
    coupling.VesperCoupling.synchronize = wrapped_synchronize
    coupling.VesperExchange.__call__ = wrapped_call
    try:
        out = harness.run_multi(method, cfg)
    finally:
        (
            coupling.VesperCoupling.begin,
            coupling.VesperCoupling.synchronize,
            coupling.VesperExchange.__call__,
        ) = originals
    return method, out, record


def loop_points(plane=(0, 1), dims=4, other=0.3):
    theta = 2.0 * numpy.pi * numpy.arange(N_LOOP) / N_LOOP
    points = numpy.full((N_LOOP, dims), other)
    points[:, plane[0]] = RADIUS * numpy.cos(theta)
    points[:, plane[1]] = RADIUS * numpy.sin(theta)
    tangent = numpy.zeros((N_LOOP, dims))
    tangent[:, plane[0]] = -RADIUS * numpy.sin(theta)
    tangent[:, plane[1]] = RADIUS * numpy.cos(theta)
    return points, tangent, 2.0 * numpy.pi / N_LOOP


def test_the_force_of_every_level_has_no_circulation(ladder, record_property):
    """
    The bias force of a level of the ladder (``(1 - alpha_k)`` times the capped force of the
    network) integrates to zero along a closed loop in the space of the collective variables,
    while the cap acts: the path integral of its magnitude is smaller than that of the uncapped
    force of the same network.
    """
    method, out, _ = ladder
    states = out["__result__"].states
    points, tangent, dtheta = loop_points()

    def energy(packed, x):
        return method.model.apply(packed, x.reshape(1, -1)).squeeze()

    raw_force = jax.jit(jax.vmap(jax.grad(energy, argnums=1), in_axes=(None, 0)))
    for k, state in enumerate(states):
        factor = 1.0 - method.alphas[k]
        if factor == 0.0:  # the level with alpha = 1 has no physical bias
            continue
        kernel = method.submethods[k]._compiled_functions
        force = factor * numpy.asarray(
            kernel["cv_forces"](state.nn_packed, state.nn.std, jnp.asarray(points), state.g_ref)
        )
        raw = factor * float(state.nn.std) * numpy.asarray(raw_force(state.nn_packed, points))
        circulation = float(numpy.sum(force * tangent) * dtheta)
        scale = float(numpy.sum(numpy.linalg.norm(force, axis=1) * RADIUS) * dtheta)
        raw_scale = float(numpy.sum(numpy.linalg.norm(raw, axis=1) * RADIUS) * dtheta)
        assert scale < 0.9 * raw_scale  # the cap acts
        assert abs(circulation) < 1e-8 * scale
        record_property(f"circulation_over_path_integral_level_{k}", circulation / scale)
        record_property(f"capped_over_uncapped_path_integral_level_{k}", scale / raw_scale)


def test_every_replica_holds_the_same_reference_after_each_epoch(ladder):
    """
    All replicas hold one ``g_ref``, equal to the mean of the network output of the new
    parameters over the physical rows of all replicas, which also differs from epoch to epoch.
    At the start it is the mean at the initial collective variables of all replicas.
    """
    method, _, record = ladder
    begin = record.begin
    assert len(set(begin["g_ref"])) == 1
    assert len(set(begin["own"])) > 1, "the replicas start from different values of the CVs"
    packed = pack(begin["params"], method.submethods[0].layout)
    points = jnp.asarray(numpy.stack([x.reshape(-1) for x in begin["xi"]]), dtype=jnp.float32)
    mean = float(numpy.mean(numpy.asarray(method.model.apply(packed, points))))
    numpy.testing.assert_allclose(begin["g_ref"][0], mean, rtol=1e-6)

    assert len(record.epochs) == method.epochs
    for epoch, row in enumerate(record.epochs):
        assert len(set(row["g_ref"])) == 1, row["g_ref"]
        assert row["g_ref"][0] == row["pending"]
        packed = pack(row["params"], method.submethods[0].layout)
        rows = jnp.asarray(numpy.asarray(method.xi_history[epoch])[:, :, 0, :].reshape(-1, 4))
        mean = float(numpy.mean(numpy.asarray(method.model.apply(packed, rows))))
        numpy.testing.assert_allclose(row["g_ref"][0], mean, rtol=1e-5)
    refs = [row["g_ref"][0] for row in record.epochs]
    assert len(set(refs + begin["g_ref"][:1])) == len(refs) + 1


def test_the_exchange_uses_the_capped_energy_of_the_new_network(ladder):
    """The values the acceptance is computed from are ``std * c * tanh((G - G_ref) / c)``."""
    _, _, record = ladder
    assert record.exchanges, "the exchange was never attempted"
    for expected, used in record.exchanges:
        numpy.testing.assert_allclose(numpy.asarray(used), numpy.asarray(expected), rtol=1e-5)


def test_cap_with_logged_acceptance_is_refused():
    with pytest.raises(ValueError, match="acceptance"):
        harness.build_method(replicas, _config(re_acceptance="logged"))
    harness.build_method(replicas, _config(re_acceptance="current"))
    from .test_api import make_method

    with pytest.raises(ValueError, match="acceptance"):
        make_method(alphas=(0.3, 0.6), bias_cap_kT=2.0, exchange=Exchange(acceptance="logged"))
    make_method(alphas=(0.3, 0.6), bias_cap_kT=2.0)
    make_method(alphas=(0.3, 0.6), bias_cap_kT=2.0, exchange=Exchange(acceptance="current"))
    make_method(alphas=(0.3, 0.6), bias_cap_kT=2.0, exchange=None)


def test_restart_with_the_cap_equals_the_straight_run():
    """2 epochs and 1 more from the result equal 3 epochs bitwise, including ``g_ref``."""
    straight_method, method, straight, first, second, spe = _continued(
        "chignolin_lre", 2, 1, gradient_clip_kT=None, bias_cap_kT=CAP, re_acceptance="current"
    )
    bad = harness.continuation_mismatches(straight, first, second, 2, spe, straight_method, method)
    assert not bad, bad
    refs = [float(s.g_ref) for s in second["__result__"].states]
    assert len(set(refs)) == 1
    assert refs == [float(s.g_ref) for s in straight["__result__"].states]
