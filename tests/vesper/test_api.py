# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""Tests of the configuration and of the public interface of VESPER."""

import dill as pickle
import numpy
import pytest

import pysages
from pysages.colvars import Component
from pysages.methods.vesper import (
    SNIS,
    VESPER,
    AuxiliaryWalkers,
    Exchange,
    Training,
)

pi = numpy.pi


def make_method(alphas=(0.5,), **overrides):
    """A small method on one CV, with the given option overrides."""
    kwargs = dict(
        walkers=AuxiliaryWalkers(n=4, friction=10.0, timestep=0.01),
        training=Training(max_iters=4),
    )
    if len(alphas) > 1:
        kwargs["exchange"] = Exchange()
    kwargs.update(overrides)
    return VESPER(
        [Component([0], 0)],
        pysages.Grid(lower=(-pi,), upper=(pi,), shape=(8,), periodic=True),
        (8,),
        1.0,
        list(alphas),
        4,
        2,
        periodic_axes=(True,),
        **kwargs,
    )


def test_unknown_keywords_raise():
    with pytest.raises(TypeError):
        make_method(gamma_theta=1.0e4)
    with pytest.raises(TypeError):
        make_method(si_swap_mode="block")
    with pytest.raises(TypeError):
        AuxiliaryWalkers(n=4, friction=1.0, timestep=0.1, gamma_xi=1.0)
    with pytest.raises(TypeError):
        Training(gamma_theta=1.0)
    with pytest.raises(TypeError):
        SNIS(delta_x=1.0)
    with pytest.raises(TypeError):
        Exchange(re_interval=1)


def test_walkers_are_required():
    with pytest.raises(TypeError):
        VESPER([Component([0], 0)], None, (8,), 1.0, [0.5], 4, 2)


def test_run_of_a_ladder_rejects_unknown_keywords():
    method = make_method(alphas=(0.3, 0.6))
    with pytest.raises(TypeError):
        pysages.run(method, lambda **_: None, 1, bogus=True)


@pytest.mark.parametrize(
    "build",
    [
        lambda: AuxiliaryWalkers(n=0, friction=1.0, timestep=0.1),
        lambda: AuxiliaryWalkers(n=4, friction=-1.0, timestep=0.1),
        lambda: AuxiliaryWalkers(n=4, friction=1.0, timestep=0.1, training_fraction=1.5),
        lambda: AuxiliaryWalkers(n=4, friction=1.0, timestep=0.1, warmup_steps=-1),
        lambda: Training(optimizer="sgd"),
        lambda: Training(learning_rate=0.0),
        lambda: Training(max_iters=0),
        lambda: Training(averaging="median"),
        lambda: Training(damp_lambda=2.0),
        lambda: SNIS(quantile=(1.5, 0.9)),
        lambda: SNIS(delta=(-1.0, 1.0)),
        lambda: SNIS(delta=None, delta_hard=None, ess_threshold=None),
        lambda: Exchange(interval=0),
        lambda: Exchange(aux_swaps="pairs"),
        lambda: make_method(alphas=(0.1, 0.2), exchange=Exchange(exclude=(5,))),
        lambda: make_method(alphas=(0.1, 0.2), walkers=AuxiliaryWalkers(4, [1.0] * 3, 0.1)),
        lambda: make_method(model="transformer"),
        lambda: make_method(alphas=()),
    ],
)
def test_invalid_configuration_raises(build):
    with pytest.raises(ValueError):
        build()


def test_configuration_is_frozen():
    walkers = AuxiliaryWalkers(n=4, friction=1.0, timestep=0.1)
    with pytest.raises(AttributeError):
        walkers.n = 8


@pytest.mark.parametrize("alphas", [(0.5,), (0.3, 0.6)])
def test_method_pickles(alphas):
    method = make_method(alphas=alphas, snis=SNIS())
    assert isinstance(pickle.dumps(method), bytes)


@pytest.mark.parametrize("alphas", [(0.5,), (1.0, 0.5)])
def test_normalized_snis_trust_is_invariant_to_the_reference_gauge(alphas):
    import jax.numpy as np

    from pysages.methods.vesper.training import build_fullbatch_snis_fitting_function

    method = make_method(alphas=alphas, snis=SNIS(center_log_weights=True))
    assert method.snis_center_log_weights
    rows = 4
    groups = len(alphas)
    xi = np.tile(np.linspace(-0.6, 0.6, rows, dtype=np.float32), groups).reshape(-1, 1)
    si = xi + np.float32(0.4)
    alpha = np.repeat(np.asarray(alphas, dtype=np.float32), rows)
    rungs = np.repeat(np.arange(groups, dtype=np.int32), rows)
    weights = np.tile(np.array([0.25, 0.25, 0.25, 0.0], dtype=np.float32), groups)
    reference_xi = method.model.apply(method.model.parameters, xi).reshape(-1)
    reference_si = method.model.apply(method.model.parameters, si).reshape(-1)

    def fit(center, shift, *, steps=4, delta=0.5, backtracks=0):
        train, init = build_fullbatch_snis_fitting_function(
            method.model,
            method.optimizer,
            max_iters=steps,
            n_replicas=groups,
            snis_delta_x=delta,
            snis_delta_s=delta,
            snis_delta_x_hard=1.0,
            snis_delta_s_hard=1.0,
            center_log_weights=center,
            max_backtracks=backtracks,
        )
        return train(
            xi,
            si,
            weights,
            weights,
            rungs,
            rungs,
            1.0 - alpha,
            -alpha,
            reference_xi + shift,
            reference_si + shift,
            init(method.initial_params),
            np.ones(4, dtype=np.float32),
            np.int32(0),
        )

    assert int(fit(False, 8.0).n_steps) == 0
    base, shifted = fit(True, 0.0), fit(True, 8.0)
    assert int(base.n_steps) == int(shifted.n_steps) == 4
    numpy.testing.assert_allclose(base.params, shifted.params, rtol=1e-5, atol=1e-6)
    numpy.testing.assert_allclose(
        base.diagnostics.max_abs_logw_s,
        shifted.diagnostics.max_abs_logw_s,
        atol=2e-6,
    )

    method.optimizer.params = method.optimizer.params._replace(step_size=0.2)
    old = fit(True, 0.0, steps=1, delta=0.01)
    guarded = fit(True, 0.0, steps=1, delta=0.01, backtracks=12)
    rejected = fit(True, 0.0, steps=1, delta=1e-8, backtracks=1)
    assert int(old.n_steps) == int(guarded.n_steps) == 1
    assert not numpy.allclose(old.params, guarded.params)
    assert float(guarded.diagnostics.quantile_abs_logw_s.max()) <= 0.01
    assert int(rejected.n_steps) == 0
    numpy.testing.assert_array_equal(rejected.params, method.initial_params)


def test_learning_rate_is_used_as_given():
    method = make_method(training=Training(learning_rate=1.0 / 3e-4, max_iters=4))
    assert method.optimizer.params.step_size == 1.0 / 3e-4


def test_adamw_matches_the_reference_update():
    import jax.numpy as np

    from pysages.methods.vesper.optimizers import adamw

    init, update, get_params = adamw(0.1)
    x0 = np.asarray([1.0, -2.0])
    grad = np.asarray([0.5, 0.25])
    x, m, v = update(0, grad, init(x0))
    m_ref = (1 - 0.9) * grad
    v_ref = (1 - 0.999) * grad**2
    x_ref = x0 - 0.1 * (m_ref / (1 - 0.9)) / (np.sqrt(v_ref / (1 - 0.999)) + 1e-8) - 0.1 * 0.01 * x0
    assert np.array_equal(get_params((x, m, v)), x_ref)
