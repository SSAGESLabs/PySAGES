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
