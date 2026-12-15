# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Tests of the free-energy readout: ``free_energy`` and ``level_reduced_energies``.

The toy has one collective variable ``x``, an analytic free energy ``F`` and a fixed network
``G`` that is not trained (``G`` is an analytic function that approximates ``F`` roughly). Level
``k`` of a ladder with ``alpha_k`` samples ``p_k(x) ~ exp(-(F - (1 - alpha_k) G) / kT)``, which is
drawn exactly from a fine grid. The free energy is then read out in bins in two ways, both up to
an additive constant:

- the pooled estimator: the samples of all levels are pooled, MBAR with
  ``u_kn = level_reduced_energies`` weighs them to the unbiased system (``u = 0``), and
  ``F = -kT log`` of the weighted histogram;
- the per-level estimator: the histogram of one level alone, each sample weighted by the
  inverse of the Boltzmann factor of its bias, ``exp(+b_k / kT) = exp(-(1 - alpha_k) G / kT)``
  with ``b_k = -(1 - alpha_k) G``, and ``F = -kT log`` of the weighted sum.

Both must agree with the exact ``F`` (integrated over the bins) within the statistical error,
which is taken from a bootstrap over the samples of each level.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy
import pytest

import pysages
from pysages.colvars import Component
from pysages.methods.vesper import (
    VESPER,
    AuxiliaryWalkers,
    Exchange,
    Training,
    free_energy,
    level_reduced_energies,
)
from pysages.replicas import mbar, pool, reweight

KT = 0.7
ALPHAS = (0.0, 0.4, 0.8)
LOWER, UPPER = -2.4, 2.4
N_GRID = 4801
N_PER_LEVEL = 20000
N_BINS = 24
N_BOOT = 40


def F(x):
    """Double well with a barrier of about 4 kT, in energy units."""
    return KT * (4.0 * (x**2 - 1.0) ** 2 + 0.3 * x)


def G(x):
    """The fixed network: a rough estimate of F."""
    return 0.8 * F(x) + KT * 0.6 * jnp.cos(2.0 * x)


def toy(alphas=ALPHAS, cap=None):
    """Stand-in of a method with the interface of the readout and the exact ``G`` of the toy."""
    model = SimpleNamespace(
        parameters=None,
        apply=lambda packed, x: (G(jnp.asarray(x)[:, 0]) / KT)[:, None],
    )
    return SimpleNamespace(
        model=model, kT=KT, alphas=list(alphas), dims=1, layout=None, bias_cap_kT=cap
    )


@pytest.fixture(scope="module")
def sampled():
    x = numpy.linspace(LOWER, UPPER, N_GRID)
    f, g = numpy.asarray(F(x)), numpy.asarray(G(x))
    rng = numpy.random.default_rng(20261113)
    samples = []
    for alpha in ALPHAS:
        logp = -(f - (1.0 - alpha) * g) / KT
        p = numpy.exp(logp - logp.max())
        samples.append(x[rng.choice(N_GRID, size=N_PER_LEVEL, p=p / p.sum())].astype(numpy.float32))
    edges = numpy.linspace(LOWER, UPPER, N_BINS + 1)
    with numpy.errstate(divide="ignore"):  # the bins beyond the walls hold no weight
        exact = -KT * numpy.log(numpy.histogram(x, edges, weights=numpy.exp(-f / KT))[0])
    return dict(x=x, samples=samples, edges=edges, exact=exact - exact.min())


def _binned(values, weights, edges):
    index = numpy.clip(numpy.digitize(values, edges) - 1, 0, N_BINS - 1)
    hist = numpy.bincount(index, weights=weights, minlength=N_BINS)
    with numpy.errstate(divide="ignore"):
        return -KT * numpy.log(hist)


def pooled_estimate(method, samples, edges, resample=None):
    """Free energy in bins from the pooled samples of all levels, weighted by MBAR to u = 0."""
    if resample is not None:
        samples = [s[resample.integers(0, len(s), len(s))] for s in samples]
    xi = numpy.concatenate(samples)
    u_kn = level_reduced_energies(method, xi)
    N_k = numpy.asarray([len(s) for s in samples], dtype=float)
    weights = numpy.asarray(reweight(u_kn, N_k, jnp.zeros(len(xi)), tol=1e-7).weights)
    return _binned(xi, weights, edges)


def per_level_estimate(method, samples, edges, k, resample=None):
    """Free energy in bins from the samples of level ``k`` alone, weighted by exp(+b_k / kT)."""
    s = samples[k]
    if resample is not None:
        s = s[resample.integers(0, len(s), len(s))]
    u_k = numpy.asarray(level_reduced_energies(method, s))[k]
    return _binned(s, numpy.exp(u_k - u_k.max()), edges)


def aligned(estimate, exact):
    """The estimate shifted by the mean difference to the exact values over the finite bins."""
    ok = numpy.isfinite(estimate) & numpy.isfinite(exact) & (exact < 5.0 * KT)
    return estimate - numpy.mean((estimate - exact)[ok])


def _agree(estimates, errors, exact, tolerance=4.5):
    # bins with fewer than a few samples have unreliable bootstrap errors: use F < 5 kT
    use = exact < 5.0 * KT
    z = (aligned(estimates, exact) - exact)[use] / errors[use]
    assert numpy.all(numpy.isfinite(z))
    return float(numpy.max(numpy.abs(z)))


def test_pooled_and_per_level_estimates_agree_with_the_exact_free_energy(sampled, record_property):
    method = toy()
    samples, edges, exact = sampled["samples"], sampled["edges"], sampled["exact"]
    use = exact < 5.0 * KT
    boot = numpy.random.default_rng(7)
    # every resampled estimate is shifted like the estimate itself, as the constant is arbitrary
    pooled = [aligned(pooled_estimate(method, samples, edges, boot), exact) for _ in range(N_BOOT)]
    levels = [
        [aligned(per_level_estimate(method, samples, edges, k, boot), exact) for _ in range(N_BOOT)]
        for k in range(len(ALPHAS))
    ]
    pooled_sigma = numpy.std(pooled, axis=0, ddof=1)
    pooled_estimates = pooled_estimate(method, samples, edges)
    z_pooled = _agree(pooled_estimates, pooled_sigma, exact)

    z_levels = []
    for k in range(len(ALPHAS)):
        sigma = numpy.std(levels[k], axis=0, ddof=1)
        estimate = per_level_estimate(method, samples, edges, k)
        z_levels.append(_agree(estimate, sigma, exact))
        # the per-level and pooled estimators agree with each other, within their combined error
        diff = (aligned(estimate, exact) - aligned(pooled_estimates, exact))[use]
        assert numpy.max(numpy.abs(diff)) < 4.5 * numpy.sqrt(
            numpy.max(sigma[use]) ** 2 + numpy.max(pooled_sigma[use]) ** 2
        )
    sigma_levels = [numpy.median(numpy.std(l, axis=0, ddof=1)[use]) for l in levels]  # noqa: E741
    print(
        f"max |z| over {int(use.sum())} bins: pooled {z_pooled:.2f}, per level "
        f"{[round(z, 2) for z in z_levels]}; median sigma (energy units): pooled "
        f"{numpy.median(pooled_sigma[use]):.3f}, "
        f"per level {[round(float(v), 3) for v in sigma_levels]}"
    )
    record_property("max_abs_z_pooled", z_pooled)
    record_property("max_abs_z_per_level", z_levels)
    assert z_pooled < 4.5
    assert max(z_levels) < 4.5


def test_pooling_with_the_replica_helpers_matches_reweight(sampled):
    """``pysages.replicas.pool`` with ``level_reduced_energies`` gives the weights used above."""
    method = toy()
    samples, edges = sampled["samples"], sampled["edges"]
    xi, rew = pool(
        [jnp.asarray(s)[:, None] for s in samples],
        lambda k, points: level_reduced_energies(method, points)[k],
        lambda points: jnp.zeros(len(points)),
        tol=1e-7,
    )
    estimate = _binned(numpy.asarray(xi)[:, 0], numpy.asarray(rew.weights), edges)
    reference = pooled_estimate(method, samples, edges)
    use = numpy.isfinite(reference) & numpy.isfinite(estimate)
    numpy.testing.assert_allclose(estimate[use], reference[use], atol=1e-4)
    # the free energies of the levels are those of the biases: level 0 has the largest bias
    u_kn = level_reduced_energies(method, numpy.concatenate(samples))
    N_k = jnp.asarray([len(s) for s in samples], dtype=float)
    assert numpy.all(numpy.isfinite(numpy.asarray(mbar(u_kn, N_k, tol=1e-7).f_k)))


def test_energies_are_minus_one_minus_alpha_times_g_over_kt():
    method = toy()
    x = numpy.linspace(-1.5, 1.5, 7).astype(numpy.float32)
    u = numpy.asarray(level_reduced_energies(method, x))
    g = numpy.asarray(G(jnp.asarray(x)))
    assert u.shape == (len(ALPHAS), len(x))
    for k, alpha in enumerate(ALPHAS):
        numpy.testing.assert_allclose(u[k], -(1.0 - alpha) * g / KT, rtol=1e-5, atol=1e-6)
    numpy.testing.assert_allclose(free_energy(method, x), g, rtol=1e-5, atol=1e-6)
    # a 1D array of one point and a single d-dimensional point
    assert level_reduced_energies(method, x[:1]).shape == (len(ALPHAS), 1)


def test_energies_with_the_cap_are_those_of_the_deployed_bias():
    cap = 0.5
    method = toy(cap=cap)
    x = numpy.linspace(-1.5, 1.5, 7).astype(numpy.float32)
    with pytest.raises(ValueError, match="Result"):
        level_reduced_energies(method, x)
    g_ref = 0.3
    result = pysages.methods.core.Result(
        method,
        [SimpleNamespace(nn_packed=None, nn=SimpleNamespace(std=KT), g_ref=g_ref)],
        None,
        [None],
    )
    u = numpy.asarray(level_reduced_energies(result, x))
    g = numpy.asarray(G(jnp.asarray(x))) / KT
    for k, alpha in enumerate(ALPHAS):
        expected = -(1.0 - alpha) * cap * numpy.tanh((g - g_ref) / cap)
        numpy.testing.assert_allclose(u[k], expected, rtol=1e-5, atol=1e-6)
    # the estimate of the free energy is G itself, not the capped energy
    numpy.testing.assert_allclose(free_energy(result, x), g * KT, rtol=1e-5, atol=1e-6)


def test_the_sign_matches_the_force_that_the_kernel_applies():
    """The bias force of a level is ``-d b_k / dx`` with ``b_k`` from ``level_reduced_energies``."""
    method = VESPER(
        [Component([0], 0)],
        pysages.Grid(lower=(-3.0,), upper=(3.0,), shape=(16,)),
        (16,),
        KT,
        list(ALPHAS),
        4,
        2,
        walkers=AuxiliaryWalkers(n=4, friction=10.0, timestep=0.01),
        training=Training(max_iters=4),
        exchange=Exchange(),
    )
    x = numpy.linspace(-1.0, 1.0, 5, dtype=numpy.float32)[:, None]
    packed = method.model.parameters
    std = jnp.asarray(KT)
    for k, alpha in enumerate(ALPHAS):
        kernel = method.submethods[k]._compiled_functions
        force = (1.0 - alpha) * numpy.asarray(kernel["cv_forces"](packed, std, jnp.asarray(x)))

        def energy(point, k=k):
            return KT * level_reduced_energies(method, point[None, :])[k, 0]

        expected = -numpy.asarray(jax.vmap(jax.grad(energy))(jnp.asarray(x)))
        numpy.testing.assert_allclose(force, expected, rtol=1e-4, atol=1e-6)
    numpy.testing.assert_allclose(
        free_energy(method, x), KT * numpy.asarray(method.model.apply(packed, x)).reshape(-1)
    )
