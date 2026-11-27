# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

import jax
import numpy
import pytest
from jax import numpy as np

import pysages  # noqa: F401  (enables 64-bit precision)
from pysages.replicas.mbar import MBARResult, Reweighting, mbar, pool, reweight

BETA = 1.0
KAPPAS = numpy.array([1.0, 2.0, 4.0])
CENTERS = numpy.array([0.0, 0.5, -0.3])


def _u(k, x):
    return BETA * 0.5 * KAPPAS[k] * (x - CENTERS[k]) ** 2


def _harmonic_problem(n_k, seed=0, kappas=KAPPAS, centers=CENTERS):
    rng = numpy.random.default_rng(seed)
    xs = [
        rng.normal(c, 1.0 / numpy.sqrt(BETA * kp), size=n) for kp, c, n in zip(kappas, centers, n_k)
    ]
    x = numpy.concatenate(xs)
    u_kn = numpy.stack([BETA * 0.5 * kp * (x - c) ** 2 for kp, c in zip(kappas, centers)])
    return x, u_kn, numpy.asarray(n_k, dtype=float)


def _analytic_f(kappas):
    return 0.5 * numpy.log(kappas / kappas[0])


def _reference(u_kn, N_k, iters=20000):
    f = numpy.zeros(len(N_k))
    logN = numpy.where(N_k > 0, numpy.log(numpy.where(N_k > 0, N_k, 1.0)), -numpy.inf)
    for _ in range(iters):
        a = logN[:, None] + f[:, None] - u_kn
        m = numpy.max(a, axis=0)
        logd = m + numpy.log(numpy.sum(numpy.exp(a - m), axis=0))
        b = -u_kn - logd[None, :]
        mb = numpy.max(b, axis=1)
        f_new = -(mb + numpy.log(numpy.sum(numpy.exp(b - mb[:, None]), axis=1)))
        f = f_new - f_new[0]
    return f


def test_harmonic_free_energies():
    # The statistical error of f_k - f_0 scales as 1/sqrt(n); we allow 5 standard errors with
    # a conservative standard error of ~1/sqrt(n) per state (the actual MBAR error is smaller
    # since the states overlap strongly).
    errors = []
    for n in (500, 5000):
        _, u_kn, N_k = _harmonic_problem([n] * 3)
        res = mbar(u_kn, N_k)
        assert res.f_k[0] == 0.0
        err = float(numpy.max(numpy.abs(numpy.asarray(res.f_k) - _analytic_f(KAPPAS))))
        assert err < 5.0 / numpy.sqrt(n)
        errors.append(err)
    assert errors[1] < 0.05


def test_matches_numpy_reference():
    rng = numpy.random.default_rng(1)
    K, N = 4, 60
    u_kn = rng.normal(scale=2.0, size=(K, N))
    N_k = numpy.array([20.0, 15.0, 15.0, 10.0])
    res = mbar(u_kn, N_k, tol=1e-13)
    assert bool(res.converged)
    ref = _reference(u_kn, N_k)
    assert numpy.allclose(res.f_k, ref, atol=1e-8, rtol=0)


def test_matches_pymbar():
    pymbar = pytest.importorskip("pymbar")
    rng = numpy.random.default_rng(2)
    K, N = 3, 90
    u_kn = rng.normal(scale=1.5, size=(K, N))
    N_k = numpy.array([30, 30, 30])
    res = mbar(u_kn, N_k.astype(float), tol=1e-13)
    ref = pymbar.MBAR(u_kn, N_k, relative_tolerance=1e-13, maximum_iterations=100000).f_k
    assert numpy.allclose(res.f_k, ref - ref[0], atol=1e-8, rtol=0)


def test_single_state_uniform_weights():
    u = numpy.random.default_rng(3).normal(size=(1, 25))
    rw = reweight(u, numpy.array([25.0]), u[0])
    assert numpy.allclose(rw.weights, 1.0 / 25)
    assert numpy.allclose(rw.f, 0.0, atol=1e-12)
    assert numpy.allclose(rw.ess, 25.0)
    assert numpy.allclose(numpy.exp(rw.log_weights), rw.weights)


def test_overlap_distinguishes_identical_and_disconnected_states():
    N_k = numpy.array([2, 2, 0])
    identical = numpy.zeros((3, 4))
    disconnected = numpy.array([[0, 0, 1000, 1000], [1000, 1000, 0, 0], [0, 0, 0, 0]])
    for energies, expected, gap in (
        (identical, numpy.full((2, 2), 0.5), 1.0),
        (disconnected, numpy.eye(2), 0.0),
    ):
        diag = reweight(energies, N_k, energies[0], return_diagnostics=True)
        assert bool(diag.fit.converged)
        numpy.testing.assert_allclose(diag.overlap[:2, :2], expected)
        numpy.testing.assert_array_equal(diag.overlap[2, :], 0)
        numpy.testing.assert_array_equal(diag.overlap[:, 2], 0)
        assert float(diag.spectral_gap) == pytest.approx(gap, abs=1e-12)
        assert float(diag.reweighting.weights.sum()) == pytest.approx(1.0)


def test_diagnostics_expose_a_failed_fit():
    _, u_kn, N_k = _harmonic_problem([10] * 3)
    diag = reweight(u_kn, N_k, u_kn[0], maxiter=0, return_diagnostics=True)
    assert not bool(diag.fit.converged)
    assert int(diag.fit.iterations) == 0


def test_shift_invariances():
    x, u_kn, N_k = _harmonic_problem([300, 300, 300], seed=4)
    u_n = 0.5 * 3.0 * (x - 0.2) ** 2
    base = mbar(u_kn, N_k)
    rw = reweight(u_kn, N_k, u_n, f_k=base.f_k)

    # A constant c_k added to row k shifts f_k by c_k - c_0 and leaves the weights unchanged.
    c = numpy.array([0.7, -1.3, 2.1])
    shifted = mbar(u_kn + c[:, None], N_k)
    assert numpy.allclose(shifted.f_k, base.f_k + c - c[0], atol=1e-8)
    rw_shifted = reweight(u_kn + c[:, None], N_k, u_n)
    assert numpy.allclose(rw_shifted.weights, rw.weights, atol=1e-9)
    assert numpy.allclose(rw_shifted.f, rw.f - c[0], atol=1e-8)

    # A per-sample constant d_n added to every row and to the target leaves f_k and weights
    # unchanged, since it cancels between the numerator and the denominator.
    d = numpy.random.default_rng(5).normal(size=x.shape)
    again = mbar(u_kn + d[None, :], N_k)
    assert numpy.allclose(again.f_k, base.f_k, atol=1e-8)
    rw_d = reweight(u_kn + d[None, :], N_k, u_n + d)
    assert numpy.allclose(rw_d.weights, rw.weights, atol=1e-9)
    assert numpy.allclose(rw_d.f, rw.f, atol=1e-8)


def test_unsampled_state():
    n_k = [4000, 0, 4000]
    x, u_kn, N_k = _harmonic_problem(n_k)
    res = mbar(u_kn, N_k)
    assert bool(res.converged)
    assert numpy.all(numpy.isfinite(res.f_k))
    # standard error of order 1/sqrt(n) ~ 0.016; allow five of them
    assert abs(float(res.f_k[1]) - _analytic_f(KAPPAS)[1]) < 0.08
    rw = reweight(u_kn, N_k, u_kn[1], f_k=res.f_k)
    assert abs(float(rw.f) - _analytic_f(KAPPAS)[1]) < 0.08


def test_reweighting_mean():
    x, u_kn, N_k = _harmonic_problem([4000, 4000, 4000], seed=6)
    kt, ct = 3.0, 0.2
    u_n = BETA * 0.5 * kt * (x - ct) ** 2
    rw = reweight(u_kn, N_k, u_n)
    mean = float(numpy.sum(numpy.asarray(rw.weights) * x))
    # The target std is 1/sqrt(3) = 0.577; with ESS samples the error of the mean is
    # about 0.577/sqrt(ess). Allow five standard errors.
    ess = float(rw.ess)
    assert 500 < ess < len(x)
    assert abs(mean - ct) < 5 * 0.577 / numpy.sqrt(ess)
    assert numpy.isclose(float(numpy.sum(rw.weights)), 1.0)
    assert abs(float(rw.f) - 0.5 * numpy.log(kt / KAPPAS[0])) < 0.05


def test_convergence_report():
    _, u_kn, N_k = _harmonic_problem([500] * 3, seed=7)
    res = mbar(u_kn, N_k)
    assert bool(res.converged) and int(res.iterations) < 10_000
    assert float(res.residual) <= 1e-10
    short = mbar(u_kn, N_k, maxiter=1)
    assert not bool(short.converged)
    assert int(short.iterations) == 1


def test_jit():
    _, u_kn, N_k = _harmonic_problem([300] * 3, seed=8)
    jitted = jax.jit(mbar, static_argnames=("tol", "maxiter"))
    a = jitted(u_kn, N_k, tol=1e-10, maxiter=5000)
    b = mbar(u_kn, N_k, tol=1e-10, maxiter=5000)
    assert isinstance(a, MBARResult)
    assert numpy.allclose(a.f_k, b.f_k, atol=1e-10)
    assert int(a.iterations) == int(b.iterations)


def test_pool():
    rng = numpy.random.default_rng(9)
    samples = [
        np.asarray(rng.normal(CENTERS[k], 1 / numpy.sqrt(KAPPAS[k]), size=(200 + 50 * k, 1)))
        for k in range(3)
    ]

    def energy(k, xi):
        return BETA * 0.5 * KAPPAS[k] * np.sum((xi - CENTERS[k]) ** 2, axis=-1)

    def target(xi):
        return BETA * 0.5 * 3.0 * np.sum((xi - 0.1) ** 2, axis=-1)

    xi, rw = pool(samples, energy, target)
    assert isinstance(rw, Reweighting)
    assert xi.shape == (750, 1)
    N_k = np.asarray([len(s) for s in samples], dtype=float)
    u_kn = np.stack([energy(k, xi) for k in range(3)])
    manual = reweight(u_kn, N_k, target(xi))
    assert numpy.allclose(rw.weights, manual.weights, atol=1e-12)
    assert numpy.allclose(rw.f, manual.f, atol=1e-12)

    _, rw1 = pool(samples, energy, 1)
    assert numpy.allclose(rw1.weights, reweight(u_kn, N_k, u_kn[1]).weights, atol=1e-12)
