# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""Newton solver of `pysages.replicas.mbar`: agreement, hard cases, empty states."""

import jax
import numpy
import pytest
from scipy.special import logsumexp

import pysages  # noqa: F401  (enables 64-bit precision)
from pysages.replicas.mbar import SOLVERS, mbar, reweight

FOURWELL_ALPHAS = numpy.array([0.5, 0.25, 0.1, 0.05])


def _fourwell_problem(seed, population="x", d=100, n=250):
    """Reduced potentials of a four-level VESPER ladder in d dimensions.

    The CV variable G = |s|^2 / 2 is drawn exactly from exp(-a_j G) at each level j; the physical
    walkers have u_j = -(1 - a_j) G and the auxiliary walkers u_j = a_j G. The levels overlap
    poorly at d = 100, where the self-consistent iteration needs many thousands of iterations.
    """
    rng = numpy.random.default_rng(seed)
    g = numpy.concatenate(
        [
            0.5 * numpy.sum((rng.standard_normal((n, d)) / a**0.5) ** 2, axis=1)
            for a in FOURWELL_ALPHAS
        ]
    )
    coef = -(1.0 - FOURWELL_ALPHAS) if population == "x" else FOURWELL_ALPHAS
    return coef[:, None] * g[None, :], numpy.full(len(FOURWELL_ALPHAS), float(n))


def _reference_newton(u_kn, N_k, target, tol=1e-10, max_iter=2000):
    """NumPy transcription of the damped Newton solver used for the d = 100 four-well runs
    (gauge f_target = 0, Levenberg damping, trust region of 20, backtracking). Returns the
    normalized weights of the samples for state `target` and the final relative residual."""
    n = N_k
    logn = numpy.log(n)
    K = len(n)
    free = numpy.array([m for m in range(K) if m != target])
    f = numpy.zeros(K)

    def parts(f):
        A = logn[:, None] + f[:, None] - u_kn
        logden = logsumexp(A, axis=0)
        return logden.sum() - (n * f).sum(), numpy.exp(A - logden[None, :])

    L, P = parts(f)
    res = numpy.inf
    for _ in range(max_iter):
        g = P.sum(1) - n
        res = float((numpy.abs(g) / n).max())
        if res < tol:
            break
        H = (numpy.diag(P.sum(1)) - P @ P.T)[free][:, free]
        lam = 1e-9 * float(H.diagonal().max()) + 1e-12
        step = numpy.zeros_like(f)
        step[free] = numpy.linalg.solve(H + lam * numpy.eye(len(free)), g[free])
        big = float(numpy.abs(step).max())
        if big > 20.0:
            step = step * (20.0 / big)
        t = 1.0
        while True:
            fn = f - t * step
            Ln, Pn = parts(fn)
            if Ln <= L + 1e-12 * abs(L) or t < 1e-8:
                break
            t *= 0.5
        f, L, P = fn, Ln, Pn
    logden = logsumexp(logn[:, None] + f[:, None] - u_kn, axis=0)
    log_w = -u_kn[target] - logden
    return numpy.exp(log_w - logsumexp(log_w)), res


def _harmonic(n_k, kappas, centers, seed):
    rng = numpy.random.default_rng(seed)
    x = numpy.concatenate(
        [rng.normal(c, 1.0 / numpy.sqrt(k), size=n) for k, c, n in zip(kappas, centers, n_k)]
    )
    u_kn = numpy.stack([0.5 * k * (x - c) ** 2 for k, c in zip(kappas, centers)])
    return u_kn, numpy.asarray(n_k, dtype=float)


def _self_consistency(u_kn, N_k, f_k):
    """Largest relative error of the MBAR equations over the sampled states."""
    f_k = numpy.asarray(f_k)
    logden = logsumexp(f_k[:, None] - u_kn, axis=0, b=N_k[:, None])
    expected = numpy.exp(logsumexp(f_k[:, None] - u_kn - logden[None, :], axis=1)) * N_k
    sampled = N_k > 0
    return float(numpy.max(numpy.abs(expected[sampled] - N_k[sampled]) / N_k[sampled]))


def test_default_and_options():
    assert SOLVERS == ("newton", "self-consistent")
    u_kn, N_k = _harmonic([50, 50], [1.0, 2.0], [0.0, 0.3], seed=0)
    default = mbar(u_kn, N_k)
    newton = mbar(u_kn, N_k, solver="newton")
    assert numpy.array_equal(default.f_k, newton.f_k)
    with pytest.raises(ValueError, match="solver"):
        mbar(u_kn, N_k, solver="bogus")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_agrees_with_self_consistent(seed):
    rng = numpy.random.default_rng(seed)
    u_kn = rng.normal(scale=2.0, size=(4, 80))
    N_k = numpy.array([30.0, 20.0, 20.0, 10.0])
    sc = mbar(u_kn, N_k, tol=1e-13, solver="self-consistent")
    nt = mbar(u_kn, N_k, tol=1e-12, solver="newton")
    assert bool(sc.converged) and bool(nt.converged)
    assert int(nt.iterations) < 20
    assert float(nt.residual) <= 1e-12
    assert nt.f_k[0] == 0.0
    numpy.testing.assert_allclose(nt.f_k, sc.f_k, atol=1e-10, rtol=0)
    numpy.testing.assert_allclose(nt.log_denominator_n, sc.log_denominator_n, atol=1e-10, rtol=0)

    u_kn, N_k = _harmonic([400, 300, 200], [1.0, 2.0, 4.0], [0.0, 0.5, -0.3], seed)
    sc = mbar(u_kn, N_k, tol=1e-13, solver="self-consistent")
    nt = mbar(u_kn, N_k, solver="newton")
    assert bool(sc.converged) and bool(nt.converged)
    numpy.testing.assert_allclose(nt.f_k, sc.f_k, atol=1e-10, rtol=0)


@pytest.mark.parametrize("population", ["x", "z"])
@pytest.mark.parametrize("seed", [0, 1])
def test_fourwell_d100_matches_reference_newton(seed, population):
    u_kn, N_k = _fourwell_problem(seed, population)
    res = mbar(u_kn, N_k)
    assert bool(res.converged)
    assert int(res.iterations) < 50
    assert _self_consistency(u_kn, N_k, res.f_k) < 1e-9
    for target in range(len(N_k)):
        expected, ref_res = _reference_newton(u_kn, N_k, target)
        assert ref_res < 1e-10
        w = numpy.asarray(reweight(u_kn, N_k, u_kn[target], f_k=res.f_k).weights)
        numpy.testing.assert_allclose(w, expected, rtol=1e-7, atol=1e-14)


def test_fourwell_d100_self_consistent_is_slow():
    # The reason Newton is the default: on this shape the self-consistent iteration stops on a
    # small change of f_k while the equations are far from solved, or runs out of iterations.
    u_kn, N_k = _fourwell_problem(0, "x")
    sc = mbar(u_kn, N_k, solver="self-consistent", maxiter=2000)
    assert not bool(sc.converged)
    assert _self_consistency(u_kn, N_k, sc.f_k) > 1e-6


def test_fourwell_d100_matches_pymbar():
    pymbar = pytest.importorskip("pymbar")
    u_kn, N_k = _fourwell_problem(2, "z")
    res = mbar(u_kn, N_k)
    ref = pymbar.MBAR(u_kn, N_k.astype(int), relative_tolerance=1e-12, solver_protocol="robust")
    numpy.testing.assert_allclose(res.f_k, ref.f_k - ref.f_k[0], rtol=1e-8, atol=1e-8)


def test_poor_overlap():
    # Three narrow umbrellas whose neighbours overlap only in their far tails.
    u_kn, N_k = _harmonic([300, 300, 300], [25.0, 25.0, 25.0], [0.0, 1.0, 2.0], seed=3)
    res = mbar(u_kn, N_k)
    assert bool(res.converged)
    assert numpy.all(numpy.isfinite(res.f_k))
    assert _self_consistency(u_kn, N_k, res.f_k) < 1e-9
    for target in range(3):
        expected, _ = _reference_newton(u_kn, N_k, target)
        w = numpy.asarray(reweight(u_kn, N_k, u_kn[target], f_k=res.f_k).weights)
        numpy.testing.assert_allclose(w, expected, rtol=1e-7, atol=1e-14)
    sc = mbar(u_kn, N_k, solver="self-consistent", maxiter=500)
    assert int(sc.iterations) == 500 or _self_consistency(u_kn, N_k, sc.f_k) > 1e-9


def test_disjoint_states_stay_finite():
    # No overlap at all: the free energies are not determined, but the solver must neither
    # produce NaNs nor claim more than it found.
    u_kn, N_k = _harmonic([100, 100], [400.0, 400.0], [0.0, 10.0], seed=4)
    res = mbar(u_kn, N_k, maxiter=200)
    assert numpy.all(numpy.isfinite(res.f_k))
    assert numpy.all(numpy.isfinite(res.log_denominator_n))
    assert numpy.isfinite(float(res.residual))


@pytest.mark.parametrize("empty", [0, 1, 3])
def test_empty_state(empty):
    kappas, centers = [1.0, 2.0, 4.0, 3.0], [0.0, 0.5, -0.3, 0.2]
    n_k = [600, 600, 600, 600]
    n_k[empty] = 0
    u_kn, N_k = _harmonic(n_k, kappas, centers, seed=5)
    sc = mbar(u_kn, N_k, tol=1e-13, solver="self-consistent")
    nt = mbar(u_kn, N_k)
    assert bool(sc.converged) and bool(nt.converged)
    assert nt.f_k[0] == 0.0
    numpy.testing.assert_allclose(nt.f_k, sc.f_k, atol=1e-9, rtol=0)
    expected = 0.5 * numpy.log(numpy.asarray(kappas) / kappas[0])
    assert numpy.max(numpy.abs(numpy.asarray(nt.f_k) - expected)) < 0.15


def test_cold_start_far_from_solution():
    # A bad initial guess exercises the trust region, the line search and the fallback.
    u_kn, N_k = _harmonic([200, 200, 200], [1.0, 2.0, 4.0], [0.0, 0.5, -0.3], seed=6)
    good = mbar(u_kn, N_k)
    for f0 in ([0.0, 500.0, -500.0], [0.0, -1e4, 1e4]):
        res = mbar(u_kn, N_k, numpy.asarray(f0))
        assert bool(res.converged)
        numpy.testing.assert_allclose(res.f_k, good.f_k, atol=1e-9, rtol=0)


def test_warm_start_and_iteration_report():
    u_kn, N_k = _fourwell_problem(3, "x")
    res = mbar(u_kn, N_k)
    again = mbar(u_kn, N_k, res.f_k)
    assert int(again.iterations) == 0 and bool(again.converged)
    numpy.testing.assert_array_equal(again.f_k, res.f_k)
    short = mbar(u_kn, N_k, maxiter=1)
    assert int(short.iterations) == 1 and not bool(short.converged)


def test_single_state():
    u = numpy.random.default_rng(7).normal(size=(1, 30))
    res = mbar(u, numpy.array([30.0]))
    assert bool(res.converged) and int(res.iterations) == 0
    assert res.f_k[0] == 0.0


def test_jit_newton():
    u_kn, N_k = _fourwell_problem(4, "z")
    jitted = jax.jit(mbar, static_argnames=("tol", "maxiter", "solver"))
    a = jitted(u_kn, N_k, tol=1e-10, maxiter=100, solver="newton")
    b = mbar(u_kn, N_k, tol=1e-10, maxiter=100, solver="newton")
    numpy.testing.assert_allclose(a.f_k, b.f_k, atol=1e-10, rtol=0)
    assert int(a.iterations) == int(b.iterations)
    assert bool(a.converged)
