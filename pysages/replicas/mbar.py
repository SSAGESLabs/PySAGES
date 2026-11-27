# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Multistate Bennett acceptance ratio (MBAR) estimator.

Given samples pooled from :math:`K` thermodynamic states and the reduced energies
:math:`u_{kn}` of every sample in every state, MBAR estimates the reduced free energies
:math:`f_k` of all states as the solution of the self-consistent equations

.. math::
    f_i = -\\log \\sum_{n=1}^{N} \\frac{e^{-u_{in}}}
    {\\sum_{k=1}^{K} N_k \\, e^{f_k - u_{kn}}},

and gives the weights needed to reweight the pooled samples to any other state, sampled or not.
All sums are evaluated in log space. The equations are solved by Newton's method on a convex
objective (default) or by self-consistent iteration; see :func:`mbar`.

Reference: M. R. Shirts and J. D. Chodera, J. Chem. Phys. 129, 124105 (2008),
doi:10.1063/1.2978177.
"""

import jax
from jax import numpy as np
from jax.scipy.special import logsumexp

from pysages.typing import Callable, JaxArray, NamedTuple, Optional, Sequence, Union


class MBARResult(NamedTuple):
    """
    Solution of the MBAR equations.

    f_k: JaxArray
        Reduced free energies of the `K` states, with `f_k[0] = 0`.

    log_denominator_n: JaxArray
        `logsumexp_k(log N_k + f_k - u_kn)` for each of the `N` pooled samples.

    converged: JaxArray
        Boolean, whether the residual is within the tolerance.

    iterations: JaxArray
        Number of iterations performed.

    residual: JaxArray
        Final residual of the solver: the relative self-consistency error for ``"newton"``, the
        largest change of `f_k` in the last iteration for ``"self-consistent"``.
    """

    f_k: JaxArray
    log_denominator_n: JaxArray
    converged: JaxArray
    iterations: JaxArray
    residual: JaxArray


class Reweighting(NamedTuple):
    """
    Reweighting of the pooled samples to a target state.

    weights: JaxArray
        Normalized weights of the `N` samples (they sum to one).

    log_weights: JaxArray
        Logarithm of `weights`.

    f: JaxArray
        Reduced free energy of the target state relative to state 0.

    ess: JaxArray
        Kish effective sample size, `(sum w)^2 / sum w^2`.
    """

    weights: JaxArray
    log_weights: JaxArray
    f: JaxArray
    ess: JaxArray


class ReweightingDiagnostics(NamedTuple):
    """Target weights, solver result and overlap of the sampled states.

    ``overlap[i, j]`` is the mean responsibility for state ``j`` under the MBAR estimate
    of state ``i``. Unsampled states have zero rows and columns. The spectral gap is
    near zero for disconnected or weakly connected sampled states, even when the
    solver converges.
    """

    reweighting: Reweighting
    fit: MBARResult
    overlap: JaxArray
    spectral_gap: JaxArray


SOLVERS = ("newton", "self-consistent")

#: Largest Newton step, in units of the reduced free energy (a trust region for cold starts).
_MAX_STEP = 20.0


def _log_denominator(u_kn, N_k, f_k):
    # `b=N_k` makes states with `N_k = 0` drop out without producing NaNs.
    return logsumexp(f_k[:, None] - u_kn, axis=0, b=N_k[:, None])


def _self_consistent_update(u_kn, N_k, f_k):
    return -logsumexp(-u_kn - _log_denominator(u_kn, N_k, f_k)[None, :], axis=1)


def _self_consistent(u_kn, N_k, f0, tol, maxiter):
    def update(f):
        f_new = _self_consistent_update(u_kn, N_k, f)
        return f_new - f_new[0]

    def cond(state):
        _, it, res = state
        return (res > tol) & (it < maxiter)

    def body(state):
        f, it, _ = state
        f_new = update(f)
        return f_new, it + 1, np.max(np.abs(f_new - f))

    return jax.lax.while_loop(cond, body, (f0 - f0[0], 0, np.asarray(np.inf, u_kn.dtype)))


def _newton(u_kn, N_k, f0, tol, maxiter):
    # Newton's method on the convex objective
    #     L(f) = sum_n log sum_k N_k exp(f_k - u_kn) - sum_k N_k f_k,
    # whose stationary points are the solutions of the MBAR equations. Its gradient is
    # g_k = sum_n P_kn - N_k and its Hessian H = diag(sum_n P_kn) - P P^T, with
    # P_kn = N_k exp(f_k - u_kn) / sum_m N_m exp(f_m - u_mn). H is singular along the constant
    # shift of f (and along every unsampled state), so the free energy of the first sampled
    # state is held fixed and unsampled states are left out of the Newton system; their free
    # energies follow from the solution in closed form at the end.
    K = u_kn.shape[0]
    dtype = u_kn.dtype
    eye = np.eye(K, dtype=dtype)
    sampled = N_k > 0
    reference = np.argmax(sampled)
    free = sampled & (np.arange(K) != reference)
    free_pairs = free[:, None] & free[None, :]
    log_N = np.log(np.where(sampled, N_k, 1))
    scale = np.where(sampled, N_k, 1)

    def evaluate(f):
        log_den = _log_denominator(u_kn, N_k, f)
        log_P = log_N[:, None] + f[:, None] - u_kn - log_den[None, :]
        P = np.where(sampled[:, None], np.exp(log_P), 0)
        gradient = np.where(sampled, np.sum(P, axis=1) - N_k, 0)
        residual = np.max(np.abs(gradient) / scale)
        return np.sum(log_den) - np.dot(N_k, f), P, gradient, residual

    def newton_direction(P, gradient):
        H = np.where(free_pairs, np.diag(np.sum(P, axis=1)) - P @ P.T, eye)
        # Levenberg damping: H is only semidefinite far from the solution.
        damping = 1e-9 * np.max(np.where(free, np.diag(H), 0)) + 1e-12
        step = np.linalg.solve(H + damping * eye, np.where(free, gradient, 0))
        step = np.where(free, step, 0)
        largest = np.max(np.abs(step))
        return np.where(largest > _MAX_STEP, step * (_MAX_STEP / largest), step)

    def backtrack(f, objective, step):
        # Halve the step until the objective does not increase (or the step is negligible).
        def cond(state):
            t, _, value = state
            accepted = value <= objective + 1e-12 * np.abs(objective)
            return ~accepted & (t > 1e-8)

        def body(state):
            t, _, _ = state
            t = t / 2
            f_new = f - t * step
            return t, f_new, evaluate(f_new)[0]

        f_new = f - step
        _, f_new, value = jax.lax.while_loop(
            cond, body, (np.asarray(1.0, dtype), f_new, evaluate(f_new)[0])
        )
        return f_new, value

    def cond(state):
        _, _, _, _, it, res = state
        return (res > tol) & (it < maxiter)

    def body(state):
        f, objective, P, gradient, it, _ = state
        f_newton, value_newton = backtrack(f, objective, newton_direction(P, gradient))
        # Fallback: a self-consistent update (in the same gauge), taken when it lowers the
        # objective more than the damped Newton step (or when the Newton step is not finite).
        f_sc = _self_consistent_update(u_kn, N_k, f)
        f_sc = f_sc - f_sc[reference] + f[reference]
        value_sc = evaluate(f_sc)[0]
        use_newton = np.isfinite(value_newton) & ~(value_sc < value_newton)
        f_new = np.where(use_newton, f_newton, f_sc)
        objective, P, gradient, res = evaluate(f_new)
        return f_new, objective, P, gradient, it + 1, res

    f0 = f0 - f0[reference]
    objective, P, gradient, res = evaluate(f0)
    f, *_, it, res = jax.lax.while_loop(cond, body, (f0, objective, P, gradient, 0, res))
    # Free energies of unsampled states (and the gauge f_0 = 0).
    f = np.where(sampled, f, _self_consistent_update(u_kn, N_k, f))
    return f - f[0], it, res


def mbar(
    u_kn: JaxArray,
    N_k: JaxArray,
    f_k: Optional[JaxArray] = None,
    *,
    tol: float = 1e-10,
    maxiter: int = 10_000,
    solver: str = "newton",
) -> MBARResult:
    """
    Solve the MBAR equations.

    Parameters
    ----------
    u_kn: JaxArray
        Array of shape `(K, N)` with the reduced energy of each of the `N` pooled samples in
        each of the `K` states. The samples need not be ordered by the state that generated them.

    N_k: JaxArray
        Array of shape `(K,)` with the number of samples drawn from each state. Entries may be
        zero, in which case the free energy of that state is still estimated.

    f_k: Optional[JaxArray]
        Initial guess for the reduced free energies. Defaults to zeros.

    tol: float
        Convergence threshold on the residual (see `solver`). Static when jitting.

    maxiter: int
        Maximum number of iterations. Static when jitting.

    solver: str
        Static when jitting.

        - ``"newton"`` (default): Newton's method on the convex MBAR objective (Shirts and
          Chodera, Eq. C6), with the free energy of the first sampled state held fixed,
          Levenberg damping, a trust region of 20, a backtracking line search, and at every
          iteration a self-consistent update taken instead when it lowers the objective more
          (as in pymbar's adaptive solver). The residual is the relative self-consistency error
          `max_k |sum_n P_kn - N_k| / N_k` over the sampled states at the returned `f_k`. It
          typically converges in a few iterations, also where the states overlap poorly.
        - ``"self-consistent"``: the self-consistent iteration of the equations above. The
          residual is the largest change of `f_k` in the last iteration. Simple, but it can
          need many thousands of iterations when the states overlap poorly.

    Returns
    -------
    MBARResult
    """
    if solver not in SOLVERS:
        raise ValueError(f"Unknown solver {solver!r}; choose one of {SOLVERS}")
    u_kn = np.asarray(u_kn, dtype=float)
    N_k = np.asarray(N_k, dtype=u_kn.dtype)
    f0 = np.zeros(u_kn.shape[0], dtype=u_kn.dtype) if f_k is None else np.asarray(f_k, u_kn.dtype)
    run = _newton if solver == "newton" else _self_consistent
    f, it, res = run(u_kn, N_k, f0, tol, maxiter)
    return MBARResult(f, _log_denominator(u_kn, N_k, f), res <= tol, it, res)


def reweight(
    u_kn: JaxArray,
    N_k: JaxArray,
    u_n: JaxArray,
    f_k: Optional[JaxArray] = None,
    *,
    return_diagnostics: bool = False,
    **mbar_kwargs,
) -> Union[Reweighting, ReweightingDiagnostics]:
    """
    Weights of the pooled samples for a target state.

    Parameters
    ----------
    u_kn: JaxArray
        Reduced energies of the pooled samples in the `K` sampled states, shape `(K, N)`.

    N_k: JaxArray
        Number of samples drawn from each state, shape `(K,)`.

    u_n: JaxArray
        Reduced energies of the pooled samples in the target state, shape `(N,)`. The target
        may be one of the sampled states or an unsampled one.

    f_k: Optional[JaxArray]
        Reduced free energies of the sampled states. If `None`, they are computed with `mbar`.

    return_diagnostics: bool
        Return the solver result and sampled-state overlap alongside the weights. Requires
        solving MBAR inside this call (`f_k=None`). Static when jitting.

    **mbar_kwargs
        Passed to `mbar` (`tol`, `maxiter` and `solver`).

    Returns
    -------
    Reweighting or ReweightingDiagnostics
    """
    u_kn = np.asarray(u_kn, dtype=float)
    N_k = np.asarray(N_k, dtype=u_kn.dtype)
    u_n = np.asarray(u_n, dtype=u_kn.dtype)
    if f_k is None:
        fit = mbar(u_kn, N_k, **mbar_kwargs)
        log_denominator_n = fit.log_denominator_n
    else:
        if return_diagnostics:
            raise ValueError("Diagnostics require solving MBAR with f_k=None")
        log_denominator_n = _log_denominator(u_kn, N_k, np.asarray(f_k, dtype=u_kn.dtype))
    log_w = -u_n - log_denominator_n
    log_norm = logsumexp(log_w)
    log_weights = log_w - log_norm
    weights = np.exp(log_weights)
    ess = 1.0 / np.sum(weights**2)
    result = Reweighting(weights, log_weights, -log_norm, ess)
    if not return_diagnostics:
        return result

    log_counts = np.where(N_k > 0, np.log(N_k), -np.inf)
    responsibilities = np.exp(log_counts[:, None] + fit.f_k[:, None] - u_kn - log_denominator_n)
    gram = responsibilities @ responsibilities.T
    safe_counts = np.where(N_k > 0, N_k, 1)
    overlap = gram / safe_counts[:, None]
    roots = np.sqrt(safe_counts)
    similar = gram / (roots[:, None] * roots[None, :])
    second = np.linalg.eigvalsh(similar)[-2] if N_k.size > 1 else 0.0
    gap = np.clip(1.0 - second, 0.0, 1.0)
    return ReweightingDiagnostics(result, fit, overlap, gap)


def pool(
    samples: Sequence[JaxArray],
    reduced_energy: Callable,
    target: Union[int, Callable],
    **mbar_kwargs,
) -> tuple[JaxArray, Union[Reweighting, ReweightingDiagnostics]]:
    """
    Pool collective-variable samples from several states and reweight them to a target.

    Parameters
    ----------
    samples: Sequence[JaxArray]
        `K` arrays of shape `(n_k, ...)` with the samples drawn from each state.

    reduced_energy: Callable
        `reduced_energy(k, xi)` returns the reduced energy, shape `(n,)`, of state `k` for a
        batch `xi` of samples.

    target: Union[int, Callable]
        Index of a sampled state, or a callable `u(xi)` giving the reduced energy of the target
        for a batch of samples.

    **mbar_kwargs
        Passed through to `reweight`, including `return_diagnostics`.

    Returns
    -------
    Tuple with the concatenated samples and their reweighting to the target.
    """
    samples = [np.asarray(x) for x in samples]
    xi = np.concatenate(samples, axis=0)
    N_k = np.asarray([len(x) for x in samples], dtype=float)
    u_kn = np.stack([np.asarray(reduced_energy(k, xi)) for k in range(len(samples))])
    u_n = np.asarray(target(xi)) if callable(target) else u_kn[target]
    return xi, reweight(u_kn, N_k, u_n, **mbar_kwargs)
