# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

import jax
import numpy
from jax import checkpoint, grad
from jax import numpy as np
from jax import random, value_and_grad, vmap
from jax.lax import cond, fori_loop, stop_gradient, while_loop
from jax.scipy.special import logsumexp

from pysages.ml.utils import pack, unpack

from .objectives import (
    _resolve_reg_anneal_multipliers,
    _vesper_base_term,
    build_objective_function,
)
from .optimizers import _rebase_raw_optimizer_state, build_minibatch
from .state import (
    FitOutput,
    NNData,
    SingleEpochFitOutput,
    SNISDiagnostics,
    SNISFitOutput,
    zero_snis_diagnostics,
)


def build_minibatch_fitting_function(
    model,
    optimizer,
    max_iters,
    xi_batch_size,
    si_batch_size,
):
    """
    Builds a ``fori_loop`` minibatch trainer that gathers its batches from a pool by index.

    The caller holds one padded pool per ensemble on device and a ``(K_actual, b)`` integer
    array of row indices, obtained from a single shuffle without replacement. Each step reads its
    minibatch as ``pool[idx[step]]``.

    All shapes are concrete Python ints at trace time.
    """
    assert (
        isinstance(xi_batch_size, int) and xi_batch_size > 0
    ), f"xi_batch_size must be a positive int, got {xi_batch_size}"
    assert (
        isinstance(si_batch_size, int) and si_batch_size > 0
    ), f"si_batch_size must be a positive int, got {si_batch_size}"

    init_opt, step_fn, get_packed_params, extract_flat_params = build_minibatch(optimizer, model)

    objective = build_objective_function(model, optimizer.loss, optimizer.reg)
    grad_objective = grad(objective)  # grad w.r.t. first arg (packed params)

    _n_steps = int(max_iters)
    _xi_batch_w = np.full((int(xi_batch_size),), 1.0 / float(xi_batch_size), dtype=np.float32)
    _si_batch_w = np.full((int(si_batch_size),), 1.0 / float(si_batch_size), dtype=np.float32)

    def fit_minibatch(
        xi_pool,
        si_pool,
        xi_pool_weights,
        si_pool_weights,
        xi_idx,
        si_idx,
        opt_state,
        reg_anneal,
        step_offset,
    ):
        """
        Pool-plus-index minibatch trainer.

        xi_pool : (MAX_POOL_XI, D)  padded pool, zeros beyond n_valid
        si_pool : (MAX_POOL_SI, D)  padded pool, zeros beyond n_valid
        xi_pool_weights : (MAX_POOL_XI,)  0.0 for padded rows
        si_pool_weights : (MAX_POOL_SI,)  0.0 for padded rows
        xi_idx : (K_actual, b_x)  int32 index array into xi_pool
        si_idx : (K_actual, b_s)  int32 index array into si_pool
        opt_state : optimizer state (never None)
        reg_anneal : (3,) regularization anneal multipliers
        step_offset : int — global optimizer step count at epoch start
        """

        def body_fn(local_step, opt_st):
            xi_batch = xi_pool[xi_idx[local_step]]  # (b_x, D)
            si_batch = si_pool[si_idx[local_step]]  # (b_s, D)
            xi_w = _xi_batch_w  # (b_x,)
            si_w = _si_batch_w  # (b_s,)

            current_params = get_packed_params(opt_st)
            pooled_grad = grad_objective(
                current_params,
                (xi_batch, xi_w, reg_anneal),
                (si_batch, si_w, reg_anneal),
            )

            global_step = step_offset + local_step
            opt_st = step_fn(opt_st, pooled_grad, global_step)
            return opt_st

        final_opt_state = fori_loop(0, _n_steps, body_fn, opt_state)
        return FitOutput(extract_flat_params(final_opt_state), final_opt_state, _n_steps)

    return fit_minibatch, init_opt


# ---------------------------------------------------------------------------
# Full-batch SNIS fitting function
# ---------------------------------------------------------------------------


def _compute_snis_forward_terms(
    model_apply,
    params,
    pool,
    pool_weights,
    G_ref,
    replica_ids,
    n_replicas,
    log_weight_sign,
):
    """Compute one full-batch SNIS forward pass from the current parameters.

    Parameters
    ----------
    model_apply : callable
        ``model.apply(params, x) -> (N, 1)``
    params : pytree
        Current model parameters.
    pool : (M, D)
        Padded sample pool.
    pool_weights : (M,)
        Pool weights (0.0 for padded rows).
    G_ref : (M,)
        ``G_{theta_ref}(pool)`` — frozen reference energies.
    replica_ids : (M,)  int32
        Replica index for each pool row (0-based).
    n_replicas : int
        Static number of replicas (for the boolean mask).
    log_weight_sign : (M,)  float32
        Per-sample coefficient: ``(1 - alpha_r)`` for x-pool,
        ``-alpha_r`` for s-pool.  Precomputed on host.

    Returns
    -------
    snis_weights : (M,) float32
        Detached, normalized SNIS weights multiplied by pool weights.
    ess_per_replica : (R,) float32
        Raw per-replica ESS counts.
    current_energies : (M,) float32
        ``G_theta(pool)`` at the current params.
    log_w_raw : (M,) float32
        Unmasked raw log-weight tensor used by SNIS.
    is_valid : (M,) bool
        Valid-row mask from pool weights.
    """
    current_energies = model_apply(params, pool).reshape(-1)  # (M,)
    log_w_raw = log_weight_sign * (current_energies - G_ref)

    # Mask padded rows to -inf so they don't contribute to softmax.
    is_valid = pool_weights > 0.0
    log_w = np.where(is_valid, log_w_raw, np.asarray(-1e30, dtype=log_w_raw.dtype))

    if n_replicas == 1:
        # --- Single-replica fast path: direct softmax, no (R, M) masks ---
        max_lw = np.max(log_w)
        shifted = log_w - max_lw
        exp_shifted = np.exp(shifted) * is_valid.astype(log_w.dtype)
        sum_exp = np.maximum(np.sum(exp_shifted), np.asarray(1e-30, dtype=log_w.dtype))
        bar_w = exp_shifted / sum_exp  # (M,)
        ess_per_replica = np.asarray(1.0, dtype=np.float32) / np.maximum(
            np.sum(bar_w**2), np.asarray(1e-30, dtype=np.float32)
        )
        ess_per_replica = ess_per_replica.reshape(1)  # (1,) to match multi-replica shape
        bar_w_detached = stop_gradient(bar_w)
        replica_weight_total = np.sum(pool_weights)
        snis_weights = bar_w_detached * replica_weight_total
    else:
        # --- Multi-replica path: (R, M) boolean mask + dense vectorized math ---
        replica_mask = np.arange(n_replicas)[:, None] == replica_ids[None, :]  # (R, M) bool
        replica_mask_f = replica_mask.astype(log_w.dtype)  # (R, M) float

        # Max per replica (for numerical stability).
        masked_log_w = np.where(
            replica_mask, log_w[None, :], np.asarray(-1e30, dtype=log_w.dtype)
        )  # (R, M)
        max_per_replica = np.max(masked_log_w, axis=1)  # (R,)

        # Shifted log weights.
        # Mask before exp: an inactive rung has max=-1e30, so exponentiating
        # another rung's finite log weight first would form inf * 0 below.
        shifted = np.where(
            replica_mask & is_valid[None, :],
            log_w[None, :] - max_per_replica[:, None],
            np.asarray(-1e30, dtype=log_w.dtype),
        )  # (R, M)
        exp_shifted = np.exp(shifted) * replica_mask_f  # (R, M)
        sum_exp = np.sum(exp_shifted, axis=1, keepdims=True)  # (R, 1)

        # Normalized weights per replica: bar_w[r, j] = exp(shifted) / sum_exp
        bar_w_matrix = exp_shifted / np.maximum(
            sum_exp, np.asarray(1e-30, dtype=log_w.dtype)
        )  # (R, M)

        # Collapse to (M,) by selecting the row matching each sample's replica.
        bar_w = np.sum(bar_w_matrix * replica_mask_f, axis=0)  # (M,)

        # ESS per replica: ESS_r = 1 / sum_j (bar_w_j)^2
        bar_w_sq = bar_w_matrix**2
        sum_sq = np.sum(bar_w_sq, axis=1)  # (R,)
        ess_per_replica = np.asarray(1.0, dtype=np.float32) / np.maximum(
            sum_sq, np.asarray(1e-30, dtype=np.float32)
        )

        # CRITICAL: detach the normalized weights before they enter the loss.
        bar_w_detached = stop_gradient(bar_w)

        # final_w[j] = bar_w[j] * (sum of pool_weights in replica r)
        # Because sum(pool_w over r) = w_r, and bar_w sums to 1 within r.
        replica_weight_totals = np.sum(replica_mask_f * pool_weights[None, :], axis=1)  # (R,)
        per_sample_replica_weight = np.sum(
            replica_mask_f * replica_weight_totals[:, None], axis=0
        )  # (M,)
        snis_weights = bar_w_detached * per_sample_replica_weight

    return snis_weights, ess_per_replica, current_energies, log_w_raw, is_valid


def build_fullbatch_snis_fitting_function(
    model,
    optimizer,
    max_iters,
    n_replicas,
    *,
    snis_delta_x=-1.0,
    snis_delta_s=-1.0,
    snis_delta_x_hard=-1.0,
    snis_delta_s_hard=-1.0,
    snis_logw_quantile_x=0.95,
    snis_logw_quantile_s=0.95,
    snis_ess_threshold_x=-1.0,
    snis_ess_threshold_s=-1.0,
    soft_clip_active=False,
    cautious_active=False,
    center_log_weights=False,
    max_backtracks=0,
):
    """Builds the full-batch inner loop of the self-normalized importance-sampling (SNIS) fit.

    - Each inner step evaluates the entire pool.
    - The SNIS weights are recomputed at every step from the current parameters, relative to the
      reference energies computed once before the loop, and are detached from the gradient.
    - Overlap control only ends the reuse of the stale batch: a high quantile of the absolute log
      weights is the primary control, their maximum is a hard stop and the effective sample size
      is a secondary one.
    - The regularizers (mean-gradient, ISM, Sobolev) use the same detached weights and are gated
      at runtime.

    Parameters
    ----------
    model : Model
        Neural network model.
    optimizer : JaxOptimizer
        Optimizer with loss and reg attributes.
    max_iters : int
        K_requested — maximum number of full-batch gradient steps.
    n_replicas : int
        Number of replicas (static, for per-replica normalization).
    soft_clip_active : bool
        Replace the binary soft-trust stop by 1/q^2 step scaling.
    cautious_active : bool
        Apply the cautious (descent-aligned) mask to the realized step.
    center_log_weights : bool
        Remove the per-population log mean weight before applying the log-weight bounds.
    max_backtracks : int
        If positive, check the proposal and try up to this many halvings of its displacement.
    """
    init_opt, step_fn, get_packed_params, extract_flat_params = build_minibatch(optimizer, model)

    # The energies G_theta(pool) are computed once per step. They feed the weight normalizer, whose
    # output is detached, and the same energies multiply those weights in the loss
    #     sum(snis_w_xi * G_xi) - sum(snis_w_si * G_si),
    # so the gradient flows through G_xi and G_si only.

    _K = int(max_iters)
    _R = int(n_replicas)
    _delta_x = np.asarray(float(snis_delta_x), dtype=np.float32)
    _delta_s = np.asarray(float(snis_delta_s), dtype=np.float32)
    _delta_x_hard = np.asarray(float(snis_delta_x_hard), dtype=np.float32)
    _delta_s_hard = np.asarray(float(snis_delta_s_hard), dtype=np.float32)
    _ess_thresh_x = np.asarray(float(snis_ess_threshold_x), dtype=np.float32)
    _ess_thresh_s = np.asarray(float(snis_ess_threshold_s), dtype=np.float32)
    _quantile_x = np.asarray(float(snis_logw_quantile_x), dtype=np.float32)
    _quantile_s = np.asarray(float(snis_logw_quantile_s), dtype=np.float32)
    _enable_tqx = np.asarray(float(snis_delta_x) >= 0.0)
    _enable_tqs = np.asarray(float(snis_delta_s) >= 0.0)
    _enable_thx = np.asarray(float(snis_delta_x_hard) >= 0.0)
    _enable_ths = np.asarray(float(snis_delta_s_hard) >= 0.0)
    _enable_ex = np.asarray(float(snis_ess_threshold_x) >= 0.0)
    _enable_es = np.asarray(float(snis_ess_threshold_s) >= 0.0)

    # Build L2 penalty function at build time.  When disabled (_l2_coeff==0),
    # _l2_penalty is a lambda returning a concrete 0.0 scalar — no unpack,
    # no sum, no wasted compute inside the JIT body.
    _l2_coeff = 0.0
    if hasattr(optimizer, "reg") and optimizer.reg is not None:
        from .objectives import L2Regularization as _L2Reg

        if isinstance(optimizer.reg, _L2Reg) and optimizer.reg.coeff > 0:
            _l2_coeff = float(optimizer.reg.coeff)

    def _l2_penalty(params):
        if _l2_coeff > 0:
            return _l2_coeff * np.sum(unpack(params)[0] ** 2)
        return np.float32(0.0)

    # The regularizer terms are built here, so that all Python branching happens at build time.
    # Runtime gating on the regularizer scales uses ``jax.lax.cond``.
    _lambda_mg = float(getattr(optimizer.loss, "lambda_mean_grad", 0.0))
    _lambda_ism = float(getattr(optimizer.loss, "lambda_ism", 0.0))
    _lambda_sob = float(getattr(optimizer.loss, "lambda_sobolev", 0.0))
    _beta_loss = float(getattr(optimizer.loss, "beta", 0.0))

    _center_weights = np.asarray(
        getattr(optimizer.loss, "center_weights", np.zeros(0)), dtype=np.float32
    )
    _ism_weights = np.asarray(getattr(optimizer.loss, "ism_weights", np.zeros(0)), dtype=np.float32)
    _sobolev_weights = np.asarray(
        getattr(optimizer.loss, "sobolev_weights", np.zeros(0)), dtype=np.float32
    )
    _needs_grads = _lambda_mg > 0.0 or _lambda_ism > 0.0 or _lambda_sob > 0.0

    # --- Per-term build-time function selection ---

    # Gradient function: grad of scalar energy w.r.t. input x.
    # Captured by _compute_aux_loss closure when _needs_grads is True.
    if _needs_grads:
        _grad_fn = grad(lambda p, x: model.apply(p, x.reshape(1, -1)).sum(), argnums=1)

    # (a) Mean-gradient centering term.
    if _lambda_mg > 0.0:
        _lambda_mg_f = np.float32(_lambda_mg)

        def _mg_term(params, xi_w, si_w, grads_xi, grads_si, lambda_mean_grad):
            """Mean-gradient centering, cond-gated on lambda."""

            def _compute(_):
                mg_xi = np.sum(xi_w[:, None] * grads_xi, axis=0)
                mg_si = np.sum(si_w[:, None] * grads_si, axis=0)
                combined = mg_xi + mg_si
                return np.float32(
                    lambda_mean_grad * _lambda_mg_f * np.sum(_center_weights * combined**2)
                )

            return cond(
                lambda_mean_grad > np.float32(0.0),
                _compute,
                lambda _: np.float32(0.0),
                operand=None,
            )

    else:

        def _mg_term(params, xi_w, si_w, grads_xi, grads_si, lambda_mean_grad):
            return np.float32(0.0)

    # (b) ISM term, for the physical system only; the Laplacian is only built when it is enabled.
    if _lambda_ism > 0.0:
        _lambda_ism_f = np.float32(_lambda_ism)
        _beta_loss_f = np.float32(_beta_loss)

        # Pre-compute active dimensions and tangent vectors at build time.
        # Only dimensions with non-zero ISM weight contribute to the Laplacian.
        import numpy as onp

        _lap_dims_list = [
            (d, float(_ism_weights[d]))
            for d in range(_ism_weights.shape[0])
            if float(_ism_weights[d]) != 0.0
        ]
        _n_active = len(_lap_dims_list)
        _active_d = onp.array([d for d, _ in _lap_dims_list], dtype=onp.int32)
        _active_w = np.array([w for _, w in _lap_dims_list], dtype=np.float32)
        _D_input = int(_ism_weights.shape[0])
        _eye_rows = np.eye(_D_input, dtype=np.float32)[_active_d]  # (n_active, D)

        @checkpoint
        def _compute_laplacian_jvp(params_inner, x):
            grad_fn = grad(lambda v: model.apply(params_inner, v.reshape(1, -1)).sum())

            def _single_hvp(tangent):
                _, Jv = jax.jvp(grad_fn, (x,), (tangent.astype(x.dtype),))
                return Jv

            all_Jv = vmap(_single_hvp)(_eye_rows)  # (n_active, D)
            diag_entries = all_Jv[np.arange(_n_active), _active_d]
            return np.sum(_active_w.astype(x.dtype) * diag_entries)

        def _ism_term(params, xi_ism_w, grads_xi, xi_pool, energy_scale, lambda_ism):
            """ISM regularization (proof-correct SNIS reweighting).

            xi_ism_w must be a self-normalized, detached weight tensor
            implementing the ISM reweighting factor
            ``w_tilde_theta_ref = softmax(-(1 - alpha) * G_NN_theta_ref(s_xi))``
            per Proposition vesper_ism, part (v).
            """

            def _compute(_):
                grad_norm_sq = (
                    np.float32(0.5) * _beta_loss_f**2 * np.sum(_ism_weights * (grads_xi**2), axis=1)
                )
                laplacians = energy_scale * vmap(lambda x: _compute_laplacian_jvp(params, x))(
                    xi_pool
                )
                lap_term = -_beta_loss_f * laplacians
                return np.float32(
                    lambda_ism * _lambda_ism_f * np.sum(xi_ism_w * (grad_norm_sq + lap_term))
                )

            return cond(
                lambda_ism > np.float32(0.0), _compute, lambda _: np.float32(0.0), operand=None
            )

    else:

        def _ism_term(params, xi_ism_w, grads_xi, xi_pool, energy_scale, lambda_ism):
            return np.float32(0.0)

    # (c) Sobolev term — xi + si.
    if _lambda_sob > 0.0:
        _lambda_sob_f = np.float32(_lambda_sob)

        def _sob_term(params, xi_w, si_w, grads_xi, grads_si, lambda_sobolev):
            """Sobolev gradient penalty, cond-gated on lambda."""

            def _compute(_):
                sob_xi = np.sum(xi_w * np.sum(_sobolev_weights * (grads_xi**2), axis=1))
                sob_si = np.sum(si_w * np.sum(_sobolev_weights * (grads_si**2), axis=1))
                return np.float32(lambda_sobolev * _lambda_sob_f * (sob_xi + sob_si))

            return cond(
                lambda_sobolev > np.float32(0.0), _compute, lambda _: np.float32(0.0), operand=None
            )

    else:

        def _sob_term(params, xi_w, si_w, grads_xi, grads_si, lambda_sobolev):
            return np.float32(0.0)

    # Master auxiliary-loss function: either computes all enabled terms
    # or returns 0.0 constant (zero wasted compute when no aux terms).
    if _needs_grads:

        def _compute_aux_loss(
            params, xi_w, si_w, xi_pool, si_pool, energy_scale, reg_anneal, xi_ism_w=None
        ):
            _lambda_vesper, lambda_mean_grad, lambda_ism, lambda_sobolev = (
                _resolve_reg_anneal_multipliers(reg_anneal, np.float32)
            )
            # Per-sample gradients of G w.r.t. input s, shared by all aux terms.
            # Fuse xi and si evaluations for XLA efficiency
            n_xi = xi_pool.shape[0]
            pool_fused = np.concatenate([xi_pool, si_pool], axis=0)
            grads_fused = energy_scale * vmap(lambda x: _grad_fn(params, x))(pool_fused)
            grads_xi, grads_si = grads_fused[:n_xi], grads_fused[n_xi:]
            # ISM weight: use proof-correct frozen ISM weight when provided
            # (SNIS path); otherwise fall back to xi_w (correct only at alpha=1).
            ism_w_eff = xi_w if xi_ism_w is None else xi_ism_w
            return (
                _mg_term(params, xi_w, si_w, grads_xi, grads_si, lambda_mean_grad)
                + _ism_term(params, ism_w_eff, grads_xi, xi_pool, energy_scale, lambda_ism)
                + _sob_term(params, xi_w, si_w, grads_xi, grads_si, lambda_sobolev)
            )

    else:

        def _compute_aux_loss(
            params, xi_w, si_w, xi_pool, si_pool, energy_scale, reg_anneal, xi_ism_w=None
        ):
            return np.float32(0.0)

    def _per_replica_abs_logw_stats(log_w_raw, is_valid, rows_per_replica, quantile_level):
        log_w = log_w_raw.reshape(_R, rows_per_replica)
        valid_mask = is_valid.reshape(_R, rows_per_replica)
        valid_counts = np.sum(valid_mask.astype(np.int32), axis=1)
        safe_counts = np.maximum(valid_counts, np.asarray(1, dtype=np.int32))
        if center_log_weights:
            log_mean = logsumexp(log_w, where=valid_mask, axis=1)
            log_mean -= np.log(safe_counts.astype(log_w.dtype))
            log_w = log_w - np.where(valid_counts > 0, log_mean, 0)[:, None]
        abs_logw = np.abs(log_w)
        sorted_abs = np.sort(
            np.where(valid_mask, abs_logw, np.asarray(np.inf, dtype=abs_logw.dtype)),
            axis=1,
        )
        q_idx = np.floor(
            quantile_level * (safe_counts.astype(np.float32) - np.asarray(1.0, dtype=np.float32))
        ).astype(np.int32)
        q_idx = np.clip(
            q_idx, np.asarray(0, dtype=np.int32), safe_counts - np.asarray(1, dtype=np.int32)
        )
        quantile_abs = np.take_along_axis(sorted_abs, q_idx[:, None], axis=1).reshape(-1)
        quantile_abs = np.where(
            valid_counts > 0,
            quantile_abs,
            np.asarray(0.0, dtype=abs_logw.dtype),
        )
        max_abs = np.max(
            np.where(valid_mask, abs_logw, np.asarray(0.0, dtype=abs_logw.dtype)),
            axis=1,
        )
        return (
            np.asarray(quantile_abs, dtype=np.float32),
            np.asarray(max_abs, dtype=np.float32),
            safe_counts.astype(np.float32),
        )

    def fit_fullbatch_snis(
        xi_pool,  # (M_xi, D) padded
        si_pool,  # (M_si, D) padded
        xi_pool_weights,  # (M_xi,) — 0 for padding
        si_pool_weights,  # (M_si,) — 0 for padding
        xi_replica_ids,  # (M_xi,) int32 — replica index per row
        si_replica_ids,  # (M_si,) int32
        xi_log_weight_sign,  # (M_xi,) float32 — (1 - alpha_r)
        si_log_weight_sign,  # (M_si,) float32 — -alpha_r
        G_ref_xi,  # (M_xi,) — G_{theta_ref}(xi)
        G_ref_si,  # (M_si,) — G_{theta_ref}(si)
        opt_state,
        reg_anneal,
        step_offset,
    ):
        """Full-batch SNIS inner loop.

        This is the VESPER analogue of conservative PPO-style frozen-batch
        reuse without clipping the estimator itself. If the overlap checks
        reject reuse, the loop stops without updating Adam.
        """
        energy_scale = np.asarray(
            getattr(model, "_energy_scale", getattr(optimizer.loss, "energy_scale", 1.0)),
            dtype=np.float32,
        )
        xi_rows_per_replica = max(int(xi_pool.shape[0]) // max(_R, 1), 1)
        si_rows_per_replica = max(int(si_pool.shape[0]) // max(_R, 1), 1)
        # A zero objective weight makes that rung inactive for learning and
        # its trust/ESS safeguards, while its sampler may continue exploring.
        active_rungs_xi = np.any(xi_pool_weights.reshape(_R, -1) > 0.0, axis=1)
        active_rungs_si = np.any(si_pool_weights.reshape(_R, -1) > 0.0, axis=1)

        _lambda_vesper_snis = reg_anneal[0] if reg_anneal.shape[0] >= 4 else np.float32(1.0)

        # --- Pre-compute fused arrays once (loop-invariant) ---
        n_xi = xi_pool.shape[0]
        pool_fused = np.concatenate([xi_pool, si_pool], axis=0)
        pw_fused = np.concatenate([xi_pool_weights, si_pool_weights], axis=0)
        G_ref_fused = np.concatenate([G_ref_xi, G_ref_si], axis=0)
        rid_fused = np.concatenate([xi_replica_ids, si_replica_ids + _R], axis=0)
        sign_fused = np.concatenate([xi_log_weight_sign, si_log_weight_sign], axis=0)

        # ISM proof-correct frozen-batch weight.
        # log w_tilde_theta_ref = -(1 - alpha) * G_NN_theta_ref(s_xi) in raw NN units.
        # Self-normalized per replica, padded/invalid rows masked, stop_gradient.
        # Computed ONCE here (loop-invariant).
        _xi_valid_ism = xi_pool_weights > 0.0
        _xi_log_w_ism = -xi_log_weight_sign * G_ref_xi
        _xi_log_w_ism_masked = np.where(
            _xi_valid_ism, _xi_log_w_ism, np.asarray(-1e30, dtype=_xi_log_w_ism.dtype)
        )
        if _R == 1:
            _ism_max = np.max(_xi_log_w_ism_masked)
            _ism_shifted = _xi_log_w_ism_masked - _ism_max
            _ism_exp = np.exp(_ism_shifted) * _xi_valid_ism.astype(_xi_log_w_ism.dtype)
            _ism_sum = np.maximum(np.sum(_ism_exp), np.asarray(1e-30, dtype=_xi_log_w_ism.dtype))
            _ism_bar = _ism_exp / _ism_sum
            _xi_pool_total = np.sum(xi_pool_weights)
            xi_ism_w = stop_gradient(_ism_bar * _xi_pool_total)
        else:
            _ism_rmask = np.arange(_R)[:, None] == xi_replica_ids[None, :]
            _ism_rmask_f = _ism_rmask.astype(_xi_log_w_ism.dtype)
            _ism_masked_per_r = np.where(
                _ism_rmask,
                _xi_log_w_ism_masked[None, :],
                np.asarray(-1e30, dtype=_xi_log_w_ism.dtype),
            )
            _ism_max_per_r = np.max(_ism_masked_per_r, axis=1)
            _ism_shifted_r = np.where(
                _ism_rmask & _xi_valid_ism[None, :],
                _xi_log_w_ism_masked[None, :] - _ism_max_per_r[:, None],
                np.asarray(-1e30, dtype=_xi_log_w_ism.dtype),
            )
            _ism_exp_r = np.exp(_ism_shifted_r) * _ism_rmask_f
            _ism_sum_r = np.maximum(
                np.sum(_ism_exp_r, axis=1, keepdims=True),
                np.asarray(1e-30, dtype=_xi_log_w_ism.dtype),
            )
            _ism_bar_r = _ism_exp_r / _ism_sum_r
            _ism_bar = np.sum(_ism_bar_r * _ism_rmask_f, axis=0)
            _ism_rweight_tot = np.sum(_ism_rmask_f * xi_pool_weights[None, :], axis=1)
            _ism_per_sample_rw = np.sum(_ism_rmask_f * _ism_rweight_tot[:, None], axis=0)
            xi_ism_w = stop_gradient(_ism_bar * _ism_per_sample_rw)

        def _build_diagnostics(ess_fused, log_w_raw_fused, valid_fused, k_actual):
            """Extract trust-region diagnostics from a single forward pass."""
            xi_ess_count, si_ess_count = ess_fused[:_R], ess_fused[_R:]
            xi_log_w_raw = log_w_raw_fused[:n_xi]
            si_log_w_raw = log_w_raw_fused[n_xi:]
            xi_valid, si_valid = valid_fused[:n_xi], valid_fused[n_xi:]

            quantile_abs_logw_x, max_abs_logw_x, xi_valid_counts = _per_replica_abs_logw_stats(
                xi_log_w_raw, xi_valid, xi_rows_per_replica, _quantile_x
            )
            quantile_abs_logw_s, max_abs_logw_s, si_valid_counts = _per_replica_abs_logw_stats(
                si_log_w_raw, si_valid, si_rows_per_replica, _quantile_s
            )
            ess_frac_x = np.where(
                active_rungs_xi,
                np.asarray(xi_ess_count / xi_valid_counts, dtype=np.float32),
                np.float32(1.0),
            )
            ess_frac_s = np.where(
                active_rungs_si,
                np.asarray(si_ess_count / si_valid_counts, dtype=np.float32),
                np.float32(1.0),
            )

            stop_trust_quantile_x = active_rungs_xi & _enable_tqx & (quantile_abs_logw_x > _delta_x)
            stop_trust_quantile_s = active_rungs_si & _enable_tqs & (quantile_abs_logw_s > _delta_s)
            stop_trust_hard_x = active_rungs_xi & _enable_thx & (max_abs_logw_x > _delta_x_hard)
            stop_trust_hard_s = active_rungs_si & _enable_ths & (max_abs_logw_s > _delta_s_hard)
            stop_ess_x = active_rungs_xi & _enable_ex & (ess_frac_x < _ess_thresh_x)
            stop_ess_s = active_rungs_si & _enable_es & (ess_frac_s < _ess_thresh_s)

            any_stop = (
                np.any(stop_trust_quantile_x)
                | np.any(stop_trust_quantile_s)
                | np.any(stop_trust_hard_x)
                | np.any(stop_trust_hard_s)
                | np.any(stop_ess_x)
                | np.any(stop_ess_s)
            )

            first_stop_code = np.asarray(0, dtype=np.int32)
            first_stop_replica = np.asarray(-1, dtype=np.int32)
            for code_idx, flags in (
                (1, stop_trust_quantile_x),
                (2, stop_trust_quantile_s),
                (3, stop_trust_hard_x),
                (4, stop_trust_hard_s),
                (5, stop_ess_x),
                (6, stop_ess_s),
            ):
                flag_any = np.any(flags)
                flag_replica = np.argmax(flags.astype(np.int32)).astype(np.int32)
                first_stop_code = np.where(
                    np.logical_and(first_stop_code == 0, flag_any),
                    np.asarray(code_idx, dtype=np.int32),
                    first_stop_code,
                )
                first_stop_replica = np.where(
                    np.logical_and(first_stop_replica < 0, flag_any),
                    flag_replica,
                    first_stop_replica,
                )

            diagnostics = SNISDiagnostics(
                np.asarray(_K, dtype=np.int32),
                np.asarray(k_actual, dtype=np.int32),
                quantile_abs_logw_x,
                quantile_abs_logw_s,
                max_abs_logw_x,
                max_abs_logw_s,
                ess_frac_x,
                ess_frac_s,
                stop_trust_quantile_x,
                stop_trust_quantile_s,
                stop_trust_hard_x,
                stop_trust_hard_s,
                stop_ess_x,
                stop_ess_s,
                first_stop_code,
                first_stop_replica,
                np.asarray(0.0, dtype=np.float32),
                np.asarray(0, dtype=np.int32),
                np.asarray(0, dtype=np.int32),
                np.asarray(1.0, dtype=np.float32),
                np.asarray(1.0, dtype=np.float32),
            )
            return diagnostics, np.logical_not(any_stop)

        # ---------------------------------------------------------------
        # Merged loss + diagnostics: ONE forward pass per SNIS step.
        # value_and_grad(fn, has_aux=True) computes loss, (diagnostics,
        # can_step), and gradient all from a single model.apply call.
        # ---------------------------------------------------------------
        def _snis_loss_and_diagnostics(params, k_actual):
            """SNIS loss + diagnostics from ONE forward pass."""
            snis_weights, ess_fused, G_fused, log_w_raw_fused, valid_fused = (
                _compute_snis_forward_terms(
                    model.apply,
                    params,
                    pool_fused,
                    pw_fused,
                    G_ref_fused,
                    rid_fused,
                    2 * _R,
                    sign_fused,
                )
            )

            # Diagnostics (detached from loss gradient)
            diagnostics, can_step = _build_diagnostics(
                ess_fused, log_w_raw_fused, valid_fused, k_actual
            )

            # Loss from the same energies
            xi_w, si_w = snis_weights[:n_xi], snis_weights[n_xi:]
            G_xi, G_si = G_fused[:n_xi], G_fused[n_xi:]

            Gxi = energy_scale * G_xi
            Gsi = energy_scale * G_si
            loss = _lambda_vesper_snis * _vesper_base_term(Gxi, Gsi, xi_w, si_w)
            loss = loss + _l2_penalty(params)
            loss = loss + _compute_aux_loss(
                params, xi_w, si_w, xi_pool, si_pool, energy_scale, reg_anneal, xi_ism_w=xi_ism_w
            )

            return loss, (stop_gradient(diagnostics), stop_gradient(can_step))

        _vag = value_and_grad(_snis_loss_and_diagnostics, argnums=0, has_aux=True)

        # Soft clip: replace the binary soft-trust gate by continuous 1/q^2 step scaling
        # with q = max(qlog_x/delta_x, qlog_s/delta_s, 1). The hard catastrophe gate
        # (delta_hard, ESS) stays binary.
        _soft_clip = bool(soft_clip_active)
        _cautious_active = bool(cautious_active)

        def check_proposal(current, candidate, k_actual):
            start = get_packed_params(current)
            displacement = jax.tree_util.tree_map(
                lambda proposed, old: proposed - old, get_packed_params(candidate), start
            )

            def evaluate(n):
                scale = np.exp2(-n.astype(np.float32))
                params = jax.tree_util.tree_map(
                    lambda old, delta: old + scale.astype(old.dtype) * delta, start, displacement
                )
                _, ess, _, log_w, valid = _compute_snis_forward_terms(
                    model.apply,
                    params,
                    pool_fused,
                    pw_fused,
                    G_ref_fused,
                    rid_fused,
                    2 * _R,
                    sign_fused,
                )
                diagnostics, inside = _build_diagnostics(ess, log_w, valid, k_actual)
                finite = np.all(np.where(valid, np.isfinite(log_w), True))
                return n, params, diagnostics, inside & finite

            _, params, diagnostics, accepted = while_loop(
                lambda result: (result[0] < max_backtracks) & ~result[3],
                lambda result: evaluate(result[0] + 1),
                evaluate(np.int32(0)),
            )
            return _rebase_raw_optimizer_state(candidate, params), diagnostics, accepted

        def body_fn(local_step, carry):
            opt_st, k_actual, diagnostics, running = carry

            def _active_step(_):
                current_params = get_packed_params(opt_st)
                (_, (step_diagnostics, can_step)), grads = _vag(current_params, k_actual)

                # Hard catastrophe (delta_hard, ESS) remains a true stop; soft
                # quantile becomes a smooth trust-region multiplier.
                if _soft_clip:
                    hard_stop = (
                        np.any(step_diagnostics.stop_trust_hard_x)
                        | np.any(step_diagnostics.stop_trust_hard_s)
                        | np.any(step_diagnostics.stop_ess_x)
                        | np.any(step_diagnostics.stop_ess_s)
                    )
                    apply_gate = np.logical_not(hard_stop)
                    qx = (
                        np.sum(
                            np.where(
                                active_rungs_xi,
                                step_diagnostics.quantile_abs_logw_x,
                                np.float32(0.0),
                            )
                        )
                        / np.maximum(np.sum(active_rungs_xi), 1)
                    ) / np.maximum(_delta_x, np.float32(1e-6))
                    qs = (
                        np.sum(
                            np.where(
                                active_rungs_si,
                                step_diagnostics.quantile_abs_logw_s,
                                np.float32(0.0),
                            )
                        )
                        / np.maximum(np.sum(active_rungs_si), 1)
                    ) / np.maximum(_delta_s, np.float32(1e-6))
                    q_ratio = np.maximum(np.maximum(qx, qs), np.float32(1.0))
                    trust_scale = np.float32(1.0) / (q_ratio * q_ratio)
                else:
                    apply_gate = can_step

                def _apply_step(opt_st_inner):
                    global_step = step_offset + local_step
                    cand_opt_state = step_fn(opt_st_inner, grads, global_step)
                    if _soft_clip:
                        params_t = get_packed_params(opt_st_inner)
                        params_cand = get_packed_params(cand_opt_state)
                        dtheta_raw = jax.tree_util.tree_map(
                            lambda a, b: a - b, params_cand, params_t
                        )
                        # Cautious mask: keep only coordinates where the realized Adam
                        # step is descent-aligned with the live gradient (dtheta*grad < 0)
                        # and renormalize per leaf to preserve the step magnitude.
                        if _cautious_active:

                            def _caut(d, g):
                                m = (d * g < np.float32(0.0)).astype(d.dtype)
                                renorm = d.size / (np.sum(m) + np.float32(1e-8))
                                return d * m * renorm

                            dtheta_raw = jax.tree_util.tree_map(_caut, dtheta_raw, grads)
                        dtheta_scaled = jax.tree_util.tree_map(
                            lambda x: trust_scale * x, dtheta_raw
                        )
                        params_scaled = jax.tree_util.tree_map(
                            lambda p, d: p + d, params_t, dtheta_scaled
                        )
                        next_opt_state = _rebase_raw_optimizer_state(cand_opt_state, params_scaled)
                    else:
                        next_opt_state = cand_opt_state
                    next_count = k_actual + np.asarray(1, dtype=np.int32)
                    if max_backtracks > 0:
                        bounded, checked, accepted = check_proposal(
                            opt_st_inner, next_opt_state, k_actual
                        )
                        return cond(
                            accepted,
                            lambda _: (
                                bounded,
                                next_count,
                                checked._replace(k_actual=next_count),
                                np.asarray(True),
                            ),
                            lambda _: (opt_st_inner, k_actual, checked, np.asarray(False)),
                            None,
                        )
                    next_diag = step_diagnostics._replace(k_actual=next_count)
                    return next_opt_state, next_count, next_diag, np.asarray(True)

                def _stop_step(opt_st_inner):
                    return opt_st_inner, k_actual, step_diagnostics, np.asarray(False)

                return cond(apply_gate, _apply_step, _stop_step, opt_st)

            def _noop_step(_):
                return opt_st, k_actual, diagnostics, running

            return cond(running, _active_step, _noop_step, None)

        init_diag = zero_snis_diagnostics(_R, _K)
        final_opt_st, final_k_actual, final_diag, _ = fori_loop(
            0,
            _K,
            body_fn,
            (
                opt_state,
                np.asarray(0, dtype=np.int32),
                init_diag,
                np.asarray(True),
            ),
        )

        min_ess_frac_xi = np.min(final_diag.ess_frac_x)
        min_ess_frac_si = np.min(final_diag.ess_frac_s)

        return SNISFitOutput(
            extract_flat_params(final_opt_st),
            final_opt_st,
            final_k_actual,
            min_ess_frac_xi,
            min_ess_frac_si,
            final_diag,
        )

    return fit_fullbatch_snis, init_opt


def build_single_epoch_trainer(
    model,
    optimizer,
    max_iters,
    xi_batch_size,
    si_batch_size,
    optimizer_damp_lambda,
    *,
    use_snis=False,
    snis_delta_x=-1.0,
    snis_delta_s=-1.0,
    snis_delta_x_hard=-1.0,
    snis_delta_s_hard=-1.0,
    snis_logw_quantile_x=0.95,
    snis_logw_quantile_s=0.95,
    snis_ess_threshold_x=-1.0,
    snis_ess_threshold_s=-1.0,
    alpha=0.0,
    soft_clip_active=False,
    cautious_active=False,
    center_log_weights=False,
    max_backtracks=0,
):
    """
    Build a JIT-safe single-replica epoch trainer over fixed device buffers.

    The single-replica fused path matches the multireplica training policy. At build
    time we select either the ordinary minibatch trainer (no SNIS) or the full-batch
    SNIS trainer with one replica.
    """
    loss_fn = build_objective_function(model, optimizer.loss, optimizer.reg)
    _init_raw_opt, _, _ = optimizer()
    _, layout = unpack(model.parameters)
    _layout = layout._replace(
        shapes=tuple(layout.shapes),
        separators=tuple(layout.separators),
    )
    _max_iters = int(max_iters)
    _xi_batch_size = int(xi_batch_size)
    _si_batch_size = int(si_batch_size)
    _damp = float(optimizer_damp_lambda)
    _use_snis = bool(use_snis)
    _alpha = np.float32(alpha)

    if _use_snis:
        fit_fn, init_opt = build_fullbatch_snis_fitting_function(
            model,
            optimizer,
            max_iters=int(max_iters),
            n_replicas=1,
            snis_delta_x=float(snis_delta_x),
            snis_delta_s=float(snis_delta_s),
            snis_delta_x_hard=float(snis_delta_x_hard),
            snis_delta_s_hard=float(snis_delta_s_hard),
            snis_logw_quantile_x=float(snis_logw_quantile_x),
            snis_logw_quantile_s=float(snis_logw_quantile_s),
            snis_ess_threshold_x=float(snis_ess_threshold_x),
            snis_ess_threshold_s=float(snis_ess_threshold_s),
            soft_clip_active=bool(soft_clip_active),
            cautious_active=bool(cautious_active),
            center_log_weights=center_log_weights,
            max_backtracks=max_backtracks,
        )
    else:
        fit_fn, init_opt = build_minibatch_fitting_function(
            model,
            optimizer,
            max_iters=max_iters,
            xi_batch_size=xi_batch_size,
            si_batch_size=si_batch_size,
        )

    if _damp == 1.0:

        def _finalize_opt_state(opt_state, packed_params, step_fallback):
            rebased = _rebase_raw_optimizer_state(opt_state, packed_params)
            return rebased, np.asarray(step_fallback, dtype=np.int32)

    elif _damp == 0.0:

        def _finalize_opt_state(opt_state, packed_params, step_fallback):
            # Preserve the Adam global step to avoid a bias-correction spike.
            return _init_raw_opt(packed_params), np.asarray(step_fallback, dtype=np.int32)

    else:

        def _finalize_opt_state(opt_state, packed_params, step_fallback):
            rebased = _rebase_raw_optimizer_state(opt_state, packed_params)
            zero_state = _init_raw_opt(packed_params)
            damped = jax.tree_util.tree_map(
                lambda old, zero: np.asarray(_damp, dtype=old.dtype) * old
                + np.asarray(1.0 - _damp, dtype=old.dtype) * zero,
                rebased,
                zero_state,
            )
            return damped, np.asarray(step_fallback, dtype=np.int32)

    def train_epoch(
        xi_rows,
        si_rows,
        current_nn_data,
        current_optimizer_state,
        train_key,
        ema_decay,
        reg_anneal,
        step_offset,
    ):
        key_xi, key_si, next_train_key = random.split(train_key, 3)
        n_xi = int(xi_rows.shape[0])
        n_si = int(si_rows.shape[0])
        xi_pool_w = np.full((n_xi,), 1.0 / float(n_xi), dtype=np.float32)
        si_pool_w = np.full((n_si,), 1.0 / float(n_si), dtype=np.float32)
        if _use_snis:
            current_packed = pack(current_nn_data.params, _layout)
            xi_signs_val = np.float32(1.0) - _alpha
            si_signs_val = -_alpha

            # Fuse xi and si evaluations for XLA efficiency
            pool_fused = np.concatenate([xi_rows, si_rows], axis=0)
            G_ref_fused = model.apply(current_packed, pool_fused).reshape(-1)
            G_ref_xi, G_ref_si = G_ref_fused[:n_xi], G_ref_fused[n_xi:]
            xi_rids = np.zeros((n_xi,), dtype=np.int32)
            si_rids = np.zeros((n_si,), dtype=np.int32)
            xi_signs = np.full((n_xi,), xi_signs_val, dtype=np.float32)
            si_signs = np.full((n_si,), si_signs_val, dtype=np.float32)

            fitted = fit_fn(
                xi_rows,
                si_rows,
                xi_pool_w,
                si_pool_w,
                xi_rids,
                si_rids,
                xi_signs,
                si_signs,
                G_ref_xi,
                G_ref_si,
                current_optimizer_state,
                reg_anneal,
                step_offset,
            )
            diagnostics = fitted.diagnostics
        else:
            perm_xi = random.permutation(key_xi, n_xi)
            perm_si = random.permutation(key_si, n_si)
            xi_idx = perm_xi[: _max_iters * _xi_batch_size].reshape(
                _max_iters,
                _xi_batch_size,
            )
            si_idx = perm_si[: _max_iters * _si_batch_size].reshape(
                _max_iters,
                _si_batch_size,
            )

            fitted = fit_fn(
                xi_rows,
                si_rows,
                xi_pool_w,
                si_pool_w,
                xi_idx,
                si_idx,
                current_optimizer_state,
                reg_anneal,
                step_offset,
            )
            diagnostics = zero_snis_diagnostics(1, _max_iters)

        fit_steps = np.asarray(fitted.n_steps, dtype=np.int32)
        updated_params_flat = fitted.params
        ema_decay_arr = np.asarray(ema_decay, dtype=updated_params_flat.dtype)
        ema_updated = (
            ema_decay_arr * current_nn_data.params
            + (np.asarray(1.0, dtype=updated_params_flat.dtype) - ema_decay_arr)
            * updated_params_flat
        )
        updated_packed = pack(ema_updated, _layout)
        updated_nn = NNData(ema_updated, current_nn_data.mean, current_nn_data.std)

        # Reporting loss is over the current walker pool with uniform weights.
        loss = loss_fn(
            updated_packed,
            (xi_rows, xi_pool_w, reg_anneal),
            (si_rows, si_pool_w, reg_anneal),
        )

        next_global_step_fallback = np.asarray(step_offset, dtype=np.int32) + fit_steps
        next_opt_state, next_global_step = _finalize_opt_state(
            fitted.opt_state,
            updated_packed,
            next_global_step_fallback,
        )

        return (
            SingleEpochFitOutput(
                updated_nn,
                updated_packed,
                next_opt_state,
                next_global_step,
                loss,
                fit_steps,
                diagnostics,
            ),
            next_train_key,
        )

    return train_epoch, init_opt


def compute_averaging_state(method, epoch, epoch_offset):
    """
    Resolves the parameter averaging of the multi-replica path for local epoch ``epoch``.

    Returns ``(blend, global_epoch, active, mode, running_count)``, where ``blend`` is the weight
    of the previous parameters in the average.
    """
    global_epoch = int(epoch_offset) + int(epoch)
    mode = method.averaging_mode
    running_count = int(method.averaging_count)
    if mode == "none" or global_epoch < method.averaging_start_epoch:
        return 0.0, global_epoch, False, mode, running_count
    if mode == "ema":
        return float(method.ema_decay), global_epoch, True, mode, running_count
    next_count = running_count + 1
    blend_old = 0.0 if next_count <= 1 else float(next_count - 1) / float(next_count)
    return blend_old, global_epoch, True, mode, next_count


def _stat_value(value):
    arr = numpy.asarray(jax.device_get(value))
    if arr.ndim == 0:
        return arr.item()
    return arr.tolist()


def make_epoch_stats(
    method,
    epoch,
    epoch_global,
    loss,
    fit_steps,
    n_phys_swaps,
    n_aux_swaps,
    snis_diagnostics=None,
):
    """Collects the scalar statistics of one epoch into a dictionary."""
    stats = {
        "epoch": int(epoch + 1),
        "epoch_global": int(epoch_global),
        "loss": float(loss),
        "fit_steps": int(fit_steps),
        "ema_decay": float(method.ema_decay),
        "reg_anneal_vesper_multiplier": 1.0,
        "reg_anneal_mean_grad_multiplier": 1.0,
        "reg_anneal_ism_multiplier": 1.0,
        "reg_anneal_sobolev_multiplier": 1.0,
        "re_accept_xi_total": int(n_phys_swaps),
        "re_accept_si_total": int(n_aux_swaps),
    }
    if snis_diagnostics is not None:
        diag = snis_diagnostics
        stats.update(
            {
                "k_requested": int(_stat_value(diag.k_requested)),
                "k_actual": int(_stat_value(diag.k_actual)),
                "snis_quantile_abs_logw_x": _stat_value(diag.quantile_abs_logw_x),
                "snis_quantile_abs_logw_s": _stat_value(diag.quantile_abs_logw_s),
                "snis_max_abs_logw_x": _stat_value(diag.max_abs_logw_x),
                "snis_max_abs_logw_s": _stat_value(diag.max_abs_logw_s),
                "snis_ess_frac_x": _stat_value(diag.ess_frac_x),
                "snis_ess_frac_s": _stat_value(diag.ess_frac_s),
                "snis_stop_trust_quantile_x": _stat_value(diag.stop_trust_quantile_x),
                "snis_stop_trust_quantile_s": _stat_value(diag.stop_trust_quantile_s),
                "snis_stop_trust_hard_x": _stat_value(diag.stop_trust_hard_x),
                "snis_stop_trust_hard_s": _stat_value(diag.stop_trust_hard_s),
                "snis_stop_ess_x": _stat_value(diag.stop_ess_x),
                "snis_stop_ess_s": _stat_value(diag.stop_ess_s),
                "snis_first_stop_code": int(_stat_value(diag.first_stop_code)),
                "snis_first_stop_replica": int(_stat_value(diag.first_stop_replica)),
                "trust_d_max": _stat_value(diag.trust_d_max),
                "trust_accepted": int(_stat_value(diag.trust_accepted)),
                "trust_attempted": int(_stat_value(diag.trust_attempted)),
                "trust_ess_min_xi": _stat_value(diag.trust_ess_min_xi),
                "trust_ess_min_si": _stat_value(diag.trust_ess_min_si),
            }
        )
    return stats
