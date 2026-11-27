# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

import jax
import jax.numpy as np
import numpy as onp
from jax import checkpoint, grad, value_and_grad, vmap
from jax.lax import cond

from pysages.ml.utils import dispatch, sum_squares, unpack
from pysages.typing import NamedTuple


# Losses
class Loss:
    """
    Abstract base class for all losses.
    """


class SSE(Loss):
    """
    Sum-of-Squared-Errors Loss.
    """


class VESPERLoss(Loss):
    """
    Unified VESPER loss with optional mean-gradient, ISM, and Sobolev terms.

    All auxiliary terms default to zero, giving a base-only VESPER loss
    (mean(G(xi)) - mean(G(si))).  Non-zero lambda values enable the
    corresponding terms.

    Parameters
    ----------
    beta : float
        Inverse temperature for the ISM Laplacian term.
    lambda_mean_grad : float
        Weight for mean-gradient centering on periodic CVs.
    lambda_ism : float
        Weight for periodic ISM regularization.
    lambda_sobolev : float
        Weight for periodic Sobolev gradient penalty.
    periodic_mask : array-like[bool], optional
        Per-CV periodicity mask.
    center_weights : array-like[float], optional
        Per-CV weights for mean-gradient centering. If None, all CVs weighted 1.0.
    ism_weights : array-like[float], optional
        Per-CV ISM weights. If None, all CVs weighted 1.0.
    sobolev_weights : array-like[float], optional
        Per-CV Sobolev weights. If None, all CVs weighted 1.0.
    energy_scale : float
        Affine output scale (typically kT) converting network predictions
        to physical energy units.
    """

    def __init__(
        self,
        beta=0.0,
        lambda_mean_grad=0.0,
        lambda_ism=0.0,
        lambda_sobolev=0.0,
        periodic_mask=None,
        center_weights=None,
        ism_weights=None,
        sobolev_weights=None,
        energy_scale=1.0,
    ):
        self.beta = float(beta)
        self.lambda_mean_grad = float(lambda_mean_grad)
        self.lambda_ism = float(lambda_ism)
        self.lambda_sobolev = float(lambda_sobolev)
        self.energy_scale = float(energy_scale)

        if periodic_mask is not None:
            self.periodic_mask = np.array(periodic_mask, dtype=bool)
        else:
            self.periodic_mask = np.zeros(0, dtype=bool)

        self.periodic_indices = [i for i, flag in enumerate(self.periodic_mask) if flag]

        n_cvs = len(self.periodic_mask) if len(self.periodic_mask) > 0 else 0
        if center_weights is None:
            self.center_weights = np.ones(n_cvs, dtype=np.float32)
        else:
            self.center_weights = np.asarray(center_weights, dtype=np.float32)
        if ism_weights is None:
            self.ism_weights = np.ones(n_cvs, dtype=np.float32)
        else:
            self.ism_weights = np.asarray(ism_weights, dtype=np.float32)
        if sobolev_weights is None:
            self.sobolev_weights = np.ones(n_cvs, dtype=np.float32)
        else:
            self.sobolev_weights = np.asarray(sobolev_weights, dtype=np.float32)

        self.ism_indices = [i for i, w in enumerate(self.ism_weights) if w != 0.0]


# Regularizers
class Regularizer:
    """
    Abstract base class for all regularizers.
    """


# On Python >= 3.9 NamedTuple cannot be used directly as superclass
L2RegularizationBase = NamedTuple("L2Regularization", [("coeff", float)])


class L2Regularization(Regularizer, L2RegularizationBase):
    """
    L2-norm regularization.

    coeff: float
        Hyperparameter, coefficient for the regularizing term.
    """


def _prepare_vesper_samples(samples):
    """Unpack ``(samples, weights, reg_anneal)`` payload.

    Weights are **always** present (never ``None``).  Callers must supply
    per-sample objective weights (typically ``w_r / n_r`` from
    ``build_pooled_training_data``).  This function is branchless and
    JIT-safe.
    """
    sample_array, objective_weights, reg_anneal = samples[0], samples[1], samples[2]
    reg_anneal = np.asarray(reg_anneal, dtype=sample_array.dtype)
    obj_w = np.asarray(objective_weights, dtype=sample_array.dtype)
    return sample_array, obj_w, reg_anneal


def _weighted_sample_mean(values, weights):
    """Weighted scalar mean: ``sum(w * v)``.  Branchless, JIT-safe.

    Zero-weight rows are automatically inert.  For uniform weights ``1/n``,
    ``sum((1/n) * v) == mean(v)``.
    """
    return np.sum(np.asarray(weights, dtype=values.dtype).reshape(int(values.shape[0])) * values)


def _weighted_row_mean(rows, weights):
    """Row-wise weighted mean: ``sum(w[:, None] * rows, axis=0)``.  Branchless, JIT-safe.

    Zero-weight rows are automatically inert.
    """
    w = np.asarray(weights, dtype=rows.dtype).reshape(int(rows.shape[0]))
    expand_shape = (w.shape[0],) + (1,) * (rows.ndim - 1)
    return np.sum(w.reshape(expand_shape) * rows, axis=0)


def _resolve_reg_anneal_multipliers(reg_anneal, dtype):
    """
    Resolve anneal multipliers for (vesper, mean-grad, ISM, Sobolev).

    Input is a 4-element vector: (vesper, mean-grad, ISM, Sobolev).
    """
    reg = np.asarray(reg_anneal, dtype=dtype)
    if reg.ndim == 0:
        return reg, reg, reg, reg

    flat = reg.reshape(-1)
    n = int(flat.shape[0])
    if n <= 0:
        one = np.asarray(1.0, dtype=dtype)
        return one, one, one, one
    if n == 1:
        return flat[0], flat[0], flat[0], flat[0]
    if n == 2:
        return flat[0], flat[1], flat[1], flat[1]
    if n == 3:
        return flat[0], flat[1], flat[2], flat[2]
    return flat[0], flat[1], flat[2], flat[3]


def _vesper_base_term(Gxi, Gsi, xi_obj_w, si_obj_w):
    """Base VESPER term: ``sum(w_x * G(xi)) - sum(w_s * G(si))``.

    Weights are always present.  Implements the multi-replica objective
    ``L_K = sum_r L_{beta_hat_r}`` exactly as a sum of per-replica means.
    Branchless, JIT-safe.  Standard float32 — JAX's pairwise summation
    provides sufficient accuracy for pool sizes up to ~10k.
    """
    return np.sum(xi_obj_w * Gxi) - np.sum(si_obj_w * Gsi)


def _apply_single(model, params, x):
    """Apply a model to one sample using the same convention as PySAGES."""
    return model.apply(params, x.reshape(1, -1))


def _loss_energy_scale(loss, dtype):
    return np.asarray(getattr(loss, "energy_scale", 1.0), dtype=dtype)


def _single_value_and_grad_fn(model):
    return value_and_grad(lambda p, x: _apply_single(model, p, x).sum(), argnums=1)


@dispatch.abstract
def build_objective_function(model, loss, reg):  # pylint: disable=W0613
    """
    Given a model, loss and regularizer, it builds an objective function that takes
    a set of parameters, input and reference values for the model, and returns the
    corresponding value for the objective.
    """


@dispatch
def build_objective_function(model, loss: VESPERLoss, reg: Regularizer):  # noqa: F811
    # pylint: disable=C0116,E0102
    """
    Unified VESPER objective for all term combinations.

    Build-time Python ``if`` gates gradient/Laplacian tracing.
    Runtime ``cond`` gates execution when reg_anneal multipliers are zero.
    The cost function always receives a 4-tuple
    ``(vesper, center, ism, sobolev)``.
    """
    cost = build_cost_function(loss, reg)

    _needs_grads = loss.lambda_mean_grad > 0.0 or loss.lambda_ism > 0.0 or loss.lambda_sobolev > 0.0

    # ISM Laplacian helper — only defined when ISM is build-time enabled.
    # Uses per-dimension JVP to compute only the Hessian diagonal, avoiding
    # the full D×D Hessian allocation from jacfwd(grad(...)).
    if loss.lambda_ism > 0.0:
        _iw_static = loss.ism_weights  # (D,) per-CV weights

        # Pre-compute active dimensions and tangent vectors at build time.
        # Only dimensions with non-zero ISM weight contribute to the Laplacian.
        _lap_dims_list = [
            (d, float(_iw_static[d]))
            for d in range(_iw_static.shape[0])
            if float(_iw_static[d]) != 0.0
        ]
        _n_active = len(_lap_dims_list)
        _active_d = onp.array([d for d, _ in _lap_dims_list], dtype=onp.int32)
        _active_w = np.array([w for _, w in _lap_dims_list], dtype=np.float32)
        _D_input = int(_iw_static.shape[0])
        _eye_rows = np.eye(_D_input, dtype=np.float32)[_active_d]  # (n_active, D)

        @checkpoint
        def compute_laplacian_jvp(params, x):
            grad_fn = grad(lambda v: model.apply(params, v.reshape(1, -1)).sum())

            def _single_hvp(tangent):
                _, Jv = jax.jvp(grad_fn, (x,), (tangent.astype(x.dtype),))
                return Jv

            all_Jv = vmap(_single_hvp)(_eye_rows)  # (n_active, D)
            diag_entries = all_Jv[np.arange(_n_active), _active_d]
            return np.sum(_active_w.astype(x.dtype) * diag_entries)

    if _needs_grads:
        vg_model = _single_value_and_grad_fn(model)

        def objective(params, xi, si):
            xi, xi_obj_w, xi_reg_mult = _prepare_vesper_samples(xi)
            si, si_obj_w, si_reg_mult = _prepare_vesper_samples(si)
            lambda_vesper, lambda_mean_grad, lambda_ism, lambda_sobolev = (
                _resolve_reg_anneal_multipliers(xi_reg_mult, xi.dtype)
            )
            energy_scale = _loss_energy_scale(loss, xi.dtype)

            # value_and_grad gives energy + gradient in one forward+backward pass
            # Fuse xi and si evaluations for XLA efficiency
            n_xi = xi.shape[0]
            pts_fused = np.concatenate([xi, si], axis=0)
            vals_fused, grads_fused = vmap(lambda x: vg_model(params, x))(pts_fused)

            vals_xi, vals_si = vals_fused[:n_xi], vals_fused[n_xi:]
            grads_xi, grads_si = grads_fused[:n_xi], grads_fused[n_xi:]

            Gxi = energy_scale * vals_xi
            Gsi = energy_scale * vals_si
            grads_xi = energy_scale * grads_xi
            grads_si = energy_scale * grads_si
            vesper_term = lambda_vesper * _vesper_base_term(Gxi, Gsi, xi_obj_w, si_obj_w)

            # Mean-gradient centering
            if loss.lambda_mean_grad > 0.0:
                _cw_static = loss.center_weights  # (D,) per-CV weights

                def _compute_center(_):
                    mg = _weighted_row_mean(grads_xi, xi_obj_w) + _weighted_row_mean(
                        grads_si, si_obj_w
                    )
                    cw = _cw_static.astype(grads_xi.dtype)
                    return lambda_mean_grad * np.sum(cw * (mg**2))

                center_term = cond(
                    lambda_mean_grad > 0.0,
                    _compute_center,
                    lambda _: np.asarray(0.0, dtype=grads_xi.dtype),
                    operand=None,
                )
            else:
                center_term = np.asarray(0.0, dtype=grads_xi.dtype)

            # ISM
            if loss.lambda_ism > 0.0:

                def _compute_ism(_):
                    beta = loss.beta
                    iw = _iw_static.astype(grads_xi.dtype)
                    gnorm = 0.5 * (beta**2) * np.sum(iw * (grads_xi**2), axis=1)
                    laps = energy_scale * vmap(lambda x: compute_laplacian_jvp(params, x))(xi)
                    return lambda_ism * _weighted_sample_mean(gnorm - beta * laps, xi_obj_w)

                ism_term = cond(
                    lambda_ism > 0.0,
                    _compute_ism,
                    lambda _: np.asarray(0.0, dtype=grads_xi.dtype),
                    operand=None,
                )
            else:
                ism_term = np.asarray(0.0, dtype=grads_xi.dtype)

            # Sobolev
            if loss.lambda_sobolev > 0.0:
                _sw_static = loss.sobolev_weights  # (D,) per-CV weights

                def _compute_sobolev(_):
                    sw = _sw_static.astype(grads_xi.dtype)
                    s_xi = _weighted_sample_mean(np.sum(sw * (grads_xi**2), axis=1), xi_obj_w)
                    s_si = _weighted_sample_mean(np.sum(sw * (grads_si**2), axis=1), si_obj_w)
                    return lambda_sobolev * (s_xi + s_si)

                sobolev_term = cond(
                    lambda_sobolev > 0.0,
                    _compute_sobolev,
                    lambda _: np.asarray(0.0, dtype=grads_xi.dtype),
                    operand=None,
                )
            else:
                sobolev_term = np.asarray(0.0, dtype=grads_xi.dtype)

            ps, _ = unpack(params)
            return cost((vesper_term, center_term, ism_term, sobolev_term), ps)

    else:
        # Base-only path: no gradients needed — native batched forward pass.
        def objective(params, xi, si):
            xi, xi_obj_w, _ = _prepare_vesper_samples(xi)
            si, si_obj_w, _ = _prepare_vesper_samples(si)
            energy_scale = _loss_energy_scale(loss, xi.dtype)

            n_xi = xi.shape[0]
            pts_fused = np.concatenate([xi, si], axis=0)
            G_fused = energy_scale * model.apply(params, pts_fused).reshape(-1)
            Gxi, Gsi = G_fused[:n_xi], G_fused[n_xi:]

            vesper_term = _vesper_base_term(Gxi, Gsi, xi_obj_w, si_obj_w)

            zero = np.asarray(0.0, dtype=xi.dtype)
            ps, _ = unpack(params)
            return cost((vesper_term, zero, zero, zero), ps)

    return objective


@dispatch.abstract
def build_cost_function(loss, reg):  # pylint: disable=W0613
    """
    Given a loss and regularizer, it builds a regularized cost function that takes
    a set of model parameters and the error differences between such model's
    predictions at some target values.
    """


@dispatch
def build_cost_function(loss: VESPERLoss, reg: L2Regularization):  # noqa: F811
    # pylint: disable=C0116,E0102
    """Unified VESPER cost: 4-tuple (vesper, center, ism, sobolev) + L2."""
    r = reg.coeff
    _lmg = loss.lambda_mean_grad
    _lism = loss.lambda_ism
    _lsob = loss.lambda_sobolev

    def cost(errors, ps):
        vesper_term, center_term, ism_term, sobolev_term = errors
        dtype = vesper_term.dtype
        return (
            vesper_term
            + np.asarray(_lmg, dtype=dtype) * center_term
            + np.asarray(_lism, dtype=dtype) * ism_term
            + np.asarray(_lsob, dtype=dtype) * sobolev_term
            + np.asarray(r, dtype=dtype) * sum_squares(ps)
        )

    return cost


def resolve_loss_weight_spec(spec, n_cvs):
    """
    Maps a scalar-or-vector regularizer weight to ``(scale, per_cv_weights)``.

    A non-positive scalar disables the term, and a vector needs one entry per CV.
    """
    arr = onp.asarray(spec, dtype=onp.float32)
    if arr.ndim == 0:
        scale = float(arr)
        if scale <= 0.0:
            return 0.0, None
        return scale, None
    weights = arr.reshape(-1)
    if weights.shape[0] != n_cvs:
        raise ValueError(f"Regularizer weight length {weights.shape[0]} does not match {n_cvs} CVs")
    if not onp.any(weights > 0.0):
        return 0.0, None
    return 1.0, weights


def build_loss(kT, periodic_mask, mean_grad_weights, ism_weights, sobolev_weights):
    """Builds the :class:`VESPERLoss` for the given regularizer weights."""
    n_cvs = len(periodic_mask)
    lambda_mean_grad, center_weights = resolve_loss_weight_spec(mean_grad_weights, n_cvs)
    lambda_ism, ism_vector = resolve_loss_weight_spec(ism_weights, n_cvs)
    lambda_sobolev, sobolev_vector = resolve_loss_weight_spec(sobolev_weights, n_cvs)

    beta_ism = 1.0 / float(kT) if (lambda_ism > 0.0 or lambda_sobolev > 0.0) else 0.0
    return VESPERLoss(
        beta=beta_ism,
        lambda_mean_grad=max(lambda_mean_grad, 0.0),
        lambda_ism=max(lambda_ism, 0.0),
        lambda_sobolev=max(lambda_sobolev, 0.0),
        periodic_mask=periodic_mask,
        center_weights=center_weights,
        ism_weights=ism_vector,
        sobolev_weights=sobolev_vector,
        energy_scale=kT,
    )
