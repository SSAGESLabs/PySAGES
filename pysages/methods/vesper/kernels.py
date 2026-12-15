# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Compiled kernels of VESPER.

The per-replica step kernel advances the auxiliary walkers and evaluates the bias of one replica.
The fused single-replica kernel adds the end-of-epoch fit to that step. The epoch kernel fits the
network on the pooled data of all replicas and draws the exchange decisions.
"""

from functools import partial

import jax
import numpy
from jax import grad, jit
from jax import numpy as np
from jax import random, value_and_grad, vmap
from jax.lax import scan

from pysages.methods.restraints import apply_restraints
from pysages.ml.utils import pack, unpack
from pysages.typing import NamedTuple

from .objectives import L2Regularization, build_objective_function
from .optimizers import _rebase_raw_optimizer_state
from .state import (
    EpochOutput,
    NNData,
    StepState,
    VesperState,
    flatten_snis_diagnostics,
)
from .training import (
    build_fullbatch_snis_fitting_function,
    build_minibatch_fitting_function,
    build_single_epoch_trainer,
    zero_snis_diagnostics,
)

# Multipliers of the (VESPER, mean-gradient, ISM, Sobolev) terms of the loss; the objective takes
# them as an input, and they are constant.
UNIT_REGULARIZER_SCALES = (1.0, 1.0, 1.0, 1.0)
_WALKER_DTYPES = {"float32": np.float32, "float64": np.float64}


class _PosView(NamedTuple):
    positions: object
    indices: object


def _cast_floating_tree(tree, dtype):
    if dtype is None:
        return tree
    return jax.tree_util.tree_map(
        lambda a: (
            np.asarray(a, dtype=dtype)
            if hasattr(a, "dtype") and np.issubdtype(a.dtype, np.floating)
            else a
        ),
        tree,
    )


def build_replica_step_kernel(
    model_apply,
    *,
    alpha,
    kT,
    dims,
    gamma_si,
    dt_si,
    xi_warmup_steps,
    si_warmup_steps,
    periodic_axes,
    cv_periods,
    grid_lower,
    grid_upper,
    xi_restraints,
    si_restraints,
    force_clip_kT,
    hist_periods_xi,
    hist_periods_si,
    hist_offsets,
    external_force_fn,
    bias_cap_kT=None,
    force_clip_target="both",
    walker_metropolis=False,
    walker_independence=None,
    walker_dtype=None,
    has_physical_bias=True,
):
    """
    Builds the per-replica step kernel.

    The kernel evaluates the bias network on the physical system and on the auxiliary walkers,
    applies the optional force clip or bias cap and restraints and advances the walkers by one
    Langevin step. It neither reads nor writes any training state.

    With ``bias_cap_kT`` the deployed energy is ``c * tanh((G - g_ref) / c)`` and the forces are
    its gradient; ``g_ref`` is then an argument of ``core_step`` and ``cv_forces``. The entry
    ``cv_forces(params_packed, std, pts, g_ref=None)`` of the returned dictionary gives the
    forces on a stack of collective-variable points, before warmup masking and restraints.

    ``force_clip_target`` selects the rows the force clip applies to: ``"both"`` (released
    behaviour), ``"md"`` (the physical system only) or ``"walkers"`` (the walkers only).
    ``walker_metropolis=True`` turns the walker step into a Metropolis-adjusted Langevin step:
    the Euler-Langevin move (with the deployed, possibly clipped, drift) is a proposal accepted
    with the Metropolis-Hastings ratio for ``exp(-alpha * E / kT)``, where ``E`` is the deployed
    energy (``kT * G``, or the capped energy), so the walkers sample that law exactly whatever
    the clip, to the numerical tolerance of the proposal density. A harmonic walker restraint
    adds its energy to the target and its drift to both proposal densities. That restraint
    remains active during walker warmup, when the neural part of the target is switched off.

    ``walker_dtype`` (``None``, ``"float32"`` or ``"float64"``) casts the auxiliary walkers and
    the walker-side energy/force evaluation to that floating-point precision while keeping physical
    coordinates in their simulation dtype. Setting ``has_physical_bias=False`` skips the physical
    bias computation when the bias force on the physical system is identically zero. The returned
    dictionary also exposes ``phys_cv_bias`` (physical CV force before pullback to atomic
    coordinates) and, when ``walker_metropolis=True``, ``walker_scan`` (an XLA-compiled multi-step
    MALA loop that caches current energies and forces across steps while preserving the exact
    per-step PRNG sequence).

    ``walker_independence`` (a :class:`~.config.WalkerIndependence`, or ``None``) adds the entry
    ``independence_move`` (see :func:`_build_independence_move`); with ``None`` it is ``None``
    and the step is unchanged.
    """
    if force_clip_target not in ("both", "md", "walkers"):
        raise ValueError(
            f"force_clip_target must be 'both', 'md' or 'walkers', got {force_clip_target!r}"
        )
    _clip_rows = force_clip_target
    _metropolis = bool(walker_metropolis)
    if walker_dtype is not None and walker_dtype not in _WALKER_DTYPES:
        raise ValueError(f"walker_dtype must be None, 'float32' or 'float64', got {walker_dtype!r}")
    _walker_dtype = _WALKER_DTYPES[walker_dtype] if walker_dtype is not None else None
    _has_physical_bias = bool(has_physical_bias)
    _force_clip_kT = force_clip_kT
    _bias_cap_kT = None if bias_cap_kT is None else float(bias_cap_kT)

    def scalar_energy_packed(params_packed, x):
        return model_apply(params_packed, x.reshape(1, -1)).squeeze()

    batched_force_packed = jit(vmap(grad(scalar_energy_packed, argnums=1), in_axes=(None, 0)))

    def capped_energy_packed(params_packed, g_ref, x):
        g = scalar_energy_packed(params_packed, x)
        return _bias_cap_kT * np.tanh((g - g_ref) / _bias_cap_kT)

    batched_force_capped = jit(vmap(grad(capped_energy_packed, argnums=2), in_axes=(None, None, 0)))
    batched_value_force = jit(
        vmap(value_and_grad(scalar_energy_packed, argnums=1), in_axes=(None, 0))
    )
    batched_value_force_capped = jit(
        vmap(value_and_grad(capped_energy_packed, argnums=2), in_axes=(None, None, 0))
    )

    period_lo, period_size = [], []
    for p in cv_periods:
        if p is not None:
            period_lo.append(p[0])
            period_size.append(p[1] - p[0])
        else:
            period_lo.append(0.0)
            period_size.append(1.0)
    period_lo = np.array(period_lo)
    period_size = np.array(period_size)

    @jit
    def wrap_pbc(particles, periodic_mask):
        lo = period_lo.astype(particles.dtype)
        size = period_size.astype(particles.dtype)
        if particles.ndim > 1:
            lo = lo.reshape((1,) * (particles.ndim - 1) + (-1,))
            size = size.reshape((1,) * (particles.ndim - 1) + (-1,))
        mask = periodic_mask.astype(particles.dtype)
        if particles.ndim > 1:
            mask = mask.reshape((1,) * (particles.ndim - 1) + (-1,))
        wrapped = lo + (particles - lo) % size
        return wrapped * mask + particles * (np.asarray(1.0, dtype=particles.dtype) - mask)

    _alpha = float(alpha)
    _kT = float(kT)
    _method_dims = int(dims)
    _xi_warmup_steps = int(xi_warmup_steps)
    _si_warmup_steps = int(si_warmup_steps)
    _periodic_mask = np.array(periodic_axes)
    _dt_si = float(dt_si)
    _gamma_si = float(gamma_si)

    def scale_forces(raw_forces, std, has_physical_row=True):
        std_arr = np.asarray(std, dtype=raw_forces.dtype)
        forces = std_arr * raw_forces
        if (
            _force_clip_kT is not None
            and _force_clip_kT > 0
            and (has_physical_row or _clip_rows != "md")
        ):
            clip_norm = np.asarray(_force_clip_kT, dtype=forces.dtype) * std_arr
            force_norms = np.sqrt(np.sum(forces * forces, axis=1, keepdims=True))
            safe_norms = np.maximum(force_norms, np.asarray(1e-12, dtype=forces.dtype))
            scale = np.minimum(np.asarray(1.0, dtype=forces.dtype), clip_norm / safe_norms)
            if has_physical_row and _clip_rows != "both":
                # Row 0 of the fused stack is the physical system, the rest are walkers.
                is_md = (np.arange(forces.shape[0]) == 0).reshape(-1, 1)
                keep = is_md if _clip_rows == "walkers" else ~is_md
                scale = np.where(keep, np.asarray(1.0, dtype=forces.dtype), scale)
            forces = forces * scale
        return forces

    def cv_forces(params_packed, std, pts, g_ref=None, has_physical_row=True):
        """Deployed forces on a stack of CV points: gradient of the network, then clip or cap."""
        if _bias_cap_kT is None:
            raw_forces = batched_force_packed(params_packed, pts)
        else:
            raw_forces = batched_force_capped(params_packed, g_ref, pts)
        return scale_forces(raw_forces, std, has_physical_row)

    def energy_and_forces(params_packed, std, pts, g_ref, has_physical_row):
        if _bias_cap_kT is None:
            values, raw_forces = batched_value_force(params_packed, pts)
        else:
            values, raw_forces = batched_value_force_capped(params_packed, g_ref, pts)
        return np.asarray(std, values.dtype) * values, scale_forces(
            raw_forces, std, has_physical_row
        )

    def deployed_energy(params_packed, std, pts, g_ref=None):
        """Energy (physical units) whose law the walkers target, one value per row."""
        g = model_apply(params_packed, pts).reshape(-1)
        if _bias_cap_kT is not None:
            g = _bias_cap_kT * np.tanh((g - g_ref) / _bias_cap_kT)
        return np.asarray(std, dtype=g.dtype) * g

    def periodic_delta(d):
        mask = _periodic_mask.astype(d.dtype).reshape(1, -1)
        size = period_size.astype(d.dtype).reshape(1, -1)
        wrapped = d - size * np.round(d / size)
        return wrapped * mask + d * (np.asarray(1.0, dtype=d.dtype) - mask)

    proposal_var = 2 * _dt_si * _kT / _gamma_si if _metropolis else None
    periodic_lengths = [
        p[1] - p[0] for p, axis in zip(cv_periods, periodic_axes) if _metropolis and axis
    ]
    images_per_side = 0
    if periodic_lengths:
        # The first omitted image is at least (images_per_side + 1/2) periods away.
        relative_var = proposal_var / min(periodic_lengths) ** 2
        images_per_side = max(1, int(numpy.ceil(numpy.sqrt(0.25 + 80 * relative_var) - 0.5)))
        if images_per_side > 16:
            raise ValueError("The walker proposal is too broad for the wrapped Gaussian evaluator")
    _image_shifts = numpy.arange(-images_per_side, images_per_side + 1, dtype=numpy.float64)

    def restraint_energy(pts, restraints=si_restraints):
        if restraints is None:
            return np.zeros(pts.shape[0], dtype=pts.dtype)
        lo, hi, kl, kh = (np.asarray(a, dtype=pts.dtype) for a in restraints)
        zero = np.asarray(0.0, dtype=pts.dtype)
        below = np.where(pts < lo, pts - lo, zero)
        above = np.where(pts > hi, pts - hi, zero)
        return np.asarray(0.5, dtype=pts.dtype) * np.sum(kl * below**2 + kh * above**2, axis=1)

    def log_wrapped_gaussian(r, var):
        """
        Log density, up to a constant, of the Langevin proposal at offset ``r`` from its mean.

        The periodic density sums images about the minimum-image offset. The first omitted
        image contributes at most exp(-40) relative to the nearest. Other axes use a plain
        Gaussian.
        """
        inv_2var = np.asarray(0.5 / var, dtype=r.dtype)
        if not periodic_lengths:
            return -np.sum(r**2, axis=1) * inv_2var
        r = periodic_delta(r)
        mask = _periodic_mask.reshape(1, -1)
        if images_per_side == 1:
            size = period_size.astype(r.dtype).reshape(1, -1)
            wrapped = np.logaddexp(
                np.logaddexp(-((r - size) ** 2) * inv_2var, -(r**2) * inv_2var),
                -((r + size) ** 2) * inv_2var,
            )
        else:
            shifts = (period_size.reshape(-1, 1) * _image_shifts.reshape(1, -1)).astype(r.dtype)
            images = -((r[..., None] + shifts[None]) ** 2) * inv_2var
            wrapped = jax.nn.logsumexp(images, axis=-1)
        return np.sum(np.where(mask, wrapped, -(r**2) * inv_2var), axis=1)

    def _eval_cv_bias(force_row, xi):
        cv_bias = (1.0 - _alpha) * force_row
        if xi_restraints is not None:
            lo, hi, kl, kh = xi_restraints
            f_rest = apply_restraints(lo, hi, kl, kh, xi.reshape(_method_dims))
            cv_bias = cv_bias + (-f_rest)
        return cv_bias

    def phys_cv_bias(params_packed, std, xi, xi_mask, g_ref=None):
        """Deployed physical CV force before pulling back to Cartesian coordinates."""
        f_xi = cv_forces(params_packed, std, xi.reshape(1, -1), g_ref)[0:1]
        force = (f_xi * np.asarray(xi_mask, dtype=f_xi.dtype)).flatten()
        return _eval_cv_bias(force, xi)

    def _cast_restraints(restraints, dtype):
        if restraints is None:
            return None
        return tuple(np.asarray(arr, dtype=dtype) for arr in restraints)

    def _mala_transition(
        walkers,
        walker_key,
        energy_cur,
        force_cur,
        restraint_force_cur,
        restraint_energy_cur,
        walker_params,
        walker_std,
        si_mask,
        walker_g_ref,
        walker_restraints,
    ):
        """One MALA step carrying ``(energy, force)`` across steps with exact PRNG order."""
        dtype = walkers.dtype
        alpha_scalar = np.asarray(_alpha, dtype=dtype)
        drift_scale = np.asarray(_alpha * _dt_si / _gamma_si, dtype=dtype)
        restraint_scale = np.asarray(_dt_si / _gamma_si, dtype=dtype)
        noise_scale = np.asarray(numpy.sqrt(2.0 * _dt_si * _kT / _gamma_si), dtype=dtype)
        inv_kT = np.asarray(1.0 / _kT, dtype=dtype)

        next_key, noise_key = random.split(walker_key, 2)
        drift_cur = -drift_scale * (force_cur * si_mask)
        if walker_restraints is not None:
            drift_cur = drift_cur - restraint_scale * restraint_force_cur
        noise = random.normal(noise_key, shape=walkers.shape, dtype=dtype)
        proposal = wrap_pbc(walkers + drift_cur + noise_scale * noise, _periodic_mask)

        next_key, accept_key = random.split(next_key, 2)
        energy_prop, force_prop = energy_and_forces(
            walker_params, walker_std, proposal, walker_g_ref, False
        )
        drift_prop = -drift_scale * (force_prop * si_mask)
        if walker_restraints is not None:
            lo, hi, kl, kh = walker_restraints
            restraint_force_prop = apply_restraints(lo, hi, kl, kh, proposal)
            restraint_energy_prop = restraint_energy(proposal, walker_restraints)
            drift_prop = drift_prop - restraint_scale * restraint_force_prop
        else:
            restraint_force_prop = None
            restraint_energy_prop = None

        displacement = periodic_delta(proposal - walkers)
        log_q_fwd = log_wrapped_gaussian(displacement - drift_cur, proposal_var)
        log_q_bwd = log_wrapped_gaussian(-displacement - drift_prop, proposal_var)
        delta_energy = alpha_scalar * (energy_prop - energy_cur) * si_mask
        if walker_restraints is not None:
            delta_energy = delta_energy + (restraint_energy_prop - restraint_energy_cur)
        log_accept = -delta_energy * inv_kT + log_q_bwd - log_q_fwd
        uniform_draw = random.uniform(accept_key, shape=log_accept.shape, dtype=log_accept.dtype)
        accept = np.log(uniform_draw) < log_accept

        next_walkers = np.where(accept[:, None], proposal, walkers)
        next_energy = np.where(accept, energy_prop, energy_cur)
        next_force = np.where(accept[:, None], force_prop, force_cur)
        if walker_restraints is not None:
            next_restraint_force = np.where(
                accept[:, None], restraint_force_prop, restraint_force_cur
            )
            next_restraint_energy = np.where(accept, restraint_energy_prop, restraint_energy_cur)
        else:
            next_restraint_force = None
            next_restraint_energy = None
        accepted_fraction = np.mean(accept, dtype=np.float32)
        return (
            next_walkers,
            next_key,
            next_energy,
            next_force,
            next_restraint_force,
            next_restraint_energy,
            accepted_fraction,
        )

    def core_step(
        si, xi_key, si_key, params_packed, std, masks, xi, Jxi, pos, ids, bias_shape, g_ref=None
    ):
        """Advance the walkers, returning the bias, state updates and optional MALA fraction."""
        next_xi_key, _ = random.split(xi_key, 2)

        if _walker_dtype is None:
            # Fuse xi and si force evaluation for XLA efficiency
            pts_fused = np.concatenate([xi.reshape(1, -1), si], axis=0)
            if _metropolis:
                values_x, forces = energy_and_forces(params_packed, std, pts_fused, g_ref, True)
                energy_cur = values_x[1:]
                force_cur = forces[1:]
            else:
                forces = cv_forces(params_packed, std, pts_fused, g_ref)
                energy_cur = None
                force_cur = forces[1:]

            # ``masks`` holds 1.0 or 0.0 for the (xi, si) warmup regimes, decided on the host
            xi_mask = np.asarray(masks[0], dtype=forces.dtype)
            si_mask = np.asarray(masks[1], dtype=forces.dtype)
            force_xi = (forces[0:1] * xi_mask).flatten()
            cv_bias = _eval_cv_bias(force_xi, xi)
            walkers = si
            walker_params, walker_std, walker_g_ref = params_packed, std, g_ref
            walker_restraints = si_restraints
        else:
            cv_bias = phys_cv_bias(params_packed, std, xi, masks[0], g_ref)
            dtype = _walker_dtype
            walkers = np.asarray(si, dtype=dtype)
            walker_params = _cast_floating_tree(params_packed, dtype)
            walker_std = np.asarray(std, dtype=dtype)
            walker_g_ref = None if g_ref is None else np.asarray(g_ref, dtype=dtype)
            si_mask = np.asarray(masks[1], dtype=dtype)
            if _metropolis:
                energy_cur, force_cur = energy_and_forces(
                    walker_params, walker_std, walkers, walker_g_ref, False
                )
            else:
                energy_cur = None
                force_cur = cv_forces(
                    walker_params, walker_std, walkers, walker_g_ref, has_physical_row=False
                )
            walker_restraints = _cast_restraints(si_restraints, dtype)

        bias = np.reshape(Jxi.T @ cv_bias, bias_shape)
        if external_force_fn is not None:
            eforce, _ = external_force_fn(pos, ids)
            bias -= np.asarray(eforce, dtype=bias.dtype)

        if _metropolis:
            if walker_restraints is not None:
                lo, hi, kl, kh = walker_restraints
                restraint_force_cur = apply_restraints(lo, hi, kl, kh, walkers)
                restraint_energy_cur = restraint_energy(walkers, walker_restraints)
            else:
                restraint_force_cur = None
                restraint_energy_cur = None
            next_walkers, next_si_key, _, _, _, _, accepted_fraction = _mala_transition(
                walkers,
                si_key,
                energy_cur,
                force_cur,
                restraint_force_cur,
                restraint_energy_cur,
                walker_params,
                walker_std,
                si_mask,
                walker_g_ref,
                walker_restraints,
            )
        else:
            next_si_key, noise_key = random.split(si_key, 2)
            w_dtype = walkers.dtype
            walker_forces = force_cur * si_mask
            si_step = -np.asarray(_alpha * _dt_si / _gamma_si, dtype=w_dtype) * walker_forces
            si_noise = random.normal(noise_key, shape=walkers.shape, dtype=w_dtype)
            si_step = si_step + (
                np.asarray(numpy.sqrt(2.0 * _dt_si * _kT / _gamma_si), dtype=w_dtype) * si_noise
            )
            if walker_restraints is not None:
                lo, hi, kl, kh = walker_restraints
                f_rest = apply_restraints(lo, hi, kl, kh, walkers)
                si_step = si_step - (np.asarray(_dt_si / _gamma_si, dtype=w_dtype) * f_rest)
            next_walkers = wrap_pbc(walkers + si_step, _periodic_mask)
            accepted_fraction = None
        return bias, next_walkers, next_xi_key, next_si_key, accepted_fraction

    if _metropolis:

        def walker_scan(si, si_key, params_packed, std, si_mask_val, g_ref, n_steps):
            """Run ``n_steps`` cached MALA steps, returning ``(si, si_key, accepted_sum)``."""
            dtype = _walker_dtype if _walker_dtype is not None else si.dtype
            walkers_init = np.asarray(si, dtype=dtype)
            walker_params = _cast_floating_tree(params_packed, _walker_dtype)
            walker_std = np.asarray(std, dtype=dtype)
            walker_g_ref = None if g_ref is None else np.asarray(g_ref, dtype=dtype)
            si_mask = np.asarray(si_mask_val, dtype=dtype)
            walker_restraints = _cast_restraints(si_restraints, dtype)

            energy_init, force_init = energy_and_forces(
                walker_params, walker_std, walkers_init, walker_g_ref, False
            )
            if walker_restraints is not None:
                lo, hi, kl, kh = walker_restraints
                restraint_force_init = apply_restraints(lo, hi, kl, kh, walkers_init)
                restraint_energy_init = restraint_energy(walkers_init, walker_restraints)
            else:
                restraint_force_init = None
                restraint_energy_init = None
            init_carry = (
                walkers_init,
                si_key,
                energy_init,
                force_init,
                restraint_force_init,
                restraint_energy_init,
            )

            def step_body(carry, _):
                (
                    cur_walkers,
                    cur_key,
                    energy_cur,
                    force_cur,
                    restraint_force_cur,
                    restraint_energy_cur,
                ) = carry
                (
                    next_walkers,
                    next_key,
                    next_energy,
                    next_force,
                    next_restraint_force,
                    next_restraint_energy,
                    accepted_fraction,
                ) = _mala_transition(
                    cur_walkers,
                    cur_key,
                    energy_cur,
                    force_cur,
                    restraint_force_cur,
                    restraint_energy_cur,
                    walker_params,
                    walker_std,
                    si_mask,
                    walker_g_ref,
                    walker_restraints,
                )
                return (
                    next_walkers,
                    next_key,
                    next_energy,
                    next_force,
                    next_restraint_force,
                    next_restraint_energy,
                ), accepted_fraction

            final_carry, acc_series = scan(step_body, init_carry, None, length=int(n_steps))
            final_walkers, final_key = final_carry[0], final_carry[1]
            return final_walkers, final_key, np.sum(acc_series, dtype=np.float64)

    else:
        walker_scan = None

    independence_move = None
    if walker_independence is not None:
        independence_move = _build_independence_move(
            walker_independence,
            alpha=_alpha,
            kT=_kT,
            periodic_axes=periodic_axes,
            period_lo=period_lo,
            period_size=period_size,
            wrap_pbc=wrap_pbc,
            deployed_energy=deployed_energy,
            restraint_energy=restraint_energy,
        )

    return {
        "core_step": core_step,
        "cv_forces": cv_forces,
        "phys_cv_bias": phys_cv_bias,
        "walker_scan": walker_scan,
        "independence_move": independence_move,
        "has_physical_bias": _has_physical_bias,
        "external_force_fn": external_force_fn,
        "bias_cap_kT": _bias_cap_kT,
        "wrap_pbc": wrap_pbc,
        "dims": _method_dims,
        "xi_warmup_steps": _xi_warmup_steps,
        "si_warmup_steps": _si_warmup_steps,
        "hist_periods_xi": int(hist_periods_xi),
        "hist_periods_si": int(hist_periods_si),
        "hist_offsets": int(hist_offsets),
    }


#: Largest number of (walker, center, dimension) differences held at once by the KDE.
_KDE_CHUNK_ELEMENTS = 2**23


def _build_independence_move(
    spec,
    *,
    alpha,
    kT,
    periodic_axes,
    period_lo,
    period_size,
    wrap_pbc,
    deployed_energy,
    restraint_energy,
):
    """
    Builds the independence Metropolis-Hastings move of the walkers of one replica.

    Returns the jitted ``move(si, rows, key, params_packed, std, si_mask, g_ref=None) ->
    (si, accepted_fraction)``. Up to ``spec.centers`` rows of ``rows`` (the collective-variable
    rows of the simulated system), drawn without replacement with ``key``, are the centers of
    the proposal ``q = (1 - w) * KDE(centers, sigma) + w * broad``. Each walker proposes
    ``y ~ q`` and accepts it with ``log a = -(U(y) - U(x)) / kT + log q(x) - log q(y)``, where
    ``U = si_mask * alpha * E + R``, ``E`` is the deployed energy and ``R`` is the walker
    restraint energy. During warmup ``si_mask = 0`` and the restraint remains active. At fixed
    parameters the proposal is independent of the walker position. Proposals with a non-finite
    energy or a NaN ratio are rejected.

    On periodic axes the kernel sums the nearest image and its two neighbors. With
    ``sigma <= P / 8`` the first omitted weight is at most ``exp(-64)`` relative to the nearest.
    The broad component is uniform over the period
    on periodic axes and the Gaussian ``N(mean, s ** 2)`` on the others, with ``mean`` and ``s``
    the mean and standard deviation of the centers and ``s >= sigma``. ``log q`` is evaluated in
    chunks of walkers so that no ``(walkers, centers, dims)`` array is formed.
    """
    sigma = float(spec.sigma)
    kappa = float(spec.broad_weight)
    max_centers = int(spec.centers)
    periodic = numpy.asarray(periodic_axes, dtype=bool)
    sizes = numpy.asarray(period_size, dtype=numpy.float64)
    if periodic.any() and sigma > sizes[periodic].min() / 8.0:
        raise ValueError(
            f"walker_independence.sigma = {sigma} exceeds one eighth of the smallest period "
            f"({sizes[periodic].min() / 8.0:.6g}) supported by the wrapped KDE"
        )
    dims = int(periodic.size)
    per = np.asarray(periodic, dtype=np.float32)
    lo = np.asarray(period_lo, dtype=np.float32)
    size = np.asarray(period_size, dtype=np.float32)
    mask = np.asarray(periodic)
    log_w_local = float(numpy.log1p(-kappa)) if kappa < 1.0 else -numpy.inf
    log_w_broad = float(numpy.log(kappa)) if kappa > 0.0 else -numpy.inf
    log_norm_local = -0.5 * dims * float(numpy.log(2.0 * numpy.pi * sigma**2))
    log_uniform = -float(numpy.sum(numpy.log(sizes[periodic])))
    beta0 = float(alpha) / float(kT)

    def log_q(z, centers, mean, scale):
        # float32 whatever the dtype of the walkers: the KDE dominates the cost of the move.
        z, centers = z.astype(np.float32), centers.astype(np.float32)
        mean, scale = mean.astype(np.float32), scale.astype(np.float32)
        n, k = z.shape[0], centers.shape[0]
        chunk = max(1, min(n, _KDE_CHUNK_ELEMENTS // max(1, k * dims)))
        n_chunks = -(-n // chunk)
        padded = np.concatenate([z, np.zeros((n_chunks * chunk - n, dims), z.dtype)], axis=0)

        def kde(block):
            d = block[:, None, :] - centers[None, :, :]
            d = d - per * size * np.round(d / size)
            log_kernel = -(d**2) / (2.0 * sigma**2)
            if periodic.any():
                left = -((d - size) ** 2) / (2.0 * sigma**2)
                right = -((d + size) ** 2) / (2.0 * sigma**2)
                log_kernel = np.where(
                    mask, np.logaddexp(log_kernel, np.logaddexp(left, right)), log_kernel
                )
            return jax.nn.logsumexp(np.sum(log_kernel, axis=-1), axis=1)

        lse = jax.lax.map(kde, padded.reshape(n_chunks, chunk, dims)).reshape(-1)[:n]
        lse = lse.astype(np.float32)
        local = log_w_local - numpy.log(k) + log_norm_local + lse
        zs = (z - mean) / scale
        gauss = -0.5 * zs * zs - np.log(scale) - 0.5 * numpy.log(2.0 * numpy.pi)
        broad = log_w_broad + log_uniform + np.sum((1.0 - per) * gauss, axis=1)
        return np.logaddexp(local, broad)

    @jit
    def move(si, rows, key, params_packed, std, si_mask, g_ref=None):
        n = si.shape[0]
        k = min(max_centers, rows.shape[0])
        k_c, k_pick, k_loc, k_mix, k_uni, k_gau, k_acc = random.split(key, 7)
        centers = rows[random.permutation(k_c, rows.shape[0])[:k]].astype(si.dtype)
        mean = np.mean(centers, axis=0)
        scale = np.maximum(np.std(centers, axis=0), np.asarray(sigma, dtype=si.dtype))
        local = centers[random.randint(k_pick, (n,), 0, k)]
        local = local + sigma * random.normal(k_loc, si.shape, si.dtype)
        uniform = lo + size * random.uniform(k_uni, si.shape, si.dtype)
        gauss = mean + scale * random.normal(k_gau, si.shape, si.dtype)
        broad = np.where(mask.reshape(1, -1), uniform, gauss)
        is_broad = random.uniform(k_mix, (n,), si.dtype) < kappa
        y = wrap_pbc(np.where(is_broad[:, None], broad, local), mask).astype(si.dtype)

        e_x = deployed_energy(params_packed, std, si, g_ref)
        e_y = deployed_energy(params_packed, std, y, g_ref)
        on = np.asarray(si_mask, dtype=si.dtype) > 0
        d_energy = np.where(on, e_y - e_x, np.zeros_like(e_y))
        delta = beta0 * d_energy + (restraint_energy(y) - restraint_energy(si)) / kT
        log_a = -delta + log_q(si, centers, mean, scale) - log_q(y, centers, mean, scale)
        u = random.uniform(k_acc, (n,), log_a.dtype)
        accept = np.isfinite(e_y) & ~np.isnan(log_a) & (np.log(u) < log_a)
        return np.where(accept[:, None], y, si), np.mean(accept.astype(np.float32))

    return move


def build_host_update(
    kernel, cv, helpers, natoms, epoch_fn=None, steps_per_epoch=None, cv_eval=None
):
    """
    Builds ``update(snapshot, state)``, the per-step function of a replica.

    The epoch counter lives on the host. Each step runs one jitted function that takes the
    arrays it changes (:class:`StepState`) and the network parameters as arguments and returns
    only what changed; warmup regimes and logging are decided from the host counter. The
    auxiliary-walker snapshot is written by a second small jitted function on the steps at which
    it is due, and the training function ``epoch_fn`` runs on the host-detected epoch boundary.
    No device value is read on the host.
    """
    core_step = kernel["core_step"]
    dims = int(kernel["dims"])
    xi_warm = int(kernel["xi_warmup_steps"])
    si_warm = int(kernel["si_warmup_steps"])
    period_xi = int(kernel["hist_periods_xi"])
    period_si = int(kernel["hist_periods_si"])
    offset = int(kernel["hist_offsets"])
    bias_shape = (int(natoms), int(helpers.dimensionality()))
    mask_table = {
        (a, b): np.asarray([float(a), float(b)], dtype=np.float32)
        for a in (False, True)
        for b in (False, True)
    }

    def _due(ncalls, period):
        return ncalls > offset and ncalls % period == 0

    capped = kernel.get("bias_cap_kT") is not None

    @jit
    def log_si(rows, idx, si):
        rows = rows.at[idx].set(np.asarray(si, dtype=rows.dtype))
        return rows, (idx + np.asarray(1, dtype=np.int32)) % np.asarray(
            rows.shape[0], dtype=np.int32
        )

    def _write_xi(step_state, xi):
        rows, idx = step_state.xi_epoch_rows, step_state.xi_write_idx
        rows = rows.at[idx].set(np.asarray(xi.reshape(dims), dtype=rows.dtype))
        # Circular buffer: the index wraps so the buffer always holds the most recent rows.
        idx = (idx + np.asarray(1, dtype=np.int32)) % np.asarray(rows.shape[0], dtype=np.int32)
        return rows, idx

    walker_scan = kernel.get("walker_scan")
    decoupled_walkers = (
        walker_scan is not None and steps_per_epoch is not None and cv_eval is not None
    )
    if decoupled_walkers:
        phys_cv_bias = kernel["phys_cv_bias"]
        has_phys_bias = bool(kernel.get("has_physical_bias", True))
        ext_force = kernel.get("external_force_fn")
        epoch_steps = int(steps_per_epoch)

        @partial(jit, static_argnames=("xi_log",))
        def phys_step(step_state, params_packed, std, masks, snapshot, g_ref=None, *, xi_log):
            data = helpers.query(snapshot)
            pos = data.positions[:, :3]
            ids = data.indices
            xi_key, _ = random.split(step_state.xi_key, 2)
            if not has_phys_bias:
                xi = cv_eval(data)
                bias = np.zeros(bias_shape, dtype=pos.dtype)
            else:
                xi, vjp_fn = jax.vjp(lambda p: cv_eval(_PosView(p, ids)), pos)
                cv_bias = phys_cv_bias(params_packed, std, xi, masks[0], g_ref)
                cotangent = np.asarray(cv_bias, dtype=xi.dtype).reshape(xi.shape)
                bias = np.reshape(vjp_fn(cotangent)[0], bias_shape)
                if ext_force is not None:
                    eforce, _ = ext_force(pos, ids)
                    bias = bias - np.asarray(eforce, dtype=bias.dtype)
            if not xi_log:
                return xi, bias, xi_key
            rows, idx = _write_xi(step_state, xi)
            return xi, bias, xi_key, rows, idx

        @partial(jit, static_argnames=("n_steps",))
        def advance_walkers(
            si, si_key, mala_acceptance, params_packed, std, si_mask_val, g_ref, *, n_steps
        ):
            next_si, next_si_key, acc_sum = walker_scan(
                si, si_key, params_packed, std, si_mask_val, g_ref, n_steps
            )
            batch_acc = np.asarray((acc_sum, n_steps), dtype=np.float64)
            next_acc = batch_acc if mala_acceptance is None else mala_acceptance + batch_acc
            return next_si, next_si_key, next_acc

        def _walker_flush_steps(step_count):
            # Compute flush chunk purely from ``step_count`` so repeated OpenMM
            # once_per_step callbacks and checkpoint restarts reproduce exact chunks.
            is_warm_end = si_warm > 0 and step_count == si_warm
            if not (is_warm_end or _due(step_count, period_si) or step_count % epoch_steps == 0):
                return 0
            prev_epoch_step = ((step_count - 1) // epoch_steps) * epoch_steps
            prev_warm_step = si_warm if (0 < si_warm < step_count) else 0
            prev_si_log_raw = ((step_count - 1) // period_si) * period_si
            prev_si_log_step = prev_si_log_raw if prev_si_log_raw > offset else 0
            prev_flush = max(0, prev_epoch_step, prev_warm_step, prev_si_log_step)
            return step_count - prev_flush

        def _advance_step(previous, train, masks, snapshot, step_count, g_ref, xi_log):
            xi, bias, xi_key, *written = phys_step(
                previous, train.nn_packed, train.nn.std, masks, snapshot, g_ref=g_ref, xi_log=xi_log
            )
            rows, idx = written if xi_log else (previous.xi_epoch_rows, previous.xi_write_idx)
            n_walk = _walker_flush_steps(step_count)
            if n_walk > 0:
                si, si_key, mala_acceptance = advance_walkers(
                    previous.si,
                    previous.si_key,
                    previous.mala_acceptance,
                    train.nn_packed,
                    train.nn.std,
                    masks[1],
                    g_ref,
                    n_steps=n_walk,
                )
            else:
                si, si_key, mala_acceptance = (
                    previous.si,
                    previous.si_key,
                    previous.mala_acceptance,
                )
            return StepState(xi, bias, si, xi_key, si_key, rows, idx, mala_acceptance)

        step_fn = phys_step
    else:

        @partial(jit, static_argnames=("xi_log",))
        def step(step_state, params_packed, std, masks, snapshot, g_ref=None, *, xi_log):
            data = helpers.query(snapshot)
            xi, Jxi = cv(data)
            pos = data.positions[:, :3]
            ids = data.indices
            bias, si, xi_key, si_key, accepted_fraction = core_step(
                step_state.si,
                step_state.xi_key,
                step_state.si_key,
                params_packed,
                std,
                masks,
                xi,
                Jxi,
                pos,
                ids,
                bias_shape,
                g_ref,
            )
            mala_acceptance = step_state.mala_acceptance
            if accepted_fraction is not None:
                step_acceptance = np.asarray((accepted_fraction, 1), dtype=np.float64)
                mala_acceptance = (
                    step_acceptance
                    if mala_acceptance is None
                    else mala_acceptance + step_acceptance
                )
            if not xi_log:
                return xi, bias, si, xi_key, si_key, mala_acceptance
            rows, idx = _write_xi(step_state, xi)
            return xi, bias, si, xi_key, si_key, mala_acceptance, rows, idx

        def _advance_step(previous, train, masks, snapshot, _step_count, g_ref, xi_log):
            xi, bias, si, xi_key, si_key, mala_acceptance, *written = step(
                previous, train.nn_packed, train.nn.std, masks, snapshot, g_ref=g_ref, xi_log=xi_log
            )
            rows, idx = written if xi_log else (previous.xi_epoch_rows, previous.xi_write_idx)
            return StepState(xi, bias, si, xi_key, si_key, rows, idx, mala_acceptance)

        step_fn = step

    def update(snapshot, state):
        if isinstance(snapshot.positions, jax.core.Tracer):
            raise RuntimeError(
                "VESPER keeps its step counter on the host and cannot be traced inside a "
                "compiled simulation loop; run the backend without compiling its step "
                "(for JAX MD, call `pysages.run(method, ..., jit_compile=False)`)."
            )
        ncalls = state.ncalls
        masks = mask_table[(ncalls >= xi_warm, ncalls >= si_warm)]
        ncalls = ncalls + 1
        xi_log = _due(ncalls, period_xi)
        previous, train = state.step, state.train
        g_ref = train.g_ref if capped else None
        new = _advance_step(previous, train, masks, snapshot, ncalls, g_ref, xi_log)
        if _due(ncalls, period_si):
            rows, idx = log_si(train.si_epoch_rows, train.si_write_idx, new.si)
            train = train._replace(si_epoch_rows=rows, si_write_idx=idx)
        if epoch_fn is not None and ncalls % steps_per_epoch == 0:
            train = epoch_fn(train, new.xi_epoch_rows, numpy.int32(ncalls // steps_per_epoch - 1))
        return VesperState(new, train, ncalls)

    update.step = step_fn
    update.log_si = log_si
    if decoupled_walkers:
        update.advance_walkers = advance_walkers
    return update


def _retain_si_snapshots_single(si_snapshots, keep_si, seed, global_epoch):
    n_snapshots = int(si_snapshots.shape[0])
    n_walkers = int(si_snapshots.shape[1])
    if keep_si >= n_walkers:
        return si_snapshots.reshape(n_snapshots * n_walkers, int(si_snapshots.shape[2]))

    walker_ids = np.arange(n_walkers, dtype=np.int32)
    # ``global_epoch`` is a traced int32 on the fused path, so it must not be converted to int.
    replica_key = random.PRNGKey(np.asarray(seed + global_epoch * 2000 + 7, dtype=np.uint32))
    snapshot_keys = random.split(replica_key, n_snapshots)

    def _select_walkers(subkey, walkers):
        idx = random.choice(subkey, walker_ids, shape=(keep_si,), replace=False)
        idx = np.sort(idx)
        return walkers[idx, :]

    retained = vmap(_select_walkers)(snapshot_keys, si_snapshots)
    return retained.reshape(n_snapshots * keep_si, int(si_snapshots.shape[2]))


def _snis_enabled(method):
    return bool(getattr(method, "_snis_active", False))


def build_fused_single_kernel(method):
    """Builds the end-of-epoch training function of a single replica."""
    _use_snis = bool(method._snis_active)
    _K_actual = int(method._minibatch_layout["K_actual"])
    _train_iters = int(method.optimizer.max_iters) if _use_snis else _K_actual
    train_epoch, init_opt = build_single_epoch_trainer(
        method.model,
        method.optimizer,
        max_iters=_train_iters,
        xi_batch_size=method._resolved_xi_batch_size,
        si_batch_size=method._resolved_si_batch_size,
        optimizer_damp_lambda=method.optimizer_damp_lambda,
        use_snis=_use_snis,
        snis_delta_x=float(method.snis_delta_x),
        snis_delta_s=float(method.snis_delta_s),
        snis_delta_x_hard=float(method.snis_delta_x_hard),
        snis_delta_s_hard=float(method.snis_delta_s_hard),
        snis_logw_quantile_x=float(method.snis_logw_quantile_x),
        snis_logw_quantile_s=float(method.snis_logw_quantile_s),
        snis_ess_threshold_x=float(method.snis_ess_threshold_x),
        snis_ess_threshold_s=float(method.snis_ess_threshold_s),
        alpha=float(method.alphas[0]),
        soft_clip_active=bool(method.soft_step_scaling),
        cautious_active=bool(method.cautious_mask),
        center_log_weights=getattr(method, "snis_center_log_weights", False),
        max_backtracks=getattr(method, "snis_max_backtracks", 0),
    )

    _keep_si = int(method._si_training_count)
    _seed = int(method.seed)
    _ema_epoch = int(method.ema_epoch)
    _ema_decay = float(method.ema_decay)
    _bias_cap = method.bias_cap_kT is not None
    _model_apply = method.model.apply

    def _ema_decay_for_epoch(global_epoch_idx):
        return np.where(
            np.asarray(global_epoch_idx, dtype=np.int32) >= np.asarray(_ema_epoch, dtype=np.int32),
            np.asarray(_ema_decay, dtype=np.float32),
            np.asarray(0.0, dtype=np.float32),
        )

    @jit
    def epoch_fn(train_state, xi_epoch_rows, global_epoch_idx):
        """Fits the network on the epoch buffers; ``global_epoch_idx`` is an int32 scalar."""
        local_epoch_idx = np.sum(np.logical_not(np.isnan(train_state.loss_history))).astype(
            np.int32
        )
        reg = np.asarray(UNIT_REGULARIZER_SCALES, dtype=np.float32)
        train_key = random.PRNGKey(
            np.asarray(_seed + global_epoch_idx * 4099 + 17, dtype=np.uint32)
        )
        si_rows_flat = _retain_si_snapshots_single(
            train_state.si_epoch_rows, _keep_si, _seed, global_epoch_idx
        )
        train_result, _ = train_epoch(
            xi_epoch_rows,
            si_rows_flat,
            train_state.nn,
            train_state.opt_state,
            train_key,
            _ema_decay_for_epoch(global_epoch_idx),
            reg,
            train_state.optimizer_global_step,
        )
        train_loss = np.asarray(train_result.loss, dtype=train_state.loss_history.dtype)
        train_fit_steps = np.asarray(
            train_result.fit_steps, dtype=train_state.fit_steps_history.dtype
        )
        optimizer_global_step = np.asarray(
            train_result.optimizer_global_step,
            dtype=train_state.optimizer_global_step.dtype,
        )
        loss_history = train_state.loss_history.at[local_epoch_idx].set(train_loss)
        fit_steps_history = train_state.fit_steps_history.at[local_epoch_idx].set(train_fit_steps)
        snis_row = flatten_snis_diagnostics(train_result.snis_diagnostics)
        snis_diagnostics_history = train_state.snis_diagnostics_history.at[local_epoch_idx].set(
            snis_row
        )
        new_train_state = train_state._replace(
            nn=train_result.nn,
            nn_packed=train_result.nn_packed,
            opt_state=train_result.opt_state,
            optimizer_global_step=optimizer_global_step,
            loss_history=loss_history,
            fit_steps_history=fit_steps_history,
            snis_diagnostics_history=snis_diagnostics_history,
        )
        if _bias_cap:
            # Reference of the bias cap: mean network output of the new parameters over the
            # physical-walker rows that the fit used. It stays fixed until the next fit.
            g_ref = np.mean(_model_apply(train_result.nn_packed, xi_epoch_rows))
            new_train_state = new_train_state._replace(g_ref=np.asarray(g_ref, dtype=np.float32))
        return new_train_state

    return {
        "epoch_fn": epoch_fn,
        "init_opt": init_opt,
        "fit_mode": "snis" if _use_snis else "minibatch",
    }


def _apply_adjacent_swaps(values, mask):
    """Swaps rows ``p`` and ``p + 1`` of ``values`` in order wherever ``mask[p]`` holds."""
    if mask.shape[0] == 0:
        return values

    def body(arr, pair_idx):
        m = mask[pair_idx]
        vi = arr[pair_idx]
        vj = arr[pair_idx + 1]
        arr = arr.at[pair_idx].set(np.where(m, vj, vi))
        arr = arr.at[pair_idx + 1].set(np.where(m, vi, vj))
        return arr, ()

    swapped, _ = scan(body, values, np.arange(mask.shape[0]))
    return swapped


@jit
def swap_masks_block(alpha, kT, G_si_sum, rng_si_even, rng_si_odd, allowed):
    """
    Decides the exchange of the auxiliary walker blocks of neighboring replicas.

    ``G_si_sum`` holds, for each replica, the sum of the energies of its walkers. The walkers have
    the bias ``+alpha_k G``. Even pairs are attempted first, then odd pairs on the sums permuted by
    the accepted even swaps. ``allowed`` (shape ``(R - 1,)``) tells which pairs may swap.
    """
    diff_alpha = alpha[1:] - alpha[:-1]
    scaling = 1.0 / kT
    idx = np.arange(diff_alpha.shape[0])

    delE_even = (diff_alpha * scaling) * (G_si_sum[1:] - G_si_sum[:-1])
    logu_even = np.log(random.uniform(rng_si_even, shape=delE_even.shape))
    mask_even = (logu_even < delE_even) & (idx % 2 == 0) & allowed

    G_after_even = _apply_adjacent_swaps(G_si_sum, mask_even)

    delE_odd = (diff_alpha * scaling) * (G_after_even[1:] - G_after_even[:-1])
    logu_odd = np.log(random.uniform(rng_si_odd, shape=delE_odd.shape))
    mask_odd = (logu_odd < delE_odd) & (idx % 2 == 1) & allowed
    return mask_even, mask_odd


@jit
def swap_masks_per_walker(alpha, kT, G_si_w, rng_si_even, rng_si_odd, allowed):
    """
    Decides the exchange of the auxiliary walkers one by one.

    Each walker slot is an independent single-walker exchange ladder over the same rungs: slot
    ``n`` of replica ``i`` pairs with slot ``n`` of replica ``i + 1``. ``G_si_w`` has shape
    ``(R, N)`` and holds the per-walker energies (already scaled by ``std``). ``allowed`` (shape
    ``(R - 1,)``) tells which pairs of replicas may swap. Returns masks of shape ``(R - 1, N)``.
    """
    diff_alpha = (alpha[1:] - alpha[:-1])[:, None]  # (R-1, 1)
    scaling = 1.0 / kT
    idx = np.arange(diff_alpha.shape[0])[:, None]  # (R-1, 1) pair index
    allowed = allowed[:, None]

    delE_si_even = (diff_alpha * scaling) * (G_si_w[1:] - G_si_w[:-1])  # (R-1, N)
    logu_si_even = np.log(random.uniform(rng_si_even, shape=delE_si_even.shape))
    mask_si_even = (logu_si_even < delE_si_even) & (idx % 2 == 0) & allowed

    G_si_after_even = _apply_adjacent_swaps(G_si_w, mask_si_even)
    delE_si_odd = (diff_alpha * scaling) * (G_si_after_even[1:] - G_si_after_even[:-1])
    logu_si_odd = np.log(random.uniform(rng_si_odd, shape=delE_si_odd.shape))
    mask_si_odd = (logu_si_odd < delE_si_odd) & (idx % 2 == 1) & allowed
    return mask_si_even, mask_si_odd


def build_epoch_kernel(method):
    """Builds the end-of-epoch kernel shared by the local and MPI multi-replica loops."""
    loss_fn = build_objective_function(
        method.model, method.optimizer.loss, L2Regularization(method.l2_reg)
    )
    _use_snis = bool(method._snis_active)
    xi_bs = int(method._minibatch_layout["xi_batch_size"])
    si_bs = int(method._minibatch_layout["si_batch_size"])
    _K_actual = int(method._minibatch_layout["K_actual"])
    _K_requested = int(method.optimizer.max_iters)
    _max_pool_xi = int(method._minibatch_layout["max_pool_size_xi"])
    _max_pool_si = int(method._minibatch_layout["max_pool_size_si"])
    _n_replicas = int(method.replicas)
    _n_xi_rows_per_replica = int(method._minibatch_layout["n_xi_rows_per_replica"])
    _n_si_snapshots = int(method._minibatch_layout["n_si_snapshots"])
    _n_si_rows_per_replica = int(method._minibatch_layout["n_si_rows_per_replica"])
    _n_walkers_si = int(method.n_walkers_si)
    _keep_si = int(method._si_training_count)
    _seed = int(method.seed)

    _minibatch_fit = None
    _fit_init_opt = None
    _snis_fit = None

    if _use_snis:
        _snis_fit, _fit_init_opt = build_fullbatch_snis_fitting_function(
            method.model,
            method.optimizer,
            max_iters=_K_requested,
            n_replicas=_n_replicas,
            snis_delta_x=float(method.snis_delta_x),
            snis_delta_s=float(method.snis_delta_s),
            snis_delta_x_hard=float(method.snis_delta_x_hard),
            snis_delta_s_hard=float(method.snis_delta_s_hard),
            snis_logw_quantile_x=float(method.snis_logw_quantile_x),
            snis_logw_quantile_s=float(method.snis_logw_quantile_s),
            snis_ess_threshold_x=float(method.snis_ess_threshold_x),
            snis_ess_threshold_s=float(method.snis_ess_threshold_s),
            soft_clip_active=bool(method.soft_step_scaling),
            cautious_active=bool(method.cautious_mask),
            center_log_weights=getattr(method, "snis_center_log_weights", False),
            max_backtracks=getattr(method, "snis_max_backtracks", 0),
        )
    else:
        _minibatch_fit, _fit_init_opt = build_minibatch_fitting_function(
            method.model,
            method.optimizer,
            max_iters=_K_actual,
            xi_batch_size=xi_bs,
            si_batch_size=si_bs,
        )

    _dims = int(method.dims)
    _replica_loss_weights = np.asarray(method.replica_loss_weights, dtype=np.float32)
    _xi_pool_weights_const = np.repeat(
        _replica_loss_weights / np.asarray(float(_n_xi_rows_per_replica), dtype=np.float32),
        _n_xi_rows_per_replica,
    )
    _si_pool_weights_const = np.repeat(
        _replica_loss_weights / np.asarray(float(_n_si_rows_per_replica), dtype=np.float32),
        _n_si_rows_per_replica,
    )
    _xi_replica_ids_const = np.repeat(
        np.arange(_n_replicas, dtype=np.int32), _n_xi_rows_per_replica
    )
    _si_replica_ids_const = np.repeat(
        np.arange(_n_replicas, dtype=np.int32), _n_si_rows_per_replica
    )
    _xi_log_weight_sign_const = np.repeat(
        np.asarray([1.0 - float(alpha_r) for alpha_r in method.alphas], dtype=np.float32),
        _n_xi_rows_per_replica,
    )
    _si_log_weight_sign_const = np.repeat(
        np.asarray([-float(alpha_r) for alpha_r in method.alphas], dtype=np.float32),
        _n_si_rows_per_replica,
    )
    _init_raw_opt, _, _ = method.optimizer()
    _damp = float(method.optimizer_damp_lambda)

    def _retain_si_snapshots(si_slab, global_epoch):
        if _keep_si == _n_walkers_si:
            return si_slab
        walker_ids = np.arange(_n_walkers_si, dtype=np.int32)
        seed_base = np.asarray(_seed + global_epoch * 2000, dtype=np.uint32)
        replica_seeds = seed_base + np.arange(_n_replicas, dtype=np.uint32)
        replica_keys = vmap(lambda s: random.PRNGKey(s))(replica_seeds)
        snapshot_keys = vmap(lambda k: random.split(k, _n_si_snapshots))(replica_keys)

        def _select_walkers(subkey, walkers):
            idx = random.choice(subkey, walker_ids, shape=(_keep_si,), replace=False)
            idx = np.sort(idx)
            return walkers[idx, :]

        return vmap(vmap(_select_walkers))(snapshot_keys, si_slab)

    def _prepare_minibatch_epoch_inputs(xi_slab, si_slab, global_epoch):
        xi_pool = xi_slab.reshape(_max_pool_xi, _dims)
        si_pool = _retain_si_snapshots(si_slab, global_epoch).reshape(_max_pool_si, _dims)
        key_xi = random.PRNGKey(np.asarray(_seed + global_epoch * 1000 + 11, dtype=np.uint32))
        key_si = random.PRNGKey(np.asarray(_seed + global_epoch * 1000 + 97, dtype=np.uint32))
        xi_perm = random.permutation(key_xi, _max_pool_xi)
        si_perm = random.permutation(key_si, _max_pool_si)
        xi_idx = xi_perm[: _K_actual * xi_bs].reshape(_K_actual, xi_bs)
        si_idx = si_perm[: _K_actual * si_bs].reshape(_K_actual, si_bs)
        return xi_pool, si_pool, _xi_pool_weights_const, _si_pool_weights_const, xi_idx, si_idx

    def _prepare_snis_epoch_inputs(xi_slab, si_slab, global_epoch):
        xi_pool = xi_slab.reshape(_max_pool_xi, _dims)
        si_pool = _retain_si_snapshots(si_slab, global_epoch).reshape(_max_pool_si, _dims)
        return (
            xi_pool,
            si_pool,
            _xi_pool_weights_const,
            _si_pool_weights_const,
            _xi_replica_ids_const,
            _si_replica_ids_const,
            _xi_log_weight_sign_const,
            _si_log_weight_sign_const,
        )

    def _post_fit(
        model_apply,
        layout,
        fitted_result,
        xi_loss_data,
        si_loss_data,
        xi_loss_weights,
        si_loss_weights,
        xi_last,
        si_last,
        current_nn_data,
        current_packed,
        averaging_blend,
        reg_anneal_multipliers,
        step_offset,
    ):
        fit_steps = fitted_result.n_steps
        new_params_flat, _ = unpack(fitted_result.params)
        raw_opt_state = fitted_result.opt_state
        updated_unpacked = (
            averaging_blend * current_nn_data.params + (1 - averaging_blend) * new_params_flat
        )
        updated_packed = pack(updated_unpacked, layout)
        updated_nn_data = NNData(updated_unpacked, current_nn_data.mean, current_nn_data.std)
        rebased = _rebase_raw_optimizer_state(raw_opt_state, updated_packed)
        if _damp == 1.0:
            finalized_opt_state = rebased
            next_global_step = step_offset + np.asarray(fit_steps, dtype=np.int32)
        elif _damp == 0.0:
            finalized_opt_state = _init_raw_opt(updated_packed)
            next_global_step = np.asarray(0, dtype=np.int32)
        else:
            zero_state = _init_raw_opt(updated_packed)
            finalized_opt_state = jax.tree_util.tree_map(
                lambda old, zero: np.asarray(_damp, dtype=old.dtype) * old
                + np.asarray(1.0 - _damp, dtype=old.dtype) * zero,
                rebased,
                zero_state,
            )
            next_global_step = step_offset + np.asarray(fit_steps, dtype=np.int32)
        loss = loss_fn(
            updated_packed,
            (xi_loss_data, xi_loss_weights, reg_anneal_multipliers),
            (si_loss_data, si_loss_weights, reg_anneal_multipliers),
        )
        # Fuse RE energy evaluation for XLA efficiency
        xi_last_mean = np.mean(xi_last, axis=1)  # (R, D)
        # Concatenate xi_last_mean (R, D) and si_last (R, N_si, D) along axis 1
        # Resulting shape: (R, 1 + N_si, D)
        fused_last = np.concatenate([xi_last_mean[:, None, :], si_last], axis=1)

        # Batch evaluation across all replicas and walkers
        G_fused_last = vmap(lambda walkers: model_apply(current_packed, walkers).squeeze())(
            fused_last
        )
        G_fused_last = G_fused_last * current_nn_data.std

        # The values at the last logged configurations, for the exchange decisions
        G_si_sum_last = np.sum(G_fused_last[:, 1:], axis=1)
        return (
            updated_nn_data,
            updated_packed,
            finalized_opt_state,
            loss,
            G_fused_last,
            G_si_sum_last,
            fit_steps,
            next_global_step,
        )

    def _epoch_output(post_fit_result, snis_diagnostics):
        return EpochOutput(
            post_fit_result[0],
            post_fit_result[1],
            post_fit_result[2],
            post_fit_result[3],
            post_fit_result[4],
            post_fit_result[5],
            post_fit_result[6],
            post_fit_result[7],
            snis_diagnostics,
        )

    _, layout = unpack(method.model.parameters)
    _layout = layout._replace(shapes=tuple(layout.shapes), separators=tuple(layout.separators))

    @partial(jit, static_argnums=(0, 1, 12))
    def minibatch_epoch_computation(
        model_apply,
        fit_fn,
        xi_slab,
        si_slab,
        xi_last,
        si_last,
        current_nn_data,
        current_optimizer_state,
        averaging_blend,
        global_epoch,
        reg_anneal_multipliers,
        step_offset,
        layout,
    ):
        xi_pool, si_pool, xi_pool_weights, si_pool_weights, xi_idx, si_idx = (
            _prepare_minibatch_epoch_inputs(xi_slab, si_slab, global_epoch)
        )
        current_packed = pack(current_nn_data.params, layout)
        fitted_result = fit_fn(
            xi_pool,
            si_pool,
            xi_pool_weights,
            si_pool_weights,
            xi_idx,
            si_idx,
            current_optimizer_state,
            reg_anneal_multipliers,
            step_offset,
        )
        return _epoch_output(
            _post_fit(
                model_apply,
                layout,
                fitted_result,
                xi_pool,
                si_pool,
                xi_pool_weights,
                si_pool_weights,
                xi_last,
                si_last,
                current_nn_data,
                current_packed,
                averaging_blend,
                reg_anneal_multipliers,
                step_offset,
            ),
            zero_snis_diagnostics(_n_replicas, _K_requested),
        )

    @partial(jit, static_argnums=(0, 1, 12))
    def snis_epoch_computation(
        model_apply,
        snis_fit_fn,
        xi_slab,
        si_slab,
        xi_last,
        si_last,
        current_nn_data,
        current_optimizer_state,
        averaging_blend,
        global_epoch,
        reg_anneal_multipliers,
        step_offset,
        layout,
    ):
        (
            xi_pool,
            si_pool,
            xi_pool_weights,
            si_pool_weights,
            xi_replica_ids,
            si_replica_ids,
            xi_log_weight_sign,
            si_log_weight_sign,
        ) = _prepare_snis_epoch_inputs(xi_slab, si_slab, global_epoch)
        current_packed = pack(current_nn_data.params, layout)

        # Fuse xi and si evaluations for XLA efficiency
        n_xi = xi_pool.shape[0]
        pool_fused = np.concatenate([xi_pool, si_pool], axis=0)
        G_ref_fused = model_apply(current_packed, pool_fused).reshape(-1)
        G_ref_xi, G_ref_si = G_ref_fused[:n_xi], G_ref_fused[n_xi:]

        snis_result = snis_fit_fn(
            xi_pool,
            si_pool,
            xi_pool_weights,
            si_pool_weights,
            xi_replica_ids,
            si_replica_ids,
            xi_log_weight_sign,
            si_log_weight_sign,
            G_ref_xi,
            G_ref_si,
            current_optimizer_state,
            reg_anneal_multipliers,
            step_offset,
        )
        return _epoch_output(
            _post_fit(
                model_apply,
                layout,
                snis_result,
                xi_pool,
                si_pool,
                xi_pool_weights,
                si_pool_weights,
                xi_last,
                si_last,
                current_nn_data,
                current_packed,
                averaging_blend,
                reg_anneal_multipliers,
                step_offset,
            ),
            snis_result.diagnostics,
        )

    _fit_mode = "snis" if _use_snis else "minibatch"
    _train_epoch = snis_epoch_computation if _use_snis else minibatch_epoch_computation
    _fit_fn = _snis_fit if _use_snis else _minibatch_fit

    return {
        "fit_mode": _fit_mode,
        "fit_init_opt": _fit_init_opt,
        "fit": _fit_fn,
        "train_epoch": _train_epoch,
        "layout": _layout,
    }
