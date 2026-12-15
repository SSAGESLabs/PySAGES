# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Replica adapters of a VESPER ladder, and helpers of the exchange.

A ladder of replicas runs one sampling context per replica; see :mod:`.coupling` for how the
replicas are run and coupled.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import jax
import numpy
from jax import numpy as np
from jax import random

from pysages.colvars.core import build as _build_cvs
from pysages.methods.bias import Bias
from pysages.ml.utils import pack

from .kernels import build_host_update, build_replica_step_kernel
from .state import NNData, StepState, TrainState, VesperState, empty_history_arrays

if TYPE_CHECKING:
    from .method import VESPER


class VESPERReplica(Bias):
    """
    Adapter that exposes one replica of a :class:`VESPER` ladder as a PySAGES bias.

    Parameters
    ----------

    master: VESPER
        Method that owns the ladder; the replica reads its configuration and shared network.

    replica_id: int
        Position of the replica in the ladder.

    alpha: float
        Fraction of the bias that acts on the auxiliary walkers of this replica.

    gamma_si: float
        Friction coefficient of the auxiliary walkers of this replica.

    dt_si: float
        Time step of the auxiliary walkers of this replica.

    key: jax.random.PRNGKey
        Key from which the replica draws its random numbers.
    """

    def __init__(
        self,
        master: "VESPER",
        replica_id: int,
        alpha: float,
        gamma_si: float,
        dt_si: float,
        key,
    ):
        super().__init__(master.cvs, (0,) * len(master.cvs))
        self.replica_id = int(replica_id)
        self.dims = int(master.dims)
        self.alpha = float(alpha)
        self.kT = float(master.kT)
        self.n_walkers_si = int(master.n_walkers_si)
        self.gamma_si = float(gamma_si)
        self.dt_si = float(dt_si)
        self.layout = master.layout
        self.key = key
        self.initial_params = master.initial_params
        self.initial_opt_state = master.optimizer_state
        self.optimizer_global_step = int(master.optimizer_global_step)
        self.grid = master.grid
        self.cvs = master.cvs
        self.cv = master.cv
        self.model_apply = master.model.apply
        self.xi_warmup_steps = int(master.xi_warmup_steps)
        self.si_warmup_steps = int(master.si_warmup_steps)
        self.hist_periods_xi = int(master.hist_periods_xi)
        self.hist_periods_si = int(master.hist_periods_si)
        self.hist_offsets = int(master.hist_offsets)
        self.xi_epoch_rows_capacity = int(master._minibatch_layout["n_xi_rows_per_replica"])
        self.si_epoch_snapshots_capacity = int(master._minibatch_layout["n_si_snapshots"])
        self.history_length = 0
        self.xi_restraints = master.xi_restraints
        self.si_restraints = master.si_restraints
        self.force_clip_kT = master.force_clip_kT
        self.bias_cap_kT = master.bias_cap_kT
        self.periodic_axes = (
            master.periodic_axes if master.periodic_axes is not None else tuple([False] * self.dims)
        )
        self.cv_periods = master.cv_periods
        self.steps_per_epoch = int(master.steps_per_epoch)
        self.walker_metropolis = getattr(master, "walker_metropolis", False)
        self.walker_dtype = getattr(master, "walker_dtype", None)
        self._has_physical_bias = master._replica_has_physical_bias(self.alpha)
        self.external_force = master.external_force
        self._ext_force = None
        if self.external_force is not None:
            self._ext_force = jax.jit(lambda pos, ids: self.external_force(pos, ids))
        self._compiled_functions = build_replica_step_kernel(
            self.model_apply,
            alpha=self.alpha,
            kT=self.kT,
            dims=self.dims,
            gamma_si=self.gamma_si,
            dt_si=self.dt_si,
            xi_warmup_steps=self.xi_warmup_steps,
            si_warmup_steps=self.si_warmup_steps,
            periodic_axes=self.periodic_axes,
            cv_periods=self.cv_periods,
            grid_lower=master.grid.lower,
            grid_upper=master.grid.upper,
            xi_restraints=self.xi_restraints,
            si_restraints=self.si_restraints,
            force_clip_kT=self.force_clip_kT,
            bias_cap_kT=self.bias_cap_kT,
            force_clip_target=getattr(master, "force_clip_target", "both"),
            walker_metropolis=self.walker_metropolis,
            walker_independence=getattr(master, "walker_independence", None),
            walker_dtype=self.walker_dtype,
            has_physical_bias=self._has_physical_bias,
            hist_periods_xi=self.hist_periods_xi,
            hist_periods_si=self.hist_periods_si,
            hist_offsets=self.hist_offsets,
            external_force_fn=self._ext_force,
        )

    def build(self, snapshot, helpers, initial_state: Optional[VesperState] = None):
        return build_replica_bindings(self, snapshot, helpers, initial_state=initial_state)


def _cast_walkers(si, walker_dtype):
    if walker_dtype is None:
        return si
    target = np.float32 if walker_dtype == "float32" else np.float64
    return si if si.dtype == target else np.asarray(si, dtype=target)


def build_replica_bindings(
    replica, snapshot, helpers, *, initial_state: Optional[VesperState] = None
):
    """Returns ``(snapshot, initialize, update)`` for one replica adapter."""
    if getattr(replica, "walker_metropolis", False):
        cv = None
        cv_eval = _build_cvs(*replica.cvs, differentiate=False)
        replica.snapshot_cv = lambda snap: cv_eval(helpers.query(snap))
    else:
        cv = _build_cvs(*replica.cvs, differentiate=True)
        cv_eval = None
        # CV of a snapshot of the configuration, for the exchange on the current configurations
        replica.snapshot_cv = lambda snap: cv(helpers.query(snap))[0]
    natoms = np.size(snapshot.positions, 0)
    update = build_host_update(
        replica._compiled_functions,
        cv,
        helpers,
        natoms,
        steps_per_epoch=getattr(replica, "steps_per_epoch", None),
        cv_eval=cv_eval,
    )
    walker_dtype = getattr(replica, "walker_dtype", None)

    def initialize():
        if initial_state is not None:
            restored = initial_state.with_(ncalls=int(numpy.asarray(initial_state.ncalls)))
            si = _cast_walkers(restored.si, walker_dtype)
            return restored if si is restored.si else restored.with_(si=si)
        xi = (
            cv_eval(helpers.query(snapshot))
            if cv_eval is not None
            else cv(helpers.query(snapshot))[0]
        )
        si = _cast_walkers(np.tile(xi.reshape(1, -1), (replica.n_walkers_si, 1)), walker_dtype)
        xi_key, si_key = random.split(replica.key, 2)
        loss_history, fit_steps_history, snis_diag_history = empty_history_arrays(
            replica.history_length
        )
        zero_idx = np.asarray(0, dtype=np.int32)
        nn_packed = pack(replica.initial_params, replica.layout)
        g_ref = None  # the coupling replaces it by the mean over all replicas before the first step
        if replica.bias_cap_kT is not None:
            g_ref = np.asarray(
                np.mean(replica.model_apply(nn_packed, np.reshape(xi, (1, -1)))), dtype=np.float32
            )
        return VesperState(
            StepState(
                xi=xi,
                bias=np.zeros((natoms, helpers.dimensionality())),
                si=si,
                xi_key=xi_key,
                si_key=si_key,
                xi_epoch_rows=np.zeros(
                    (replica.xi_epoch_rows_capacity, replica.dims), dtype=np.float32
                ),
                xi_write_idx=zero_idx,
            ),
            TrainState(
                nn=NNData(replica.initial_params, np.array(0.0), np.array(replica.kT)),
                nn_packed=nn_packed,
                opt_state=replica.initial_opt_state,
                optimizer_global_step=np.asarray(replica.optimizer_global_step, dtype=np.int32),
                si_epoch_rows=np.zeros(
                    (replica.si_epoch_snapshots_capacity, replica.n_walkers_si, replica.dims),
                    dtype=np.float32,
                ),
                si_write_idx=zero_idx,
                loss_history=loss_history,
                fit_steps_history=fit_steps_history,
                snis_diagnostics_history=snis_diag_history,
                g_ref=g_ref,
            ),
            0,
        )

    return snapshot, initialize, update


def _assert_epoch_buffer_filled(kind, n_zero_per_rep, cap, write_idx, expected):
    """
    Raises if the circular epoch buffer of any replica was left under-filled.

    The buffers are zeroed at the start of every epoch and the fit consumes all ``cap`` rows
    regardless of ``write_idx``. A buffer that is written more often than its capacity wraps and
    still holds only fresh rows, so the check looks for rows that were never written: a
    collective-variable configuration is all zeros with probability zero.
    """
    n_zero = [int(z) for z in numpy.atleast_1d(n_zero_per_rep)]
    if any(z > 0 for z in n_zero):
        widx = [int(w) for w in numpy.atleast_1d(write_idx)]
        raise RuntimeError(
            f"{kind} epoch buffer under-filled: {n_zero} unwritten (all-zero) rows per replica "
            f"(capacity {cap}, write index {widx}, about {expected} writes per epoch). Check the "
            f"warmup steps, the {kind} log period and steps_per_epoch (it must be at least the "
            f"buffer capacity); an unwritten row would feed zeros into the gradient."
        )


def collect_local_epoch_slabs_numpy(
    replica_states,
    *,
    dims: int,
    n_walkers_si: int,
    expected_xi_rows: int,
    expected_si_snapshots: int,
):
    """Validates the epoch buffers and exports them as host arrays for the MPI gather."""
    if not replica_states:
        return (
            numpy.zeros((0, expected_xi_rows, dims), dtype=numpy.float32),
            numpy.zeros((0, expected_si_snapshots, n_walkers_si, dims), dtype=numpy.float32),
        )

    xi_write_idx = numpy.asarray(
        jax.device_get(np.stack(tuple(st.xi_write_idx for st in replica_states), axis=0)),
        dtype=numpy.int32,
    )
    si_write_idx = numpy.asarray(
        jax.device_get(np.stack(tuple(st.si_write_idx for st in replica_states), axis=0)),
        dtype=numpy.int32,
    )
    xi_cap = int(replica_states[0].xi_epoch_rows.shape[0])
    si_cap = int(replica_states[0].si_epoch_rows.shape[0])

    xi_slab = numpy.asarray(
        jax.device_get(np.stack(tuple(st.xi_epoch_rows for st in replica_states), axis=0)),
        dtype=numpy.float32,
    )
    si_slab = numpy.asarray(
        jax.device_get(np.stack(tuple(st.si_epoch_rows for st in replica_states), axis=0)),
        dtype=numpy.float32,
    )
    n_xi_zero = numpy.all(xi_slab == 0.0, axis=-1).sum(axis=-1)
    n_si_zero = numpy.all(si_slab == 0.0, axis=(-2, -1)).sum(axis=-1)
    _assert_epoch_buffer_filled("xi", n_xi_zero, xi_cap, xi_write_idx, expected_xi_rows)
    _assert_epoch_buffer_filled("si", n_si_zero, si_cap, si_write_idx, expected_si_snapshots)
    return xi_slab, si_slab


def _final_value(value):
    return value[-1] if isinstance(value, list) and value else value


def _swap_pairs_from_masks(mask_even, mask_odd, n_replicas: int):
    pairs = []
    for pair_idx in numpy.where(numpy.asarray(mask_even))[0]:
        i = int(pair_idx)
        j = i + 1
        if i % 2 == 0 and j < int(n_replicas):
            pairs.append((i, j))
    for pair_idx in numpy.where(numpy.asarray(mask_odd))[0]:
        i = int(pair_idx)
        j = i + 1
        if i % 2 == 1 and j < int(n_replicas):
            pairs.append((i, j))
    return pairs


def _compute_perwalker_si_postswap(si_last, mask_even, mask_odd, n_replicas):
    """Per-walker si replica exchange applied on the gathered (R, N_si, D) stack.

    Sequenced even-pass-then-odd-pass to reproduce the kernel's mask derivation
    (the kernel updates G between passes). mask_even/mask_odd are (R-1, N_si) bool;
    row p gates the swap of walker-slot k between replicas p and p+1. Returns the
    post-swap stack (R, N_si, D) and a per-replica 'changed' bool (R,).
    """
    si = numpy.array(jax.device_get(si_last))  # (R, N, D) copy
    me = numpy.asarray(jax.device_get(mask_even)).astype(bool)  # (R-1, N)
    mo = numpy.asarray(jax.device_get(mask_odd)).astype(bool)
    n_rep = int(n_replicas)
    changed = numpy.zeros(n_rep, dtype=bool)

    def _apply_pass(mask, parity):
        for p in range(n_rep - 1):
            if p % 2 != parity:
                continue
            m = mask[p]
            if not m.any():
                continue
            mb = m[:, None]
            a = si[p].copy()
            b = si[p + 1].copy()
            si[p] = numpy.where(mb, b, a)
            si[p + 1] = numpy.where(mb, a, b)
            changed[p] = True
            changed[p + 1] = True

    _apply_pass(me, 0)  # even pass first
    _apply_pass(mo, 1)  # then odd pass, on the post-even pools
    return si, changed


def _record_epoch_history(method: VESPER, xi_slab, si_slab, updated_nn_data, loss, epoch_global):
    xi_hist = numpy.asarray(jax.device_get(xi_slab), dtype=numpy.float32)[:, :, None, :]
    si_hist_full = numpy.asarray(jax.device_get(si_slab), dtype=numpy.float32)
    ns_keep = int(method._si_training_count)
    if ns_keep >= int(method.n_walkers_si):
        si_hist = si_hist_full
    else:
        sample_seed = int(method.seed) + int(epoch_global)
        rng = numpy.random.default_rng(sample_seed)
        walker_idx = numpy.sort(rng.choice(int(method.n_walkers_si), size=ns_keep, replace=False))
        si_hist = si_hist_full[:, :, walker_idx, :]
    method.xi_history.append(xi_hist)
    method.si_history.append(si_hist)
    method.params_history.append(numpy.asarray(updated_nn_data.params))
    method.loss_history.append(float(loss))
