# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
State containers of the VESPER method and helpers to move them between host and device.
"""

from typing import Optional

import jax
import jax.tree_util as tu
import numpy
from jax import numpy as np

from pysages.typing import JaxArray, NamedTuple

N_SNIS_DIAG_COLS = 21


class NNData(NamedTuple):
    """Model parameters plus affine output metadata.

    The model output is converted to physical energy units by multiplying by ``std``,
    which is set to ``kT`` so that all force and energy consumers share one energy scale.
    """

    params: JaxArray
    mean: JaxArray
    std: JaxArray


class FitOutput(NamedTuple):
    """Output of the minibatch fit."""

    params: JaxArray
    opt_state: object
    n_steps: int = 0


class SNISDiagnostics(NamedTuple):
    """Fixed-shape SNIS overlap diagnostics returned by the epoch fit."""

    k_requested: JaxArray
    k_actual: JaxArray
    quantile_abs_logw_x: JaxArray
    quantile_abs_logw_s: JaxArray
    max_abs_logw_x: JaxArray
    max_abs_logw_s: JaxArray
    ess_frac_x: JaxArray
    ess_frac_s: JaxArray
    stop_trust_quantile_x: JaxArray
    stop_trust_quantile_s: JaxArray
    stop_trust_hard_x: JaxArray
    stop_trust_hard_s: JaxArray
    stop_ess_x: JaxArray
    stop_ess_s: JaxArray
    first_stop_code: JaxArray
    first_stop_replica: JaxArray
    trust_d_max: JaxArray
    trust_accepted: JaxArray
    trust_attempted: JaxArray
    trust_ess_min_xi: JaxArray
    trust_ess_min_si: JaxArray


def zero_snis_diagnostics(n_replicas, k_requested):
    """Return a disabled/empty SNIS diagnostics payload with static shapes."""
    nrep = int(n_replicas)
    zeros = np.zeros((nrep,), dtype=np.float32)
    flags = np.zeros((nrep,), dtype=bool)
    return SNISDiagnostics(
        np.asarray(int(k_requested), dtype=np.int32),
        np.asarray(0, dtype=np.int32),
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        flags,
        flags,
        flags,
        flags,
        flags,
        flags,
        np.asarray(0, dtype=np.int32),
        np.asarray(-1, dtype=np.int32),
        np.asarray(0.0, dtype=np.float32),
        np.asarray(0, dtype=np.int32),
        np.asarray(0, dtype=np.int32),
        np.asarray(1.0, dtype=np.float32),
        np.asarray(1.0, dtype=np.float32),
    )


class SNISFitOutput(NamedTuple):
    """Output payload from the full-batch SNIS inner loop."""

    params: JaxArray
    opt_state: object
    n_steps: JaxArray
    final_ess_xi: JaxArray
    final_ess_si: JaxArray
    diagnostics: SNISDiagnostics


class SingleEpochFitOutput(NamedTuple):
    """Single-replica epoch-training payload."""

    nn: NNData
    nn_packed: JaxArray
    opt_state: object
    optimizer_global_step: JaxArray
    loss: JaxArray
    fit_steps: JaxArray
    snis_diagnostics: SNISDiagnostics


def flatten_snis_diagnostics(diag):
    """Flatten SNISDiagnostics into a 1-D float32 row of length N_SNIS_DIAG_COLS.

    For per-replica arrays (shape ``(R,)``), takes element ``[0]`` (single-replica).
    Column order matches ``SNISDiagnostics._fields``.
    """
    return np.array(
        [
            diag.k_requested,
            diag.k_actual,
            diag.quantile_abs_logw_x[0],
            diag.quantile_abs_logw_s[0],
            diag.max_abs_logw_x[0],
            diag.max_abs_logw_s[0],
            diag.ess_frac_x[0],
            diag.ess_frac_s[0],
            diag.stop_trust_quantile_x[0],
            diag.stop_trust_quantile_s[0],
            diag.stop_trust_hard_x[0],
            diag.stop_trust_hard_s[0],
            diag.stop_ess_x[0],
            diag.stop_ess_s[0],
            diag.first_stop_code,
            diag.first_stop_replica,
            diag.trust_d_max,
            diag.trust_accepted,
            diag.trust_attempted,
            diag.trust_ess_min_xi,
            diag.trust_ess_min_si,
        ],
        dtype=np.float32,
    )


def unflatten_snis_diagnostics(row):
    """Reconstruct an SNISDiagnostics from a flat float32 row (host-side numpy)."""
    return SNISDiagnostics(
        k_requested=numpy.int32(row[0]),
        k_actual=numpy.int32(row[1]),
        quantile_abs_logw_x=numpy.array([row[2]], dtype=numpy.float32),
        quantile_abs_logw_s=numpy.array([row[3]], dtype=numpy.float32),
        max_abs_logw_x=numpy.array([row[4]], dtype=numpy.float32),
        max_abs_logw_s=numpy.array([row[5]], dtype=numpy.float32),
        ess_frac_x=numpy.array([row[6]], dtype=numpy.float32),
        ess_frac_s=numpy.array([row[7]], dtype=numpy.float32),
        stop_trust_quantile_x=numpy.array([bool(row[8])]),
        stop_trust_quantile_s=numpy.array([bool(row[9])]),
        stop_trust_hard_x=numpy.array([bool(row[10])]),
        stop_trust_hard_s=numpy.array([bool(row[11])]),
        stop_ess_x=numpy.array([bool(row[12])]),
        stop_ess_s=numpy.array([bool(row[13])]),
        first_stop_code=numpy.int32(row[14]),
        first_stop_replica=numpy.int32(row[15]),
        trust_d_max=numpy.float32(row[16]),
        trust_accepted=numpy.int32(row[17]),
        trust_attempted=numpy.int32(row[18]),
        trust_ess_min_xi=numpy.float32(row[19]),
        trust_ess_min_si=numpy.float32(row[20]),
    )


class StepState(NamedTuple):
    """
    Arrays that change at (almost) every MD step.

    The physical-walker rows are part of it because they are written at every step in the usual
    configuration (``log_period=1``).
    """

    xi: JaxArray
    bias: JaxArray
    si: JaxArray
    xi_key: JaxArray
    si_key: JaxArray
    xi_epoch_rows: JaxArray
    xi_write_idx: JaxArray
    # Sum of per-step MALA acceptance fractions and number of steps since the last checkpoint.
    mala_acceptance: Optional[JaxArray] = None


def mala_acceptance_rate(accumulator):
    """Read a checkpoint's acceptance fraction after the fused MD steps complete."""
    if accumulator is None:
        return None
    total, steps = numpy.asarray(accumulator)
    return float(total / steps) if steps else None


class TrainState(NamedTuple):
    """
    Arrays that change once per epoch (or once per auxiliary-walker log period).

    The network parameters are inputs of the step function and are never returned by it.
    ``g_ref`` is the reference of the bias cap (a scalar network output); it is ``None`` when the
    bias cap is off.
    """

    nn: NNData
    nn_packed: JaxArray
    opt_state: object
    optimizer_global_step: JaxArray
    si_epoch_rows: JaxArray
    si_write_idx: JaxArray
    loss_history: JaxArray
    fit_steps_history: JaxArray
    snis_diagnostics_history: JaxArray
    g_ref: Optional[JaxArray] = None


class VesperState(NamedTuple):
    """
    Canonical VESPER state used by every execution mode.

    ``ncalls`` is a plain Python integer kept on the host. The fields of the two parts can be read
    directly on the state (``state.bias``, ``state.nn``, ...) and replaced with :meth:`with_`.
    """

    step: StepState
    train: TrainState
    ncalls: int

    def with_(self, **fields):
        """Returns a copy with the given fields, of either part or ``ncalls``, replaced."""
        step_fields = {k: fields.pop(k) for k in StepState._fields if k in fields}
        train_fields = {k: fields.pop(k) for k in TrainState._fields if k in fields}
        ncalls = fields.pop("ncalls", self.ncalls)
        if fields:
            raise TypeError(f"Unknown state fields: {sorted(fields)}")
        step = self.step._replace(**step_fields) if step_fields else self.step
        train = self.train._replace(**train_fields) if train_fields else self.train
        return VesperState(step, train, ncalls)

    def __repr__(self):
        return repr("PySAGES " + type(self).__name__)


def _part_property(part, name):
    return property(lambda self: getattr(getattr(self, part), name))


for _name in StepState._fields:
    setattr(VesperState, _name, _part_property("step", _name))
for _name in TrainState._fields:
    setattr(VesperState, _name, _part_property("train", _name))


class EpochOutput(NamedTuple):
    """
    Result of the end-of-epoch fit.

    ``G_fused_last`` has shape ``(R, 1 + N)`` and holds the energies (times ``std``) of the
    network before the fit at the last logged configuration of each replica, in column 0, and at
    its last logged auxiliary walkers; ``G_si_sum_last`` sums the walker columns.
    """

    nn: NNData
    nn_packed: JaxArray
    opt_state: object
    loss: JaxArray
    G_fused_last: JaxArray
    G_si_sum_last: JaxArray
    fit_steps: JaxArray
    optimizer_global_step: JaxArray
    snis_diagnostics: SNISDiagnostics


def empty_history_arrays(history_length):
    """Allocate NaN/zero epoch history arrays for loss, fit steps, and SNIS diagnostics."""
    if int(history_length) <= 0:
        return (
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.full((0, N_SNIS_DIAG_COLS), np.nan, dtype=np.float32),
        )
    n = int(history_length)
    return (
        np.full((n,), np.asarray(np.nan, dtype=np.float32)),
        np.zeros((n,), dtype=np.int32),
        np.full((n, N_SNIS_DIAG_COLS), np.nan, dtype=np.float32),
    )


def reset_epoch_buffers(
    state, nn_data, packed_params, opt_state=None, optimizer_global_step=None, g_ref=None
):
    """
    Reset dense epoch slabs after training and push new NN/optimizer state.

    A given ``g_ref`` (the reference of the bias cap) replaces the one of the state.
    """
    zero_idx = np.asarray(0, dtype=state.xi_write_idx.dtype)
    next_opt_state = state.opt_state if opt_state is None else opt_state
    next_global_step = (
        state.optimizer_global_step
        if optimizer_global_step is None
        else np.asarray(optimizer_global_step, dtype=state.optimizer_global_step.dtype)
    )
    fields = {} if g_ref is None else {"g_ref": np.asarray(g_ref, dtype=np.float32)}
    return state.with_(
        nn=nn_data,
        nn_packed=packed_params,
        opt_state=next_opt_state,
        optimizer_global_step=next_global_step,
        xi_epoch_rows=np.zeros_like(state.xi_epoch_rows),
        si_epoch_rows=np.zeros_like(state.si_epoch_rows),
        xi_write_idx=zero_idx,
        si_write_idx=zero_idx,
        **fields,
    )


def state_to_numpy(state: VesperState) -> VesperState:
    """Convert JAX DeviceArrays to host NumPy for MPI pickling."""
    return tu.tree_map(
        lambda x: numpy.asarray(jax.device_get(x)) if hasattr(x, "device") else x,
        state,
    )


def state_to_jax(state_np: VesperState) -> VesperState:
    """Convert NumPy arrays back to JAX arrays."""
    return tu.tree_map(
        lambda x: jax.device_put(np.asarray(x)) if isinstance(x, numpy.ndarray) else x,
        state_np,
    )
