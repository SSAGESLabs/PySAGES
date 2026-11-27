# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Sizes of the per-epoch buffers and minibatches of VESPER.

These are plain Python integers, computed once when the method is created, that fix every array
shape used inside compiled code.
"""

import numpy


def count_history_events(steps: int, period: int, offset: int = 0) -> int:
    """Returns the number of configurations stored in an epoch of ``steps`` steps."""
    s = int(steps)
    p = int(period)
    o = int(offset)
    if p <= 0:
        raise ValueError(f"Invalid logging period={p}; expected positive integer")
    if s <= 0:
        return 0
    return max(0, (s // p) - (max(o, 0) // p))


def derive_minibatch_layout(
    *,
    steps_per_epoch: int,
    xi_period: int,
    aux_period: int,
    offset: int,
    max_iters: int,
    n_walkers: int,
    training_fraction: float,
    n_replicas: int = 1,
):
    """
    Derives the buffer capacities and the minibatch partition of an epoch.

    The batch sizes follow from the number of stored rows ``n`` and the requested number of
    optimizer steps ``K``: ``b = max(1, n // K)``. The number of steps that the stored rows can
    feed is ``K_actual = min(K, n_x // b_x, n_s // b_s)``. Each epoch shuffles the rows once and
    partitions them without replacement, dropping the leftover rows.

    Parameters
    ----------

    steps_per_epoch: int
        Number of simulation steps per epoch.

    xi_period: int
        Number of steps between stored configurations of the physical system.

    aux_period: int
        Number of steps between stored configurations of the auxiliary walkers.

    offset: int
        Number of initial steps of each epoch for which nothing is stored.

    max_iters: int
        Requested number of optimizer steps per epoch.

    n_walkers: int
        Number of auxiliary walkers per replica.

    training_fraction: float
        Fraction of the auxiliary walkers of each stored configuration used for training.

    n_replicas: int = 1
        Number of replicas that are pooled in the fit.

    Returns
    -------

    A dictionary with the logging periods, the buffer capacities (``n_*``), the batch sizes
    and the sizes of the pooled arrays (``max_pool_size_*``).
    """
    steps = int(steps_per_epoch)
    n_aux_walkers = int(n_walkers)
    keep_aux = (
        n_aux_walkers
        if float(training_fraction) >= 1.0
        else max(1, int(numpy.floor(float(training_fraction) * n_aux_walkers)))
    )
    K_requested = max(1, int(max_iters))
    nrep = max(1, int(n_replicas))

    n_xi_snapshots = count_history_events(steps, xi_period, offset)
    n_si_snapshots = count_history_events(steps, aux_period, offset)
    if n_xi_snapshots <= 0:
        raise ValueError("The physical logging period and offset store no configuration per epoch")
    if n_si_snapshots <= 0:
        raise ValueError("The walker logging period and offset store no configuration per epoch")

    n_xi_rows_per_replica = int(n_xi_snapshots)
    n_si_rows_per_replica = int(n_si_snapshots) * keep_aux
    n_xi_rows = nrep * n_xi_rows_per_replica
    n_si_rows = nrep * n_si_rows_per_replica

    xi_batch_size = max(1, n_xi_rows // K_requested)
    si_batch_size = max(1, n_si_rows // K_requested)

    K_xi = n_xi_rows // xi_batch_size
    K_si = n_si_rows // si_batch_size
    K_actual = max(1, min(K_requested, K_xi, K_si))

    return {
        "hist_periods_xi": int(xi_period),
        "hist_periods_si": int(aux_period),
        "hist_offsets": int(offset),
        "K_requested": K_requested,
        "K_actual": K_actual,
        "max_iters": K_actual,
        "si_training_samples": float(keep_aux) / float(n_aux_walkers),
        "si_samples_per_snapshot": keep_aux,
        "n_replicas": nrep,
        "n_xi_snapshots": int(n_xi_snapshots),
        "n_si_snapshots": int(n_si_snapshots),
        "n_xi_rows_per_replica": n_xi_rows_per_replica,
        "n_si_rows_per_replica": n_si_rows_per_replica,
        "n_xi_rows": n_xi_rows,
        "n_si_rows": n_si_rows,
        "xi_batch_size": int(xi_batch_size),
        "si_batch_size": int(si_batch_size),
        "xi_batch_slots": int(xi_batch_size * K_actual),
        "si_batch_slots": int(si_batch_size * K_actual),
        "max_pool_size_xi": n_xi_rows,
        "max_pool_size_si": n_si_rows,
    }
