# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
VESPER on the generic replica layer.

A ladder of replicas is run by :func:`pysages.replicas.run_replicas`. At the end of every epoch
:class:`VesperCoupling` pools the data of all replicas, fits the shared network and pushes the new
parameters to the replicas, then applies the optional independence move of the auxiliary walkers
(``walker_independence``), and :class:`VesperExchange` then decides the exchanges between
neighboring replicas: the physical configurations through a
:class:`pysages.replicas.exchange.BiasExchange`, and the auxiliary walkers with the same random
numbers. Both work in one process and with the replicas distributed over MPI ranks.

Two conventions decide the values of the exchange (``Exchange.acceptance``). With ``"current"``
(the default), the energies ``G`` are evaluated at the configuration that is actually exchanged (the
current one) and at the live auxiliary walkers, with the network that the next epoch uses. With
``"logged"``, the energies of the network before the fit are evaluated at the last logged
configuration of each replica (the last row of the epoch buffers); this is the rule of the runs of
the paper and is kept to reproduce them.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import Any, NamedTuple

import numpy
from jax import numpy as np
from jax import random, vmap

from pysages.methods.core import Result, get_method
from pysages.methods.utils import ReplicasConfiguration
from pysages.ml.utils import pack
from pysages.replicas.core import ReplicasResult, run_replicas
from pysages.replicas.exchange import BiasExchange
from pysages.replicas.mpi import _to_device, _to_host

from .kernels import UNIT_REGULARIZER_SCALES, swap_masks_block, swap_masks_per_walker
from .optimizers import get_optimizer_state_step
from .replicas import (
    _compute_perwalker_si_postswap,
    _record_epoch_history,
    _swap_pairs_from_masks,
    collect_local_epoch_slabs_numpy,
)
from .state import NNData, mala_acceptance_rate, reset_epoch_buffers, state_to_jax
from .training import compute_averaging_state, make_epoch_stats


class _Pending(NamedTuple):
    """What the coupling of an epoch hands to the exchange of the same epoch."""

    epoch: int  # global index of the epoch
    re_key: Any  # random key of the exchange decisions
    G: Any  # (R, 1 + N) energies at the last logged configurations, or None
    G_si_sum: Any  # (R,) sums of the walker energies, or None
    si_last: Any  # (R, N, D) last logged walkers, or None
    min_ncalls: int  # smallest step counter over all replicas
    g_ref: Any = None  # reference of the bias cap of the next epoch, or None without a cap


class VesperCoupling:
    """
    Pools the epoch data of all replicas, fits the shared network and pushes it to the replicas.

    Parameters
    ----------
    method: VESPER
        The method that owns the ladder. Its network, optimizer and histories are updated, on
        every rank when running with MPI (the histories only on rank 0).
    start: int
        Global timestep at which the run starts (0 for a new run).
    end: int
        Global timestep at which the run ends. The last epoch also pushes the optimizer state to
        the replicas, and is always recorded.

    Attributes
    ----------
    interval: int
        Number of timesteps of an epoch.
    stats: list
        Scalar statistics of the recorded epochs of this run.
    pending: Optional[_Pending]
        Data of the last epoch for the exchange.
    """

    def __init__(self, method, start: int = 0, end: int = 0, checkpoint_interval=None):
        self.method = method
        self.interval = int(method.steps_per_epoch)
        self.start = int(start)
        self.end = int(end)
        self.checkpoint_interval = checkpoint_interval
        self.stats = []
        self.pending = None
        self.pending_stats = None
        method.last_checkpoint_epoch_stats = self.stats

    def begin(self, replicas, timestep: int) -> None:
        """
        Sets the reference of the bias cap of a new run, the same in all replicas.

        It is the mean of the network output at the initial collective variables of all replicas,
        computed on rank 0 and broadcast. A restarted run keeps the reference of its states.
        """
        method = self.method
        if method.bias_cap_kT is None or timestep != 0:
            return
        comm = getattr(replicas, "comm", None)
        xi = replicas.collective_variables()  # collective: every rank takes part
        g_ref = None
        if comm is None or comm.Get_rank() == 0:
            points = np.asarray(numpy.stack([numpy.reshape(x, -1) for x in xi]), dtype=np.float32)
            packed = pack(np.asarray(method.initial_params), method.submethods[0].layout)
            g_ref = np.asarray(np.mean(method.model.apply(packed, points)), dtype=np.float32)
        if comm is not None:
            g_ref = _to_device(comm.bcast(_to_host(g_ref), root=0))
        for sampler in replicas.samplers:
            sampler.state = sampler.state.with_(g_ref=g_ref)

    def synchronize(self, replicas, timestep: int) -> None:
        """Ends the epoch at global ``timestep``: fit, push the parameters, record the epoch."""
        method = self.method
        epoch_global = timestep // self.interval - 1
        epoch = (timestep - self.start) // self.interval - 1
        comm = getattr(replicas, "comm", None)
        is_root = comm is None or comm.Get_rank() == 0
        states = replicas.states

        try:
            local = (
                *collect_local_epoch_slabs_numpy(
                    states,
                    dims=method.dims,
                    n_walkers_si=method.n_walkers_si,
                    expected_xi_rows=int(method._minibatch_layout["n_xi_rows_per_replica"]),
                    expected_si_snapshots=int(method._minibatch_layout["n_si_snapshots"]),
                ),
                [int(st.ncalls) for st in states],
                states[0].nn if states else None,
            )
        except RuntimeError as exc:
            if comm is None:
                raise
            local = str(exc)

        # Every rank takes the same decisions on the random keys and the averaging, so that the
        # master method stays identical everywhere; the fit is done on rank 0 only.
        averaging_blend, _, averaging_active, averaging_mode, next_running_count = (
            compute_averaging_state(method, epoch_global, 0)
        )
        re_key, method.key = random.split(method.key)
        if averaging_mode == "running" and averaging_active:
            method.averaging_count = int(next_running_count)

        gathered = [local] if comm is None else comm.gather(local, root=0)
        root_data, error = None, None
        if is_root:
            try:
                root_data = self._fit(gathered, averaging_blend, epoch_global, comm is not None)
            except Exception as exc:  # pylint: disable=broad-except
                if comm is None:
                    raise
                error = f"{type(exc).__name__}: {exc}"
        if comm is None:
            shared = root_data.shared
        else:
            shared, error = comm.bcast(
                (None if root_data is None else _to_host(root_data.shared), error), root=0
            )
            if error is not None:
                raise RuntimeError(f"VESPER epoch fit failed on rank 0: {error}")
            shared = _to_device(shared)

        method.model.parameters = shared["nn_packed"]
        method.initial_params = shared["params"]
        method.optimizer_state = shared["opt_state"]
        method.optimizer_global_step = int(shared["optimizer_global_step"])
        for replica in method.submethods:
            replica.initial_params = shared["params"]
            replica.initial_opt_state = shared["opt_state"]
            replica.optimizer_global_step = int(shared["optimizer_global_step"])
        independence = getattr(method, "walker_independence", None) is not None
        if independence:
            # The physical rows of the epoch, read before the push empties the buffers.
            rows = [sampler.state.xi_epoch_rows for sampler in replicas.samplers]
        checkpoint = (
            self.checkpoint_interval is not None and timestep % self.checkpoint_interval == 0
        )
        mala_accept = None
        if getattr(method, "walker_metropolis", False) and (checkpoint or timestep == self.end):
            mala_accept = replicas.gather(
                [mala_acceptance_rate(state.mala_acceptance) for state in states]
            )
            for sampler in replicas.samplers:
                current = sampler.state
                if current.mala_acceptance is not None:
                    sampler.state = current.with_(
                        mala_acceptance=np.zeros_like(current.mala_acceptance)
                    )
        self._push(replicas, shared, last=timestep == self.end or checkpoint)
        imh_accept = self._independence_move(replicas, rows, shared) if independence else None
        if imh_accept is not None and is_root:
            history = getattr(method, "walker_independence_acceptance", None)
            if history is None:
                history = method.walker_independence_acceptance = []
            history.append({"epoch_global": int(epoch_global), "accept": imh_accept})

        self.pending = _Pending(
            epoch_global,
            re_key,
            shared["G"],
            shared["G_si_sum"],
            shared["si_last"],
            int(shared["min_ncalls"]),
            shared["g_ref"],
        )
        self.pending_stats = None
        if is_root and (
            (epoch + 1) % max(method.output_freq, 1) == 0 or timestep == self.end or checkpoint
        ):
            fit = root_data
            _record_epoch_history(
                method, fit.xi_slab, fit.si_slab, fit.result.nn, fit.result.loss, epoch_global
            )
            self.pending_stats = make_epoch_stats(
                method,
                epoch,
                epoch_global,
                fit.result.loss,
                fit.result.fit_steps,
                0,
                0,
                snis_diagnostics=fit.result.snis_diagnostics,
            )
            if imh_accept is not None:
                self.pending_stats["walker_independence_accept"] = imh_accept
            if mala_accept is not None:
                self.pending_stats["walker_mala_accept"] = mala_accept
            self.stats.append(self.pending_stats)

    def _fit(self, gathered, averaging_blend, epoch_global, distributed):
        """Pools the slabs of all ranks and fits the network (on rank 0)."""
        method = self.method
        errors = [g for g in gathered if isinstance(g, str)]
        if errors:
            raise RuntimeError(errors[0])
        xi_slab = np.asarray(numpy.concatenate([g[0] for g in gathered]), dtype=np.float32)
        si_slab = np.asarray(numpy.concatenate([g[1] for g in gathered]), dtype=np.float32)
        xi_last = np.asarray(xi_slab[:, -1:, :], dtype=np.float32)
        si_last = np.asarray(si_slab[:, -1, :, :], dtype=np.float32).reshape(
            method.replicas, method.n_walkers_si, method.dims
        )
        min_ncalls = min(min(g[2]) for g in gathered if g[2])
        nn = next(g[3] for g in gathered if g[3] is not None)

        epoch_kernel = method.kernels["epoch"]
        optimizer_state = method.optimizer_state
        step_offset = get_optimizer_state_step(optimizer_state)
        if step_offset is None:
            step_offset = int(method.optimizer_global_step)
        result = epoch_kernel["train_epoch"](
            method.model.apply,
            epoch_kernel["fit"],
            xi_slab,
            si_slab,
            xi_last,
            si_last,
            nn,
            optimizer_state,
            averaging_blend,
            np.asarray(epoch_global, dtype=np.int32),
            np.asarray(UNIT_REGULARIZER_SCALES, dtype=np.float32),
            np.int32(step_offset),
            epoch_kernel["layout"],
        )
        shared = dict(
            params=result.nn.params,
            nn_packed=result.nn_packed,
            opt_state=result.opt_state,
            optimizer_global_step=result.optimizer_global_step,
            G=result.G_fused_last,
            G_si_sum=result.G_si_sum_last,
            si_last=si_last,
            min_ncalls=min_ncalls,
            g_ref=None,
        )
        if method.bias_cap_kT is not None:
            # One reference for the shared network: the mean over the physical rows of all replicas
            points = xi_slab.reshape(-1, method.dims)
            shared["g_ref"] = np.asarray(
                np.mean(method.model.apply(result.nn_packed, points)), dtype=np.float32
            )
        return _Fit(shared, result, xi_slab, si_slab)

    def _independence_move(self, replicas, rows, shared):
        """
        One independence Metropolis-Hastings move of the walkers of every local replica.

        It runs after the push, with the new network (and reference of the bias cap) that the
        walkers follow in the next epoch, and with the physical rows ``rows`` of the epoch just
        fitted, of the same replica, as the centers of the proposal. The key is split from the
        key of the method on every rank and folded with the index of the replica. Returns the
        accepted fraction of every replica, in global order, on every rank.

        A per-walker exchange with ``acceptance="logged"`` rebuilds the walkers of the replicas
        it changes from the last logged walkers, from before this move; for those replicas the
        move of that epoch is undone, which leaves the sampled law unchanged.
        """
        method = self.method
        key, method.key = random.split(method.key)
        g_ref = shared["g_ref"]
        si_warmup = int(method.si_warmup_steps)
        local = []
        for k, sampler, r in zip(replicas.local_indices, replicas.samplers, rows):
            move = method.submethods[k]._compiled_functions["independence_move"]
            state = sampler.state
            # The walker step feels the bias from ``si_warmup`` calls on; before, its law is flat.
            si_mask = np.asarray(float(int(numpy.asarray(state.ncalls)) >= si_warmup), np.float32)
            si, accepted = move(
                state.si, r, random.fold_in(key, k), state.nn_packed, state.nn.std, si_mask, g_ref
            )
            sampler.state = state.with_(si=si)
            local.append(float(accepted))
        return [float(a) for a in replicas.gather(local)]

    def _push(self, replicas, shared, last):
        """Gives the new network to the replicas of this process and empties their buffers."""
        params = np.asarray(shared["params"])
        packed = pack(params, self.method.submethods[0].layout)
        g_ref = shared["g_ref"]
        opt_state = shared["opt_state"] if last else None
        step = shared["optimizer_global_step"] if last else None
        for sampler in replicas.samplers:
            state = sampler.state
            sampler.state = reset_epoch_buffers(
                state, NNData(params, state.nn.mean, state.nn.std), packed, opt_state, step, g_ref
            )


class _Fit(NamedTuple):
    shared: dict
    result: Any
    xi_slab: Any
    si_slab: Any


class VesperExchange:
    """
    Exchange between neighboring replicas at the end of an epoch, after :class:`VesperCoupling`.

    The physical configurations are exchanged by a
    :class:`~pysages.replicas.exchange.BiasExchange` with two passes, an even and an odd one, whose
    random numbers are the first two splits of the key of the epoch. The auxiliary walkers of the
    replicas, which have the bias ``+alpha G``, are exchanged with the next two splits, either as
    blocks (their states and keys swap) or one by one (``aux_swaps="per_walker"``). The key is
    split every epoch; exchanges are attempted if the exchange is on, every replica made at least
    ``warmup_steps`` steps and the global epoch index is a multiple of ``interval``. Replicas in
    ``exclude`` take part in no exchange, neither their physical configurations nor their auxiliary
    walkers: pairs that contain them are not attempted and not counted, and the random numbers of
    the other pairs are the same as without exclusion. The second pass is decided on the values
    after the swaps that actually happened in the first, so an excluded replica in the middle
    splits the ladder into independent ladders.

    Parameters
    ----------
    method: VESPER
        The method that owns the ladder.
    coupling: VesperCoupling
        The coupling that provides the data of each epoch.

    Attributes
    ----------
    interval: int
        Number of timesteps of an epoch.
    state: Optional[ExchangeState]
        State of the physical exchange (counters and labels); stored in the result of a run.
    xi_pairs, si_pairs: list
        Pairs of replicas whose configurations and auxiliary walkers were exchanged by the last
        call, in the order in which they were applied (block mode; empty for per-walker mode).
    pw_changed, pw_si_post: Optional[numpy.ndarray]
        In per-walker mode, which replicas received other walkers in the last call and the walkers
        of all replicas after the exchange.
    values: Optional[list]
        The energies the physical acceptance was computed from in the last call.
    """

    def __init__(self, method, coupling: VesperCoupling):
        self.method = method
        self.coupling = coupling
        self.interval = int(method.steps_per_epoch)
        self.mode = method.re_acceptance
        self._alphas = np.asarray(method.alphas, dtype=np.float32)
        self._scaling = 1.0 / float(method.kT)
        self._exclude = frozenset(method.re_exclude_replicas)
        self.inner = BiasExchange(
            None,
            float(method.kT),
            self.interval,
            seed=method.seed,
            swap=self._swap,
            passes="both",
            observe=self._observe,
            log_acceptance=self._log_acceptance,
            exclude=self._exclude,
        )
        self.values = None
        self._reset_log()

    @property
    def state(self):
        return self.inner.state

    @state.setter
    def state(self, value):
        self.inner.state = value

    def _reset_log(self):
        self.xi_pairs, self.si_pairs = [], []
        self.pw_changed = self.pw_si_post = None

    # Values of the exchange

    def _log_acceptance(self, i, j, v_i, v_j):
        return ((self._alphas[j] - self._alphas[i]) * self._scaling) * (v_j - v_i)

    def _observe(self, replicas):
        return self._xi_values

    def _network(self):
        method = self.method
        packed = pack(np.asarray(method.initial_params), method.submethods[0].layout)
        return packed, np.array(float(method.kT))

    def _current_values(self, replicas):
        """
        Energies of the live configurations and walkers with the network of the next epoch.

        With the bias cap these are the deployed energies ``c * tanh((G - G_ref) / c)`` of the
        network of the next epoch and its reference, times the scale of the network.
        """
        method = self.method
        packed, std = self._network()
        cap, g_ref = method.bias_cap_kT, self.coupling.pending.g_ref

        def energy(points):
            g = method.model.apply(packed, points).squeeze()
            return g if cap is None else cap * np.tanh((g - g_ref) / cap)

        xi = replicas.collective_variables(replicas.methods[0].snapshot_cv)
        local = [
            energy(np.reshape(np.asarray(xi[k]), (1, -1))) * std for k in replicas.local_indices
        ]
        G_xi = replicas.gather(_to_host(local))
        live_si = [sampler.state.si for sampler in replicas.samplers]
        if getattr(replicas, "comm", None) is not None:
            live_si = replicas.gather(_to_host(live_si))
        si = np.stack([np.asarray(x) for x in live_si])
        G_si = vmap(energy)(si) * std
        return [np.asarray(g) for g in G_xi], np.sum(G_si, axis=1), G_si, si

    # Moving the state of a replica

    @staticmethod
    def _local(replicas):
        return dict(zip(replicas.local_indices, replicas.samplers))

    def _swap(self, replicas, i, j):
        """Exchanges two configurations, and the random keys of their dynamics."""
        local = self._local(replicas)

        def put(k, own, other):
            local[k].state = local[k].state.with_(xi_key=other)

        replicas.swap(i, j)
        replicas.pair_swap(i, j, lambda k: local[k].state.xi_key, put)
        self.xi_pairs.append((int(i), int(j)))

    def _swap_walkers(self, replicas, i, j):
        """Exchanges the auxiliary walkers, and their random keys, of two replicas."""
        local = self._local(replicas)

        def get(k):
            return (local[k].state.si, local[k].state.si_key)

        def put(k, own, other):
            local[k].state = local[k].state.with_(si=other[0], si_key=other[1])

        replicas.pair_swap(i, j, get, put)

    def _replace_walkers(self, replicas, post, changed):
        """Gives the replicas flagged in ``changed`` their walkers after a per-walker exchange."""
        for k, sampler in zip(replicas.local_indices, replicas.samplers):
            if changed[k]:
                state = sampler.state
                sampler.state = state.with_(si=np.asarray(post[k], dtype=state.si.dtype))

    # The exchange

    def __call__(self, replicas, timestep: int = 0) -> None:
        method, pending = self.method, self.coupling.pending
        self._reset_log()
        self.values = None
        enabled = bool(
            method.re
            and pending.min_ncalls >= method.re_warmup_steps
            and pending.epoch % method.re_interval == 0
        )
        if not enabled:
            return
        n = len(replicas)
        if self.inner.state is None:
            self.inner.state = self.inner._initial_state(n)
        self.inner.state = self.inner.state._replace(key=pending.re_key)

        if self.mode == "logged":
            G_xi = [pending.G[k, 0] for k in range(n)]
            G_si_sum, G_si, si_walkers = pending.G_si_sum, pending.G[:, 1:], pending.si_last
        else:
            G_xi, G_si_sum, G_si, si_walkers = self._current_values(replicas)
        self._xi_values = G_xi
        self.values = G_xi

        self.inner(replicas, timestep)

        # The two random keys of the walkers continue the chain after the two physical passes.
        key = self.inner.state.key
        key, rng_even = random.split(key)
        key, rng_odd = random.split(key)
        allowed = np.asarray(
            [not (p in self._exclude or p + 1 in self._exclude) for p in range(n - 1)]
        )
        alphas, kT = self._alphas, float(method.kT)
        n_si = 0
        if method.aux_swaps == "per_walker":
            mask_even, mask_odd = swap_masks_per_walker(
                alphas, kT, G_si, rng_even, rng_odd, allowed
            )
            post, changed = _compute_perwalker_si_postswap(si_walkers, mask_even, mask_odd, n)
            self._replace_walkers(replicas, post, changed)
            self.pw_changed, self.pw_si_post = changed, post
            n_si = int(numpy.asarray(mask_even).sum() + numpy.asarray(mask_odd).sum())
        else:
            mask_even, mask_odd = swap_masks_block(alphas, kT, G_si_sum, rng_even, rng_odd, allowed)
            self.si_pairs = _swap_pairs_from_masks(mask_even, mask_odd, n)
            for i, j in self.si_pairs:
                self._swap_walkers(replicas, i, j)
            n_si = len(self.si_pairs)

        stats = self.coupling.pending_stats
        if stats is not None:
            stats["re_accept_xi_total"] = len(self.xi_pairs)
            stats["re_accept_si_total"] = n_si


def run_ladder(
    method_or_result,
    context_generator,
    context_args,
    comm=None,
    *,
    checkpoint_interval=None,
    checkpoint_observer=None,
    restore_native=None,
    **backend_kwargs,
):
    """
    Runs the ladder of a :class:`VESPER` method with :func:`pysages.replicas.run_replicas`.

    Runs ``method.epochs`` epochs, continuing from a previous result if one is given. With a
    communicator the replicas are distributed over its ranks and every rank returns the result
    (the histories of the method are kept on rank 0 only). ``backend_kwargs`` are the options of the
    backend of :func:`pysages.run`, for example ``jit_compile=False`` for JAX MD.

    A run can pass a checkpoint interval in MD steps, aligned with epoch and run boundaries.
    The observer receives the current :class:`Result`, the bound replica contexts of this process
    and their global replica indices, after any exchange. With a communicator it is called on
    every rank (the result is gathered on all of them; its histories are complete on rank 0).
    A restarting caller can pass ``restore_native(context, index)`` to load its backend state
    instead of a portable snapshot; ``index`` is the global replica index.
    """
    method = get_method(method_or_result)
    if comm is not None and comm.Get_size() <= 1:
        raise ValueError("MPI execution of VESPER needs a communicator with more than one rank")
    spe = int(method.steps_per_epoch)
    timesteps = int(method.epochs) * spe

    if isinstance(method_or_result, Result):
        previous = method_or_result
        states = [state_to_jax(_final(state)) for state in previous.states]
        start = int(method._replicas_timestep)
        first = ReplicasResult(
            method.submethods,
            states,
            None,
            [_final(snapshot) for snapshot in previous.snapshots],
            start,
            method._replicas_exchange_state,
        )
    else:
        first, start = method.submethods, 0

    if checkpoint_interval is not None and (
        checkpoint_interval <= 0
        or checkpoint_interval % spe
        or start % checkpoint_interval
        or timesteps % checkpoint_interval
    ):
        raise ValueError("Ladder checkpoints must align with completed epochs and run boundaries")

    coupling = VesperCoupling(method, start, start + timesteps, checkpoint_interval)
    exchange = VesperExchange(method, coupling) if method.re else None

    def observe(replicas, timestep, exchange_state):
        method._replicas_timestep = timestep
        method._replicas_exchange_state = exchange_state
        result = Result(method, replicas.gather_states(), None, replicas.gather_snapshots())
        checkpoint_observer(result, replicas.contexts, replicas.local_indices)

    n_workers = max(1, min(int(method.replica_workers or method.replicas), method.replicas))
    config = ReplicasConfiguration(
        executor=ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else _serial()
    )
    args = [dict(deepcopy(context_args), replica_num=k) for k in range(method.replicas)]
    result = run_replicas(
        first,
        context_generator,
        timesteps,
        coupling=coupling,
        exchange=exchange,
        context_args=args,
        config=config,
        comm=comm,
        checkpoint_interval=checkpoint_interval,
        checkpoint_observer=observe if checkpoint_observer is not None else None,
        restore_native=restore_native,
        **backend_kwargs,
    )
    method._replicas_timestep = result.timestep
    method._replicas_exchange_state = result.exchange_state
    return Result(method, result.states, None, result.snapshots)


def _final(value):
    return value[-1] if isinstance(value, list) and value else value


def _serial():
    return ReplicasConfiguration().executor
