# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Several simulation replicas in one process.

A :class:`ReplicaSet` bundles :math:`K` sampling contexts, :func:`run_replicas` advances them in
lockstep, and two optional hooks act between segments of the run: a :class:`Coupling`, which lets a
method share information between replicas, and an exchange (see
:class:`pysages.replicas.exchange.BiasExchange`), which swaps configurations between replicas.
"""

from contextlib import ExitStack
from importlib import import_module
from typing import Protocol

from pysages.backends import SamplingContext, split_bind_options
from pysages.methods.core import SamplingMethod
from pysages.methods.utils import ReplicasConfiguration
from pysages.typing import Callable, List, Optional, Sequence, Union
from pysages.utils import ToCPU, copy, device_platform


class Coupling(Protocol):
    """
    Interface for sharing information between replicas.

    The attribute ``interval`` is a number of timesteps. ``synchronize`` is called after all
    replicas reach a multiple of ``interval`` (counted on the global timestep) and before any
    exchange. This is where a method shares information between replicas, for example by training
    a model on the data of all of them and pushing the new parameters into every replica's state
    through ``replicas.samplers[k].state = ...``.

    A coupling may also define ``begin(replicas, timestep)``, called once when the replicas are
    ready and before the first step, for example to initialize shared quantities from the initial
    state of all replicas.
    """

    interval: int

    def synchronize(self, replicas: "ReplicaSet", timestep: int) -> None:
        """Couples the replicas at global ``timestep``."""


class ReplicaSet:
    """
    A collection of simulation replicas (sampling contexts) that live in the same process.

    Parameters
    ----------
    contexts: Sequence[SamplingContext]
        Already built sampling contexts, one per replica.
    """

    def __init__(self, contexts: Sequence):
        self.contexts = list(contexts)
        self.context_args = [{} for _ in self.contexts]

    @classmethod
    def create(
        cls,
        methods: Sequence[SamplingMethod],
        context_generator: Callable,
        context_args: Union[dict, Sequence[dict]] = {},
        callbacks: Optional[Sequence[Optional[Callable]]] = None,
        **kwargs,
    ):
        """
        Builds one ``SamplingContext`` per method.

        Parameters
        ----------
        methods: Sequence[SamplingMethod]
            Sampling method of each replica.
        context_generator: Callable
            Function that sets up a simulation context with the backend. It is called once per
            replica with the corresponding ``context_args`` unpacked.
        context_args: Union[dict, Sequence[dict]]
            Either one dictionary shared by all replicas or one dictionary per replica. The
            dictionaries are copied.
        callbacks: Optional[Sequence[Optional[Callable]]]
            Callback of each replica, or ``None`` for no callbacks.
        **kwargs:
            Passed down to the backend when binding each context.
        """
        methods = list(methods)
        size = len(methods)
        if isinstance(context_args, dict):
            args = [dict(context_args) for _ in range(size)]
        else:
            args = [dict(a) for a in context_args]
        callbacks = [None] * size if callbacks is None else list(callbacks)
        if len(args) != size or len(callbacks) != size:
            raise ValueError("methods, context_args and callbacks must have the same length.")

        contexts = [
            SamplingContext(m, context_generator, cb, a, **kwargs)
            for m, cb, a in zip(methods, callbacks, args)
        ]
        for context, a in zip(contexts, args):
            a["context"] = context.context
        replicas = cls(contexts)
        replicas.context_args = args
        return replicas

    def __len__(self):
        return len(self.contexts)

    def __enter__(self):
        with ExitStack() as stack:
            for context in self.contexts:
                stack.enter_context(context)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc_info):
        return self._stack.__exit__(*exc_info)

    @property
    def methods(self) -> List[SamplingMethod]:
        return [context.method for context in self.contexts]

    @property
    def samplers(self) -> list:
        return [context.sampler for context in self.contexts]

    @property
    def states(self) -> list:
        """Current method state of each replica."""
        return [sampler.state for sampler in self.samplers]

    def snapshots(self) -> list:
        """Copies of the current snapshot of each replica."""
        return [sampler.take_snapshot() for sampler in self.samplers]

    @property
    def local_indices(self) -> list:
        """Global indices of the replicas that live in this process."""
        return list(range(len(self.contexts)))

    def gather_states(self) -> list:
        """Method states of all replicas."""
        return self.states

    def gather_snapshots(self) -> list:
        """Copies of the snapshots of all replicas."""
        return self.snapshots()

    def gather_callbacks(self) -> list:
        """Callbacks of all replicas."""
        return [sampler.callback for sampler in self.samplers]

    def advance(self, timesteps: int, executor=None, **kwargs):
        """
        Runs every replica for ``timesteps`` steps.

        Replicas run in order unless an ``executor`` (a ``concurrent.futures.Executor``) is given.
        With an executor, all replicas must be able to run concurrently in this process, e.g. with
        a thread pool.
        """
        timesteps = int(timesteps)
        if executor is None:
            for context in self.contexts:
                context.run(timesteps, **kwargs)
        else:
            futures = [executor.submit(c.run, timesteps, **kwargs) for c in self.contexts]
            for future in futures:
                future.result()

    def collective_variables(self, cv: Optional[Callable] = None) -> list:
        """
        Collective variables of each replica.

        With ``cv=None`` this is ``state.xi`` of each replica, the value at the last bias
        evaluation, which in most backends lags the current configuration by one step. Otherwise
        it is ``cv(snapshot)`` on a copy of a snapshot of the current configuration.
        """
        if cv is None:
            return [sampler.state.xi for sampler in self.samplers]
        return [cv(_current_snapshot(context)) for context in self.contexts]

    def swap(self, i: int, j: int):
        """Exchanges the configurations of replicas ``i`` and ``j`` (the method states stay)."""
        _swap_configurations(self.contexts[i], self.contexts[j])

    def gather(self, local_values: Sequence) -> list:
        """
        Collects one value per local replica into a list in global order.

        ``local_values`` holds the values of the replicas of this process, in the order of
        ``local_indices``. In a single process this is the list itself; under MPI it is an
        allgather, so that every rank gets all values.
        """
        return list(local_values)

    def pair_swap(self, i: int, j: int, get: Callable, put: Callable):
        """
        Exchanges per-replica data between replicas ``i`` and ``j`` (global indices).

        ``get(k)`` returns the payload (a pytree) of the local replica ``k``, and
        ``put(k, own, other)`` installs on the local replica ``k`` the payload ``other`` that
        came from its partner, given its own previous payload ``own``. Both payloads are taken
        before either is installed. Under MPI only the owners of ``i`` and ``j`` act; across ranks
        the payloads travel as host copies and are converted back to jax arrays.
        """
        own_i, own_j = get(i), get(j)
        put(i, own_i, own_j)
        put(j, own_j, own_i)


def _current_snapshot(context):
    sampler = context.sampler
    if context.backend_name == "jax-md":
        # The jax-md sampler's snapshot is refreshed before each integration step, so it trails
        # the integrator state by one step.
        backend = import_module(".jax-md", package="pysages.backends")
        return backend.update_snapshot(sampler.snapshot, sampler.context_state.state)
    return sampler.take_snapshot()


def _swap_configurations(ctx_i, ctx_j):
    si, sj = ctx_i.sampler, ctx_j.sampler
    if ctx_i.backend_name == "jax-md" and ctx_j.backend_name == "jax-md":
        # Jax arrays are immutable, so exchanging references exchanges the integrator states.
        si.context_state, sj.context_state = sj.context_state, si.context_state
        si.snapshot, sj.snapshot = sj.snapshot, si.snapshot
        return
    if ctx_i.backend_name == "openmm" and ctx_j.backend_name == "openmm":
        state_i, state_j = si.take_exchange_state(), sj.take_exchange_state()
        si.restore_exchange_state(state_j)
        sj.restore_exchange_state(state_i)
        return
    # Some backends expose live views of engine buffers as `snapshot` and `restore` writes through
    # them, so both snapshots are copied before either replica is restored.
    snap_i, snap_j = si.take_snapshot(), sj.take_snapshot()
    si.restore(snap_j)
    sj.restore(snap_i)


class ReplicasResult:
    """
    Final state of a run with several replicas, including what is needed to restart it.

    Parameters
    ----------
    methods: List[SamplingMethod]
        The sampling method of each replica.
    states: list
        The last state of the sampling method of each replica.
    callbacks: Optional[list]
        Callback of each replica, or ``None`` if there were none.
    snapshots: list
        Last snapshot of each replica.
    timestep: int
        Global number of timesteps reached.
    exchange_state: Optional[ExchangeState]
        State of the exchange scheme, or ``None`` if there was none.
    """

    def __init__(self, methods, states, callbacks, snapshots, timestep, exchange_state=None):
        self.methods = methods
        self.states = states
        self.callbacks = callbacks
        self.snapshots = snapshots
        self.timestep = timestep
        self.exchange_state = exchange_state


def _build_methods(methods, config):
    if isinstance(methods, SamplingMethod):
        return [methods] * config.copies
    methods = list(methods)
    if config.copies not in (1, len(methods)):
        raise ValueError(
            f"config.copies ({config.copies}) must be 1 or equal to the number of methods "
            f"({len(methods)})."
        )
    return methods


def run_replicas(
    methods: Union[SamplingMethod, Sequence[SamplingMethod], ReplicasResult],
    context_generator: Callable,
    timesteps: Union[int, float],
    coupling: Optional[Coupling] = None,
    exchange: Optional[Callable] = None,
    callbacks: Optional[Sequence[Optional[Callable]]] = None,
    context_args: Union[dict, Sequence[dict]] = {},
    post_run_action: Optional[Callable] = None,
    config: ReplicasConfiguration = ReplicasConfiguration(),
    comm=None,
    checkpoint_interval: Optional[int] = None,
    checkpoint_observer: Optional[Callable] = None,
    restore_native: Optional[Callable] = None,
    **kwargs,
) -> ReplicasResult:
    """
    Runs several replicas of a simulation in one process.

    All replicas advance to the next event, which is the next multiple of ``coupling.interval``
    or ``exchange.interval`` on the global timestep (or the end of the run). Then
    ``coupling.synchronize(replicas, timestep)`` is called if due, and afterwards
    ``exchange(replicas, timestep)``.

    Parameters
    ----------
    methods: Union[SamplingMethod, Sequence[SamplingMethod], ReplicasResult]
        A single method (replicated ``config.copies`` times), a sequence with one method per
        replica (``config.copies`` must then be 1 or equal to its length), or the result of a
        previous call, from which the run is restarted.
    context_generator: Callable
        Function that sets up a simulation context with the backend.
    timesteps: Union[int, float]
        Number of timesteps to run. When restarting, this is the number of additional steps.
    coupling: Optional[Coupling]
        Hook to share information between replicas.
    exchange: Optional[Callable]
        Callable ``exchange(replicas, timestep)`` with an ``interval`` attribute, for example a
        :class:`pysages.replicas.exchange.BiasExchange`. Its ``state`` is stored in the result.
    callbacks: Optional[Sequence[Optional[Callable]]]
        Callback of each replica.
    context_args: Union[dict, Sequence[dict]]
        Arguments for ``context_generator``, shared or one dictionary per replica.
    post_run_action: Optional[Callable]
        Called at the end inside each replica's context with that replica's ``context_args``.
    config: ReplicasConfiguration
        Number of copies for a single method, and the executor used to advance the replicas.
    comm: Optional[mpi4py.MPI.Comm]
        If given, the replicas are distributed over the ranks of this communicator (see
        :class:`pysages.replicas.mpi.MPIReplicaSet`). Every rank calls this function with the same
        arguments and gets the global result. ``coupling`` and ``exchange`` then see all replicas
        through ``len``, ``collective_variables`` and ``swap``, while ``samplers`` and ``states``
        hold only the replicas of the rank.
    checkpoint_interval, checkpoint_observer
        Call ``checkpoint_observer(replicas, timestep, exchange_state)`` at each checkpoint
        boundary, after coupling and exchange and while contexts are alive. With ``comm`` it is
        called on every rank, which holds the contexts of its own replicas only
        (``replicas.local_indices``); the observer may call the collective methods of ``replicas``.
    restore_native
        When restarting, call ``restore_native(context, index)`` on each bound SamplingContext in
        place of restoring its portable snapshot. ``index`` is the global replica index, also
        with ``comm``.
    **kwargs:
        Options of the backend. The binding options (``jit_compile`` for JAX MD) are applied when
        each replica is bound to its simulation context, the rest are passed down to the backend
        ``run`` function.

    Returns
    -------
    ReplicasResult
    """
    timesteps = int(timesteps)
    if (checkpoint_interval is None) != (checkpoint_observer is None):
        raise ValueError("Checkpoint interval and observer must be provided together")
    if checkpoint_interval is not None and checkpoint_interval <= 0:
        raise ValueError("Checkpoint interval must be positive")
    bind_kwargs, kwargs = split_bind_options(kwargs)
    restart = isinstance(methods, ReplicasResult)
    if restart:
        result = methods
        methods = result.methods
        callbacks = result.callbacks if callbacks is None else callbacks
        start = result.timestep
        if exchange is not None and result.exchange_state is not None:
            exchange.state = result.exchange_state
    else:
        methods = _build_methods(methods, config)
        start = 0
        if restore_native is not None:
            raise ValueError("Native restore requires a saved replica result")

    if comm is None:
        replicas = ReplicaSet.create(
            methods, context_generator, context_args, callbacks, **bind_kwargs
        )
    else:
        from pysages.replicas.mpi import MPIReplicaSet

        replicas = MPIReplicaSet.create(
            methods, context_generator, context_args, callbacks, comm=comm, **bind_kwargs
        )
    if restart:
        for context, k in zip(replicas.contexts, replicas.local_indices):
            sampler = context.sampler
            if restore_native is None:
                snapshot = result.snapshots[k]
                if device_platform(sampler.state.xi) == "cpu":
                    snapshot = copy(snapshot, ToCPU())
                sampler.restore(snapshot)
            else:
                restore_native(context, k)
            sampler.state = result.states[k]

    intervals = [h.interval for h in (coupling, exchange) if h is not None]
    if checkpoint_interval is not None:
        intervals.append(checkpoint_interval)
    end = start + timesteps
    t = start
    with config.executor as executor, replicas:
        begin = getattr(coupling, "begin", None)
        if begin is not None:
            begin(replicas, t)
        while t < end:
            t_next = min([end] + [(t // n + 1) * n for n in intervals])
            replicas.advance(t_next - t, executor, **kwargs)
            t = t_next
            if coupling is not None and t % coupling.interval == 0:
                coupling.synchronize(replicas, t)
            if exchange is not None and t % exchange.interval == 0:
                exchange(replicas, t)
            if checkpoint_observer is not None and t % checkpoint_interval == 0:
                checkpoint_observer(replicas, t, None if exchange is None else exchange.state)
        if post_run_action:
            for args in replicas.context_args:
                post_run_action(**args)

    cbs = replicas.gather_callbacks()
    cbs = None if all(cb is None for cb in cbs) else cbs
    exchange_state = None if exchange is None else exchange.state
    snapshots = replicas.gather_snapshots()
    return ReplicasResult(methods, replicas.gather_states(), cbs, snapshots, t, exchange_state)
