# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Replicas distributed over the processes of an MPI communicator.

:class:`MPIReplicaSet` has the interface of :class:`pysages.replicas.core.ReplicaSet`, but each
rank builds and advances only a block of the replicas. Only small arrays (the collective variables)
and the configurations of the replicas that are swapped across ranks are communicated.

Every rank must call the exchange with identical inputs. Since the collective variables are
gathered on all ranks and the random numbers depend on the shared exchange state, all ranks take
the same accept decisions and no decision needs to be broadcast. This requires that the
``bias_energy`` of the exchange is deterministic and gives the same values on all ranks.
"""

import jax
import numpy
from jax import numpy as np

from pysages.replicas.core import ReplicaSet, _swap_configurations


def _to_host(tree):
    """Copies the jax arrays of a pytree to numpy arrays, so that nothing live is communicated."""
    return jax.tree_util.tree_map(
        lambda x: numpy.array(x) if isinstance(x, (jax.Array, numpy.ndarray)) else x, tree
    )


def _to_device(tree):
    return jax.tree_util.tree_map(
        lambda x: np.asarray(x) if isinstance(x, numpy.ndarray) else x, tree
    )


class MPIReplicaSet(ReplicaSet):
    """
    A collection of :math:`K` replicas distributed over the ranks of an MPI communicator.

    Replicas are assigned to ranks in contiguous blocks, ``numpy.array_split(arange(K), size)``.
    ``contexts``, ``methods``, ``samplers``, ``states`` and ``context_args`` refer to the replicas
    of this rank only, whose global indices are ``local_indices``. ``len(replicas)`` is the global
    number of replicas, and ``collective_variables`` and ``swap`` use global indices.

    Parameters
    ----------
    contexts: Sequence[SamplingContext]
        Sampling contexts of the replicas of this rank.
    comm: mpi4py.MPI.Comm
        Communicator, by default ``MPI.COMM_WORLD``.
    local_indices: Sequence[int]
        Global indices of the replicas of this rank.
    size: int
        Global number of replicas.
    """

    def __init__(self, contexts, comm=None, local_indices=None, size=None):
        super().__init__(contexts)
        if comm is None:
            from mpi4py import MPI

            comm = MPI.COMM_WORLD
        self.comm = comm
        self._local_indices = list(
            range(len(self.contexts)) if local_indices is None else local_indices
        )
        self._size = len(self.contexts) if size is None else size
        sizes = comm.allgather(len(self._local_indices))
        self._owner = [r for r, n in enumerate(sizes) for _ in range(n)]

    @classmethod
    def create(
        cls, methods, context_generator, context_args={}, callbacks=None, comm=None, **kwargs
    ):
        """
        Builds the sampling contexts of the replicas of this rank.

        ``methods``, ``context_args`` and ``callbacks`` are the global per-replica lists of all
        :math:`K` replicas, as in :meth:`ReplicaSet.create`. The arguments are described there.
        """
        if comm is None:
            from mpi4py import MPI

            comm = MPI.COMM_WORLD
        methods = list(methods)
        size = len(methods)
        if isinstance(context_args, dict):
            context_args = [context_args] * size
        callbacks = [None] * size if callbacks is None else list(callbacks)
        if len(context_args) != size or len(callbacks) != size:
            raise ValueError("methods, context_args and callbacks must have the same length.")
        mine = [
            int(k) for k in numpy.array_split(numpy.arange(size), comm.Get_size())[comm.Get_rank()]
        ]
        local = ReplicaSet.create(
            [methods[k] for k in mine],
            context_generator,
            [context_args[k] for k in mine],
            [callbacks[k] for k in mine],
            **kwargs,
        )
        replicas = cls(local.contexts, comm, mine, size)
        replicas.context_args = local.context_args
        return replicas

    def __len__(self):
        return self._size

    @property
    def local_indices(self) -> list:
        """Global indices of the replicas of this rank."""
        return list(self._local_indices)

    def collective_variables(self, cv=None) -> list:
        """Collective variables of all replicas, in global order, as numpy arrays on every rank."""
        local = [numpy.array(xi) for xi in super().collective_variables(cv)]
        return [xi for block in self.comm.allgather(local) for xi in block]

    def swap(self, i: int, j: int):
        """
        Exchanges the configurations of replicas ``i`` and ``j`` (global indices).

        When they live on different ranks, each owner sends a host copy of its configuration to the
        other with ``sendrecv`` and installs the one it receives. Other ranks do nothing.
        """
        owner_i, owner_j = self._owner[i], self._owner[j]
        rank = self.comm.Get_rank()
        if rank not in (owner_i, owner_j):
            return
        local = {k: c for k, c in zip(self._local_indices, self.contexts)}
        if owner_i == owner_j:
            return _swap_configurations(local[i], local[j])
        mine, other = (i, owner_j) if rank == owner_i else (j, owner_i)
        sampler = local[mine].sampler
        if local[mine].backend_name == "jax-md":
            sent = _to_host((sampler.context_state, sampler.snapshot))
            received = self.comm.sendrecv(sent, dest=other, source=other)
            sampler.context_state, sampler.snapshot = _to_device(received)
        elif local[mine].backend_name == "openmm":
            received = self.comm.sendrecv(sampler.take_exchange_state(), dest=other, source=other)
            sampler.restore_exchange_state(received)
        else:
            received = self.comm.sendrecv(
                _to_host(sampler.take_snapshot()), dest=other, source=other
            )
            # Snapshot restore uses backend views of device arrays.
            sampler.restore(_to_device(received))

    def gather(self, local_values) -> list:
        """Collects one value per local replica into a list in global order, on every rank."""
        return [x for block in self.comm.allgather(list(local_values)) for x in block]

    def pair_swap(self, i: int, j: int, get, put):
        """
        Exchanges per-replica data between replicas ``i`` and ``j`` (global indices).

        When they live on different ranks, each owner sends a host copy of its payload to the
        other with ``sendrecv`` and installs the one it receives, converted back to jax arrays.
        Other ranks do nothing. See :meth:`ReplicaSet.pair_swap`.
        """
        owner_i, owner_j = self._owner[i], self._owner[j]
        rank = self.comm.Get_rank()
        if rank not in (owner_i, owner_j):
            return
        if owner_i == owner_j:
            return super().pair_swap(i, j, get, put)
        mine, other = (i, owner_j) if rank == owner_i else (j, owner_i)
        own = get(mine)
        received = self.comm.sendrecv(_to_host(own), dest=other, source=other)
        put(mine, own, _to_device(received))

    def gather_states(self) -> list:
        """Method states of all replicas, in global order, on every rank."""
        return _to_device(self.gather(_to_host(self.states)))

    def gather_snapshots(self) -> list:
        """Copies of the snapshots of all replicas, in global order, on every rank."""
        return _to_device(self.gather(_to_host(self.snapshots())))

    def gather_callbacks(self) -> list:
        """Callbacks of all replicas, in global order, on every rank (they must be picklable)."""
        return self.gather([s.callback for s in self.samplers])
