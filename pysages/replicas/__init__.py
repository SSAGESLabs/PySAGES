# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

# flake8: noqa F401

"""
Tools for running several replicas of a simulation that communicate.

- :class:`ReplicaSet` and :func:`run_replicas` run :math:`K` replicas in one process, each with
  its own sampling method, and call a :class:`Coupling` and an exchange scheme between segments.
- :class:`MPIReplicaSet` distributes the replicas over the ranks of an MPI communicator
  (``run_replicas(..., comm=comm)``).
- :class:`BiasExchange` exchanges configurations between replicas that differ only in their bias.
- :func:`mbar`, :func:`reweight` and :func:`pool` combine the samples of all replicas and
  reweight them to any state.
"""

from .core import Coupling, ReplicaSet, ReplicasResult, run_replicas
from .exchange import BiasExchange, ExchangeState
from .mbar import MBARResult, Reweighting, ReweightingDiagnostics, mbar, pool, reweight
from .mpi import MPIReplicaSet
