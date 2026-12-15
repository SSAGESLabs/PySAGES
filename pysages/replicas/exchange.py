# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Bias (Hamiltonian) replica exchange.

Replica :math:`k` is simulated with the bias :math:`b_k`. Neighbouring levels exchange
configurations with the Metropolis probability :math:`\\min(1, A)`, where

.. math::

    \\log A = \\beta [b_i(\\xi_i) + b_j(\\xi_j) - b_i(\\xi_j) - b_j(\\xi_i)].

Only the bias differs between levels, so the potential energy of the system cancels.

The values that enter the acceptance (by default the collective variable of each replica) can be
supplied by ``observe``, and the acceptance itself can be replaced by a closed form with
``log_acceptance``. Exchange sweeps can alternate between the even and odd neighbour pairs, or do
both passes in one call (``passes="both"``).
"""

import numpy
from jax import numpy as np
from jax import random

from pysages.typing import Callable, JaxArray, NamedTuple, Optional, Sequence

PASSES = ("alternate", "both")


class ExchangeState(NamedTuple):
    """
    State of a replica exchange scheme.

    key: JaxArray
        Pseudo random number generator key.

    sweep: int
        Number of sweeps done. Its parity selects the even or odd neighbour pairs.

    attempted: numpy.ndarray
        Number of attempted exchanges for each of the ``K - 1`` neighbour pairs.

    accepted: numpy.ndarray
        Number of accepted exchanges for each of the ``K - 1`` neighbour pairs.

    labels: numpy.ndarray
        For each level, the index of the replica trajectory that currently sits there. It starts
        as ``arange(K)`` and is permuted on accepted exchanges.
    """

    key: JaxArray
    sweep: int
    attempted: numpy.ndarray
    accepted: numpy.ndarray
    labels: numpy.ndarray


class BiasExchange:
    """
    Neighbour exchange between replicas that differ in their bias.

    Parameters
    ----------
    bias_energy: Optional[Callable]
        ``bias_energy(k, xi)`` is the energy of the bias of level ``k`` at the collective variable
        value ``xi``, in the same units as ``kT``. It may be ``None`` when ``log_acceptance`` is
        given.
    kT: float
        Thermal energy.
    interval: int
        Number of timesteps between exchange sweeps.
    cv: Optional[Callable]
        Function of a snapshot that gives the collective variable to exchange on. By default the
        ``state.xi`` of each replica is used, which is the value at the last bias evaluation and,
        in most backends, lags the configuration that is swapped by one step. Pass ``cv`` to make
        the acceptance use the configuration that is actually exchanged.
    seed: int
        Seed of the random number generator.
    swap: Optional[Callable]
        ``swap(replicas, i, j)`` replaces the default ``replicas.swap(i, j)``, for methods that
        parameterise the level in their state.
    passes: str
        ``"alternate"`` (default) sweeps the even pairs ``(0, 1), (2, 3), ...`` on even calls and
        the odd pairs ``(1, 2), ...`` on odd calls. ``"both"`` does an even and then an odd pass in
        every call. Between the passes the observed values travel with the exchanged
        configurations (entries ``i`` and ``j`` of the values are swapped on acceptance), so the
        odd pass sees the configurations that the even pass left at each level. Accepted pairs are
        applied in order, the even pairs ascending and then the odd pairs ascending. Each pass
        draws its random numbers with ``key, subkey = random.split(key)`` followed by
        ``log_u = jax.numpy.log(random.uniform(subkey, (K - 1,)))`` (default dtype), where pair
        ``i`` uses ``log_u[i]``. In this mode attempts and acceptances of both passes are counted.
    observe: Optional[Callable]
        ``observe(replicas)`` returns the values to exchange on, one per replica in global order.
        Under MPI it must return the same list on every rank. By default it is
        ``replicas.collective_variables(cv)``.
    log_acceptance: Optional[Callable]
        ``log_acceptance(i, j, v_i, v_j)`` returns the logarithm of the acceptance ratio of the
        pair of levels ``i`` and ``j = i + 1`` whose observed values are ``v_i`` and ``v_j``. It
        replaces the formula built from ``bias_energy`` and ``kT``, e.g. for closed forms or to
        control the precision. A pair is accepted if ``log_u[i] < log_a``, where the comparison
        promotes the dtypes as numpy does (a float32 ``log_a`` is compared against the float64
        ``log_u`` in float64).
    exclude: Sequence[int]
        Replicas that do not take part in exchanges. Pairs that contain one of them are not
        attempted and are not counted; the random numbers of the other pairs are not changed. The
        second pass is decided on the values after the swaps that happened in the first, so an
        excluded replica in the middle splits the ladder into independent ladders.

    Attributes
    ----------
    state: Optional[ExchangeState]
        Created on the first call for the number of replicas given, or set for a restart.
    """

    def __init__(
        self,
        bias_energy: Callable,
        kT: float,
        interval: int,
        cv: Optional[Callable] = None,
        seed: int = 0,
        swap: Optional[Callable] = None,
        passes: str = "alternate",
        observe: Optional[Callable] = None,
        log_acceptance: Optional[Callable] = None,
        exclude: Sequence[int] = (),
    ):
        if passes not in PASSES:
            raise ValueError(f"passes must be one of {PASSES}, got {passes!r}")
        if bias_energy is None and log_acceptance is None:
            raise ValueError("Either bias_energy or log_acceptance must be given.")
        self.bias_energy = bias_energy
        self.kT = kT
        self.interval = interval
        self.cv = cv
        self.seed = seed
        self.swap = swap
        self.passes = passes
        self.observe = observe
        self.log_acceptance = log_acceptance
        self.exclude = frozenset(int(k) for k in exclude)
        self.state = None

    def _initial_state(self, size):
        n_pairs = max(size - 1, 0)
        zeros = numpy.zeros(n_pairs, dtype=numpy.int64)
        return ExchangeState(
            random.PRNGKey(self.seed), 0, zeros, zeros.copy(), numpy.arange(size, dtype=numpy.int64)
        )

    def _log_acceptance(self, i, j, v_i, v_j):
        if self.log_acceptance is not None:
            return numpy.asarray(self.log_acceptance(i, j, v_i, v_j))

        def b(k, x):
            return numpy.asarray(self.bias_energy(k, x), dtype=numpy.float64).reshape(())

        return (b(i, v_i) + b(j, v_j) - b(i, v_j) - b(j, v_i)) / self.kT

    def __call__(self, replicas, timestep: int = 0):
        """Performs one exchange sweep (one pass, or two with ``passes="both"``)."""
        size = len(replicas)
        if self.state is None:
            self.state = self._initial_state(size)
        key, sweep, attempted, accepted, labels = self.state
        n_draws = max(size - 1, 1)
        if self.passes == "alternate":
            key, subkey = random.split(key)
            log_u = numpy.log(numpy.asarray(random.uniform(subkey, (n_draws,))))
            passes = [(sweep % 2, log_u)]
        else:
            passes = [(0, None), (1, None)]

        if self.observe is None:
            values = list(replicas.collective_variables(self.cv))
        else:
            values = list(self.observe(replicas))

        attempted, accepted, labels = attempted.copy(), accepted.copy(), labels.copy()
        for parity, log_u in passes:
            if log_u is None:
                key, subkey = random.split(key)
                log_u = numpy.asarray(np.log(random.uniform(subkey, (n_draws,))))
            for i in range(parity, size - 1, 2):
                j = i + 1
                if i in self.exclude or j in self.exclude:
                    continue
                log_a = self._log_acceptance(i, j, values[i], values[j])
                attempted[i] += 1
                if log_u[i] < log_a:
                    accepted[i] += 1
                    labels[i], labels[j] = labels[j], labels[i]
                    values[i], values[j] = values[j], values[i]
                    if self.swap is None:
                        replicas.swap(i, j)
                    else:
                        self.swap(replicas, i, j)
        self.state = ExchangeState(key, sweep + 1, attempted, accepted, labels)

    def acceptance_rates(self):
        """Fraction of accepted exchanges for each neighbour pair."""
        _, _, attempted, accepted, _ = self.state
        return accepted / numpy.maximum(attempted, 1)
