pysages.replicas
----------------

.. rubric:: Overview

.. autosummary::

   pysages.replicas.core.ReplicaSet
   pysages.replicas.core.Coupling
   pysages.replicas.core.ReplicasResult
   pysages.replicas.core.run_replicas
   pysages.replicas.mpi.MPIReplicaSet
   pysages.replicas.exchange.BiasExchange
   pysages.replicas.exchange.ExchangeState
   pysages.replicas.mbar.mbar
   pysages.replicas.mbar.MBARResult
   pysages.replicas.mbar.reweight
   pysages.replicas.mbar.Reweighting
   pysages.replicas.mbar.pool

For periodic OpenMM simulations, replica exchange requires the same fixed box
vectors on every replica. A swap transfers particle state and leaves the box
vectors with the simulation context.

.. rubric:: Example

Two harmonic umbrellas that exchange configurations every 100 steps, followed by an MBAR
estimate pooled over both replicas (``generate_simulation`` is any backend context generator):

.. code-block:: python

    import numpy
    from pysages.colvars import DihedralAngle
    from pysages.methods import HarmonicBias
    from pysages.replicas import BiasExchange, run_replicas

    cvs = [DihedralAngle([4, 6, 8, 14])]
    kspring, centers, kT = 50.0, [-1.0, -0.5], 2.494

    def bias_energy(k, xi):
        return 0.5 * kspring * numpy.sum((numpy.asarray(xi) - centers[k]) ** 2)

    methods = [HarmonicBias(cvs, kspring, c) for c in centers]
    exchange = BiasExchange(bias_energy, kT, interval=100, seed=42)
    result = run_replicas(methods, generate_simulation, 10_000, exchange=exchange)
    print(exchange.acceptance_rates())

.. rubric:: Details

.. automodule:: pysages.replicas.core
    :synopsis: Several replicas of a simulation in one process.
    :members:

.. automodule:: pysages.replicas.exchange
    :synopsis: Bias replica exchange.
    :members:

.. automodule:: pysages.replicas.mbar
    :synopsis: Multistate Bennett acceptance ratio.
    :members:

.. automodule:: pysages.replicas.mpi
    :synopsis: Replicas distributed over MPI ranks.
    :members:
