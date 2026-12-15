pysages.methods.vesper
----------------------

.. rubric:: Overview

.. autosummary::

   pysages.methods.vesper.VESPER
   pysages.methods.vesper.AuxiliaryWalkers
   pysages.methods.vesper.Training
   pysages.methods.vesper.SNIS
   pysages.methods.vesper.Exchange
   pysages.methods.vesper.WalkerIndependence
   pysages.methods.vesper.VesperState

.. rubric:: Method

VESPER learns a bias potential as a neural network over the collective variables. A single
network :math:`G` is shared by a ladder of levels :math:`\alpha_k \in (0, 1]`. The simulated
system at level :math:`k` feels the physical bias :math:`-(1 - \alpha_k) G`, and a set of
auxiliary walkers that move in collective-variable space under overdamped Langevin dynamics feel
:math:`\alpha_k G`. At the end of every epoch the network is fit to separate the configurations
of the simulated system from those of the auxiliary walkers, and the new parameters are used for
the next epoch. A single level (``alphas=[alpha]``) is a single replica, and :math:`G` then
estimates the free energy along the collective variables up to a constant.

The bias force can be limited in two ways, which are different in kind. ``force_clip_kT``
rescales the force to a maximum norm wherever it is exceeded. The rescaled field is not the
gradient of any potential where the clip is active, so the applied bias is not conservative
there and the ensemble it samples is not the one defined by :math:`G` (a ``UserWarning`` is
emitted when the clip is set). ``bias_cap_kT`` instead replaces the applied energy by a smooth
bounded function of :math:`G`; the forces are the exact gradient of that energy, so the bias
stays conservative. The fit is unchanged and the two options are mutually exclusive. In a ladder
the network is shared, so all replicas use one reference :math:`G_{\mathrm{ref}}`, the mean of
:math:`G` over the physical samples of all replicas, and the exchange uses the capped energy,
which needs ``Exchange(acceptance="current")``.

The exchange is accepted on the configurations that are actually swapped, with the network the
next epoch runs with (``Exchange(acceptance="current")``, the default). The runs of the paper
computed the acceptance from the last logged configuration of each replica and the network
before the fit; ``Exchange(acceptance="logged")`` reproduces them.

By default, auxiliary walkers evolve under unadjusted Euler--Langevin dynamics. Setting
``walker_metropolis=True`` adds a Metropolis--Hastings acceptance check (MALA) so the walkers
sample ``exp(-alpha_k * E / kT)`` exactly even when a force clip is active; ``AuxiliaryWalkers``
can select ``dtype="float32"`` or ``"float64"`` precision for the walkers, and
``WalkerIndependence`` adds an optional per-epoch independence Metropolis--Hastings move built
from a KDE of the epoch's physical samples. In ``Training``, setting ``lr_decay_t0`` (with
``damp_lambda=1.0``) applies polynomial learning-rate decay across epochs, while
``SNIS(center_log_weights=True, max_backtracks=...)`` makes the overlap bounds invariant to
additive energy shifts and backtracks optimizer steps that leave the trust region.

Several levels run as replicas that share the network and can exchange configurations, see
:class:`pysages.methods.vesper.Exchange`. A ladder is run with the same
:func:`pysages.methods.core.run` in one process, or over MPI by passing a communicator through
the ``comm`` argument. The generic machinery that couples and advances the replicas is described
in :doc:`module-pysages-replicas`.

When using the JAX MD backend the step must not be compiled, as VESPER keeps its step counter on
the host: call ``pysages.run(method, ..., jit_compile=False)``, which also applies to ladders.

.. rubric:: Free-energy readout

The learned network estimates the free energy. Evaluate it with
:func:`pysages.methods.vesper.free_energy`. For a fixed network and conservative bias,
:func:`pysages.methods.vesper.level_reduced_energies` evaluates each level's reduced
bias on every configuration. For the uncapped bias this is
:math:`-(1 - \alpha_k) G / kT`. Use these values with MBAR
(:func:`pysages.replicas.mbar` and :func:`pysages.replicas.pool`) to reweight
equilibrated samples from fixed-bias replicas to the unbiased ensemble.

An adaptive training trajectory generally samples a changing bias. Evaluating its
frames with the final network does not supply their sampling energies. With the
smooth cap, each sampled state also needs the reference
:math:`G_{\mathrm{ref}}` used with that network.

.. rubric:: Details

.. automodule:: pysages.methods.vesper
    :synopsis: Classes for the VESPER advanced sampling method.
    :members:
    :exclude-members: run, analyze
