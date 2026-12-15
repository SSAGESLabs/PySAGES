# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
VESPER: enhanced sampling with a neural bias trained against auxiliary walkers.

The method runs one or several replicas. A single replica compiles the whole epoch, including the
network fit, into the update that is called after every simulation step. A ladder of replicas
runs one sampling context per replica and fits one shared network on the pooled data at the end of
each epoch, with optional replica exchange.
"""

from __future__ import annotations

import warnings
from typing import Callable, Optional, Sequence, Union

import jax
import numpy
from jax import numpy as np
from jax import random

from pysages.backends.core import BIND_OPTIONS
from pysages.colvars.angles import DihedralAngle
from pysages.colvars.core import build as _build_cvs
from pysages.grids import build_grid, get_info
from pysages.methods.core import (
    NNSamplingMethod,
    ReplicaResult,
    Result,
    _run_replica,
    get_method,
)
from pysages.methods.restraints import canonicalize
from pysages.methods.utils import SerialExecutor, numpyfy_vals
from pysages.ml.utils import pack, unpack
from pysages.typing import Callable as CallableType
from pysages.typing import Optional as OptionalType
from pysages.typing import Union as UnionType
from pysages.utils import dispatch

from .config import MODELS, SNIS, AuxiliaryWalkers, Exchange, Training, WalkerIndependence
from .coupling import run_ladder
from .kernels import (
    build_epoch_kernel,
    build_fused_single_kernel,
    build_host_update,
    build_replica_step_kernel,
)
from .layout import derive_minibatch_layout
from .models import build_model
from .objectives import build_loss
from .optimizers import build_optimizer
from .replicas import VESPERReplica, _cast_walkers, _final_value
from .state import (
    NNData,
    StepState,
    TrainState,
    VesperState,
    empty_history_arrays,
    mala_acceptance_rate,
    reset_epoch_buffers,
    unflatten_snis_diagnostics,
)
from .training import make_epoch_stats


def _resolve_training_count(fraction, n_walkers):
    """Number of walkers per stored configuration used for training, and its exact fraction."""
    n_walkers = int(n_walkers)
    value = float(fraction)
    retained = n_walkers if value >= 1.0 else max(1, int(numpy.floor(value * n_walkers)))
    retained = min(max(retained, 1), n_walkers)
    return float(retained) / float(n_walkers), retained


def _resolve_gain_mode(periodic_embedding, periodic_axes):
    """Chooses how the periodic features of the network are scaled against the others."""
    if not periodic_embedding or periodic_axes is None:
        return "none"
    mask = tuple(bool(x) for x in periodic_axes)
    if all(mask) or not any(mask):
        return "none"
    return "match_median_nonperiodic"


def _resolve_cv_periods(periodic_axes, grid, n_cvs):
    """Lists the ``(lower, upper)`` period of each CV, or ``None`` if it is not periodic."""
    if periodic_axes is None:
        return [None] * n_cvs
    return [
        (float(grid.lower[i]), float(grid.upper[i])) if is_periodic else None
        for i, is_periodic in enumerate(periodic_axes)
    ]


def _snis_value(pair):
    """Maps a pair of SNIS thresholds to floats, with ``-1`` standing for a disabled criterion."""
    if pair is None:
        return -1.0, -1.0
    return tuple(-1.0 if value is None else float(value) for value in pair)


def _restraints_inactive_on_cvs(restraints, cvs):
    """``True`` when harmonic CV restraints vanish identically on the CVs' codomain."""
    if restraints is None:
        return True
    lo, hi, kl, ku = restraints
    lo_arr = numpy.asarray(lo, dtype=float)
    hi_arr = numpy.asarray(hi, dtype=float)
    kl_arr = numpy.asarray(kl, dtype=float)
    ku_arr = numpy.asarray(ku, dtype=float)
    if numpy.all(kl_arr == 0.0) and numpy.all(ku_arr == 0.0):
        return True
    if len(cvs) != len(lo_arr):
        return False
    pi_margin = numpy.pi + 1e-5
    for i, cv in enumerate(cvs):
        low_ok = kl_arr[i] == 0.0 or (isinstance(cv, DihedralAngle) and lo_arr[i] < -pi_margin)
        high_ok = ku_arr[i] == 0.0 or (isinstance(cv, DihedralAngle) and hi_arr[i] > pi_margin)
        if not (low_ok and high_ok):
            return False
    return True


class VESPER(NNSamplingMethod):
    """
    VESPER sampling method.

    The bias is the output of a neural network, scaled by ``kT``. It is trained at the end of every
    epoch to separate the configurations of the simulated system from those of the auxiliary
    walkers, which follow the dynamics biased by the fraction ``alpha`` of the network.

    A single alpha runs one replica. Several alphas run a ladder of replicas that share the
    network; see ``Exchange`` for swaps between the replicas. A ladder is run in one process, or
    over MPI by passing a communicator to ``run``.

    Parameters
    ----------

    cvs: Union[List, Tuple]
        Collective variables of the bias.

    grid: Grid
        Region of collective-variable space on which the network is scaled; for periodic axes it
        gives the period.

    topology: Tuple[int, ...]
        Sizes of the hidden layers of the network.

    kT: float
        Thermal energy of the simulation, in the energy units of the engine.

    alphas: Sequence[float]
        Fraction of the network applied to the auxiliary walkers, one value per replica.

    steps_per_epoch: int
        Number of simulation steps between two fits of the network.

    epochs: int
        Number of epochs of a run.

    walkers: AuxiliaryWalkers
        Settings of the auxiliary walkers.

    training: Training = Training()
        Settings of the network fit.

    snis: Optional[SNIS] = None
        Importance-sampling reuse of the data across the optimizer steps of a fit. ``None``
        turns it off, and each fit draws minibatches without reuse.

    exchange: Optional[Exchange] = None
        Replica exchange. ``None`` turns it off.

    restraints: Optional[CVRestraints] = None
        Harmonic walls on the collective variables of the simulated system.

    warmup_steps: int = 0
        Number of initial steps during which the simulated system feels no bias force.

    force_clip_kT: Optional[float] = None
        Largest norm of the bias force on a collective-variable configuration, in units of ``kT``
        per unit of the collective variables. ``None`` (the default) applies no clip. Otherwise
        the force on the simulated system and the force on each auxiliary walker are rescaled to
        this norm wherever they exceed it. The rescaled field is not the gradient of any
        potential where the clip is active, so the applied bias is not conservative there and
        does not conserve the ensemble that the unclipped potential defines (see
        :attr:`conservative_bias`; a ``UserWarning`` is emitted when the clip is set). Values
        of the published runs: no clip for alanine dipeptide, 50 for the tetrapeptide (three and
        six collective variables), 10 for chignolin. The clip does not enter the training.

    bias_cap_kT: Optional[float] = None
        Conservative alternative to the force clip, off by default and exclusive with
        ``force_clip_kT``. With cap ``c`` (in ``kT``) the energy applied to the simulated system
        and driving the auxiliary walkers is ``c * tanh((G - G_ref) / c)`` instead of ``G``,
        where ``G`` is the network output in units of ``kT``, and the forces are the exact
        gradient of that energy; they are the forces of the network multiplied by
        ``1 / cosh((G - G_ref) / c) ** 2``, so large forces are damped smoothly where ``G`` is
        far from ``G_ref``, and the bias stays conservative. The fit is unchanged: it trains
        ``G``. The objective is invariant under a constant shift of ``G``, so a cap on ``G``
        itself would depend on that arbitrary constant. ``G_ref`` is therefore a scalar kept in
        the training state that changes only with the parameters: at the start it is ``G`` at
        the initial value of the collective variables of the simulated system, and at the end of
        each epoch it is the mean of ``G`` of the new parameters over the physical-walker rows
        of that epoch's fit. In a ladder the network is shared, so there is one ``G_ref`` for all
        replicas: the mean of ``G`` over the physical-walker rows of all replicas (at the start,
        over the initial values of the collective variables of all replicas), and every replica
        holds the same value. The exchange then uses the capped energy, which needs
        ``Exchange(acceptance="current")`` (the default); ``"logged"`` raises a ``ValueError``.

    force_clip_target: str = "both"
        Rows the force clip acts on: ``"both"``, ``"md"`` (the simulated system only) or
        ``"walkers"`` (the auxiliary walkers only).

    walker_metropolis: bool = False
        Accepts or rejects each Euler-Langevin step of the auxiliary walkers with the
        Metropolis-Hastings ratio for ``exp(-alpha * E / kT)``, ``E`` the deployed energy.

    walker_independence: Optional[WalkerIndependence] = None
        An independence Metropolis-Hastings move of every auxiliary walker once per epoch, after
        the fit, with a proposal built from the physical rows of that replica's epoch (see
        :class:`WalkerIndependence`; a mapping of its fields is accepted). Needs a ladder (more
        than one alpha). The accepted fraction of each replica and epoch is kept in
        ``walker_independence_acceptance``. ``None`` (the default) turns it off.

    periodic_axes: Optional[Sequence[bool]] = None
        Which collective variables are periodic, with periods taken from ``grid``. ``None`` means
        that none is.

    model: str = "siren"
        Architecture of the network: ``"siren"``, ``"siren_mlp"`` or ``"mlp"``.

    siren_omega_0: float = 16.0
        Frequency of the first layer of the sinusoidal networks.

    periodic_embedding: bool = True
        Encodes the periodic collective variables as sines and cosines.

    params: Optional[JaxArray] = None
        Initial flat parameters of the network. By default they are drawn from ``seed``.

    seed: int = 0
        Seed of the network initialization and of the random numbers of the method.

    output_freq: int = 1
        Epochs between the histories that are kept for ``analyze``.

    external_force: Optional[Callable] = None
        Function ``(positions, ids) -> (force, extra)`` whose force is subtracted from the bias
        applied to the simulation.

    replica_workers: Optional[int] = None
        Number of threads that advance the replicas held by this process. ``None`` uses one
        thread per replica and ``1`` advances them one after the other.
    """

    snapshot_flags = {"positions", "indices"}

    def __init__(
        self,
        cvs,
        grid,
        topology,
        kT: float,
        alphas: Sequence[float],
        steps_per_epoch: int,
        epochs: int,
        *,
        walkers: AuxiliaryWalkers,
        training: Training = Training(),
        snis: Optional[SNIS] = None,
        exchange: Optional[Exchange] = None,
        restraints=None,
        warmup_steps: int = 0,
        force_clip_kT: Optional[float] = None,
        bias_cap_kT: Optional[float] = None,
        force_clip_target: str = "both",
        walker_metropolis: bool = False,
        walker_independence: Optional[WalkerIndependence] = None,
        periodic_axes: Optional[Sequence[bool]] = None,
        model: str = "siren",
        siren_omega_0: float = 16.0,
        periodic_embedding: bool = True,
        params=None,
        seed: int = 0,
        output_freq: int = 1,
        external_force: Optional[Callable] = None,
        replica_workers: Optional[int] = None,
    ):
        super().__init__(cvs, grid, topology)
        self._validate(
            alphas,
            steps_per_epoch,
            epochs,
            walkers,
            training,
            exchange,
            periodic_axes,
            model,
            force_clip_kT,
            bias_cap_kT,
        )
        self.walkers = walkers
        self.training = training
        self.snis = snis
        self.exchange = exchange

        self.replicas = len(alphas)
        self.alphas = [float(a) for a in alphas]
        self.dims = len(cvs)
        self.kT = float(kT)
        self.epochs = int(epochs)
        self.steps_per_epoch = int(steps_per_epoch)
        self.n_walkers_si = int(walkers.n)
        self.seed = int(seed)
        self.key = random.PRNGKey(self.seed)
        self.output_freq = int(output_freq)
        self.xi_restraints = canonicalize(restraints, cvs)
        self.si_restraints = canonicalize(walkers.restraints, cvs)
        self.external_force = external_force
        self.periodic_axes = periodic_axes
        self.force_clip_kT = force_clip_kT
        self.bias_cap_kT = None if bias_cap_kT is None else float(bias_cap_kT)
        self.force_clip_target = str(force_clip_target)
        self.walker_metropolis = bool(walker_metropolis)
        self.walker_independence = WalkerIndependence.of(walker_independence)
        if self.walker_independence is not None and len(alphas) < 2:
            raise ValueError("walker_independence needs a ladder (more than one alpha)")
        if self._clip_active:
            warnings.warn(
                "force_clip_kT is set: the bias force is not conservative where the clip is "
                "active. Use bias_cap_kT for a conservative bound.",
                UserWarning,
                stacklevel=2,
            )
        self.use_periodic_embedding = bool(periodic_embedding)
        self.siren_omega_0 = float(siren_omega_0)
        self.replica_workers = replica_workers
        self.periodic_input_gain_mode = _resolve_gain_mode(periodic_embedding, periodic_axes)

        # Parameter averaging across epochs
        self.averaging_count = 0

        # Replica exchange
        self.re = exchange is not None
        self.re_interval = exchange.interval if self.re else 1
        self.re_exclude_replicas = frozenset(exchange.exclude) if self.re else frozenset()
        self.aux_swaps = exchange.aux_swaps if self.re else "block"
        self.re_acceptance = exchange.acceptance if self.re else "current"
        self.re_warmup_steps = int(exchange.warmup_steps) if self.re else 0

        # Self-normalized importance sampling
        self._snis_active = snis is not None
        self.soft_step_scaling = bool(snis.soft_step_scaling) if snis else False
        self.snis_center_log_weights = bool(snis.center_log_weights) if snis else False
        self.snis_max_backtracks = int(snis.max_backtracks) if snis else 0
        self.snis_delta_x, self.snis_delta_s = _snis_value(snis.delta if snis else None)
        self.snis_delta_x_hard, self.snis_delta_s_hard = _snis_value(
            snis.delta_hard if snis else None
        )
        self.snis_ess_threshold_x, self.snis_ess_threshold_s = _snis_value(
            snis.ess_threshold if snis else None
        )
        self.snis_logw_quantile_x, self.snis_logw_quantile_s = (
            (float(q) for q in snis.quantile) if snis else (0.95, 0.95)
        )

        self.si_training_samples, self._si_training_count = _resolve_training_count(
            walkers.training_fraction, self.n_walkers_si
        )
        self.gamma_si_list = self._per_replica(walkers.friction)
        self.dt_si_list = self._per_replica(walkers.timestep)
        self.walker_dtype = walkers.dtype
        self._has_physical_bias = self._replica_has_physical_bias(self.alphas[0])

        # Loss, optimizer, averaging and buffer layout
        self._apply_training(training)
        self.optimizer_global_step = 0
        self.optimizer_state = None

        # Network
        self.cv_periods = _resolve_cv_periods(periodic_axes, grid, self.dims)
        self._model_name = model
        self.model = build_model(
            model,
            self.dims,
            grid,
            topology,
            self.cv_periods,
            self.seed,
            self.siren_omega_0,
            self.use_periodic_embedding,
            self.periodic_input_gain_mode,
        )
        self.initial_params, self.layout = unpack(self.model.parameters)
        if params is not None:
            self.model.parameters = pack(params, self.layout)
            self.initial_params, _ = unpack(self.model.parameters)

        # Warmup
        self.xi_warmup_steps = int(warmup_steps)
        self.si_warmup_steps = int(walkers.warmup_steps)

        self.execution_mode = "single" if self.replicas == 1 else "multi"
        self.loss_history = []
        self.xi_history = []
        self.si_history = []
        self.params_history = []
        self.last_checkpoint_epoch_stats = []
        self.walker_independence_acceptance = []
        self._global_epoch_offset = 0
        self._replicas_timestep = 0
        self._replicas_exchange_state = None
        self._mpi_rank = None
        self._mpi_world_size = None

        self.kernels = self._build_kernel_bundle()
        self.submethods = self._build_private_replica_methods()

    def _apply_training(self, training: Training):
        """Sets everything that follows from the ``Training`` settings."""
        self.training = training
        self.ema_decay = float(training.ema_decay)
        self.ema_epoch = int(training.ema_epoch)
        self.averaging_mode = training.averaging
        self.averaging_start_epoch = int(training.averaging_start_epoch)
        self.cautious_mask = bool(training.cautious_mask)
        self.replica_loss_weights = (
            [1.0] * self.replicas
            if training.replica_loss_weights is None
            else list(training.replica_loss_weights)
        )
        periodic_mask = (
            tuple(bool(x) for x in self.periodic_axes)
            if self.periodic_axes is not None
            else (False,) * self.dims
        )
        loss = build_loss(
            self.kT,
            periodic_mask,
            training.mean_grad_weights,
            training.ism_weights,
            training.sobolev_weights,
        )
        self.learning_rate = training.learning_rate
        self.l2_reg = float(training.l2_reg)
        self.optimizer = build_optimizer(
            training.optimizer,
            loss,
            training.learning_rate,
            training.l2_reg,
            training.max_iters,
            training.grad_clip_norm,
            training.lr_decay_t0,
            training.lr_decay_power,
        )
        self.optimizer_damp_lambda = float(training.damp_lambda)
        walkers = self.walkers
        self._minibatch_layout = derive_minibatch_layout(
            steps_per_epoch=self.steps_per_epoch,
            xi_period=training.log_period,
            aux_period=self.steps_per_epoch if walkers.log_period is None else walkers.log_period,
            offset=training.log_offset,
            max_iters=training.max_iters,
            n_walkers=self.n_walkers_si,
            training_fraction=self.si_training_samples,
            n_replicas=max(self.replicas, 1),
        )
        layout = self._minibatch_layout
        self.hist_periods_xi = int(layout["hist_periods_xi"])
        self.hist_periods_si = int(layout["hist_periods_si"])
        self.hist_offsets = int(layout["hist_offsets"])
        self._resolved_xi_batch_size = int(layout["xi_batch_size"])
        self._resolved_si_batch_size = int(layout["si_batch_size"])

    def with_training(self, training: Training, epochs: Optional[int] = None) -> "VESPER":
        """
        A copy of this method with other ``Training`` settings that continues its run.

        ``epochs`` sets the number of epochs of the next run (by default that of this method).

        Everything the run has accumulated is carried over: the network parameters, the
        optimizer state and its global step, the averaging count, the random key, the position
        in the ladder and its exchange state, and the recorded histories. All other options are
        those of this method. Run it with the states and snapshots of the previous result, which
        :func:`continue_run` packs into a ``Result``. A run continued with the same settings
        is identical to an uninterrupted one.

        Settings that change the shape of the run state cannot change: ``log_period`` and
        ``log_offset`` (sizes of the epoch buffers), and ``optimizer`` and ``grad_clip_norm``
        when they change the structure of the optimizer state. A ``ValueError`` is raised then.
        This method is not modified.
        """
        epochs = self.epochs if epochs is None else epochs
        self._validate(
            self.alphas,
            self.steps_per_epoch,
            epochs,
            self.walkers,
            training,
            self.exchange,
            self.periodic_axes,
            self._model_name,
            self.force_clip_kT,
            self.bias_cap_kT,
        )
        state = self.__getstate__()
        for name in _RUN_HISTORIES:
            state[name] = list(state[name])
        if "walker_independence_acceptance" in state:
            state["walker_independence_acceptance"] = list(state["walker_independence_acceptance"])
        method = VESPER.__new__(VESPER)
        state["epochs"] = int(epochs)
        method._restore(state, training)
        return method

    @staticmethod
    def _validate(
        alphas,
        steps_per_epoch,
        epochs,
        walkers,
        training,
        exchange,
        periodic_axes,
        model,
        force_clip_kT=None,
        bias_cap_kT=None,
    ):
        n = len(alphas)
        if n == 0:
            raise ValueError("alphas must contain at least one value")
        if not all(0.0 <= a <= 1.0 for a in alphas):
            raise ValueError(f"alphas must lie in [0, 1], got {list(alphas)!r}")
        for name, value in (("steps_per_epoch", steps_per_epoch), ("epochs", epochs)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not isinstance(walkers, AuxiliaryWalkers):
            raise TypeError("walkers must be an AuxiliaryWalkers instance")
        if not isinstance(training, Training):
            raise TypeError("training must be a Training instance")
        for name, value in (("friction", walkers.friction), ("timestep", walkers.timestep)):
            if isinstance(value, (list, tuple)) and len(value) != n:
                raise ValueError(f"walkers.{name} needs one value per replica ({n})")
        weights = training.replica_loss_weights
        if weights is not None and len(weights) != n:
            raise ValueError(f"training.replica_loss_weights needs one value per replica ({n})")
        if exchange is not None:
            if not isinstance(exchange, Exchange):
                raise TypeError("exchange must be an Exchange instance")
            if any(not 0 <= r < n for r in exchange.exclude):
                raise ValueError(f"exchange.exclude must index the {n} replicas")
        if force_clip_kT is not None and bias_cap_kT is not None:
            raise ValueError("force_clip_kT and bias_cap_kT are mutually exclusive")
        if bias_cap_kT is not None and not bias_cap_kT > 0:
            raise ValueError("bias_cap_kT must be positive")
        if bias_cap_kT is not None and n > 1 and exchange is not None:
            if exchange.acceptance == "logged":
                raise ValueError(
                    'bias_cap_kT with several replicas needs Exchange(acceptance="current"): the '
                    "logged energies are those of the uncapped network, but the replicas run with "
                    "the capped energy"
                )
        if model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {model!r}")
        if periodic_axes is not None and len(periodic_axes) == 0:
            raise ValueError("periodic_axes must not be empty")

    @property
    def _clip_active(self) -> bool:
        return self.force_clip_kT is not None and self.force_clip_kT > 0

    @property
    def conservative_bias(self) -> bool:
        """``False`` when the force clip is set: the clipped force is not a gradient there."""
        return not self._clip_active

    @property
    def exchange_state(self):
        """
        State of the replica exchange after a ladder run, or ``None``. Its ``attempted`` and
        ``accepted`` hold the exchanges of each pair of neighbors, and ``labels`` which trajectory
        sits at each level (see :class:`pysages.replicas.exchange.ExchangeState`).
        """
        return self._replicas_exchange_state

    def _per_replica(self, value):
        return list(value) if isinstance(value, (list, tuple)) else [value] * self.replicas

    def _external_force_fn(self):
        if self.external_force is None:
            return None
        return jax.jit(lambda pos, ids: self.external_force(pos, ids))

    def _replica_has_physical_bias(self, alpha: float) -> bool:
        if float(alpha) != 1.0 or self.external_force is not None:
            return True
        return not _restraints_inactive_on_cvs(self.xi_restraints, self.cvs)

    def _build_kernel_bundle(self):
        if self.execution_mode == "single":
            single_step_kernel = build_replica_step_kernel(
                self.model.apply,
                alpha=float(self.alphas[0]),
                kT=self.kT,
                dims=self.dims,
                gamma_si=float(self.gamma_si_list[0]),
                dt_si=float(self.dt_si_list[0]),
                xi_warmup_steps=self.xi_warmup_steps,
                si_warmup_steps=self.si_warmup_steps,
                periodic_axes=(
                    self.periodic_axes
                    if self.periodic_axes is not None
                    else tuple([False] * self.dims)
                ),
                cv_periods=self.cv_periods,
                grid_lower=self.grid.lower,
                grid_upper=self.grid.upper,
                xi_restraints=self.xi_restraints,
                si_restraints=self.si_restraints,
                force_clip_kT=self.force_clip_kT,
                bias_cap_kT=self.bias_cap_kT,
                force_clip_target=getattr(self, "force_clip_target", "both"),
                walker_metropolis=getattr(self, "walker_metropolis", False),
                walker_dtype=getattr(self, "walker_dtype", None),
                has_physical_bias=getattr(self, "_has_physical_bias", True),
                hist_periods_xi=self.hist_periods_xi,
                hist_periods_si=self.hist_periods_si,
                hist_offsets=self.hist_offsets,
                external_force_fn=self._external_force_fn(),
            )
            kernel = build_fused_single_kernel(self)
            if self.optimizer_state is None:
                self.optimizer_state = kernel["init_opt"](self.initial_params)
            return {"single_step": single_step_kernel, "single": kernel}

        epoch_kernel = build_epoch_kernel(self)
        if self.optimizer_state is None and epoch_kernel["fit_init_opt"] is not None:
            self.optimizer_state = epoch_kernel["fit_init_opt"](self.initial_params)
        return {"epoch": epoch_kernel}

    def _build_private_replica_methods(self):
        if self.execution_mode == "single":
            return []
        replica_keys = random.split(self.key, self.replicas)
        return [
            VESPERReplica(
                self,
                replica_id=i,
                alpha=self.alphas[i],
                gamma_si=self.gamma_si_list[i],
                dt_si=self.dt_si_list[i],
                key=replica_keys[i],
            )
            for i in range(self.replicas)
        ]

    def build(self, snapshot, helpers, initial_state: Optional[VesperState] = None):
        if self.execution_mode != "single":
            raise RuntimeError("VESPER.build is only used directly for a single replica")
        return build_single_bindings(
            self, self.kernels["single"], snapshot, helpers, initial_state=initial_state
        )

    def __getstate__(self):
        # The grid is a dynamically created parametric class and the network holds closures that
        # refer to it, neither of which can be rebuilt by unpickling. They are stored as their
        # arguments and rebuilt, as the base class does for the grid.
        state = self.__dict__.copy()
        state.pop("kernels", None)
        state.pop("submethods", None)
        state["grid"] = get_info(state["grid"])
        state["model"] = state["model"].parameters
        return state

    def __setstate__(self, state):
        self._restore(state)

    def _restore(self, state, training: Optional[Training] = None):
        state = dict(state)
        parameters = state.pop("model")
        state["grid"] = build_grid(*state["grid"])
        self.__dict__.update(state)
        if training is not None:
            buffers = ("n_xi_rows_per_replica", "n_si_snapshots")
            previous = {k: self._minibatch_layout[k] for k in buffers}
            self._apply_training(training)
            if previous != {k: self._minibatch_layout[k] for k in buffers}:
                raise ValueError(
                    "The new training settings change the sizes of the epoch buffers "
                    "(log_period or log_offset); a run cannot continue with them"
                )
        self.model = build_model(
            self._model_name,
            self.dims,
            self.grid,
            self.topology,
            self.cv_periods,
            self.seed,
            self.siren_omega_0,
            self.use_periodic_embedding,
            self.periodic_input_gain_mode,
        )
        if not hasattr(self, "walker_dtype"):
            self.walker_dtype = None
        self._has_physical_bias = self._replica_has_physical_bias(self.alphas[0])
        self.model.parameters = parameters
        self.kernels = self._build_kernel_bundle()
        self.submethods = self._build_private_replica_methods()
        if training is not None:
            self._check_optimizer_state()

    def _check_optimizer_state(self):
        if self.optimizer_state is None:
            return
        if self.execution_mode == "single":
            init = self.kernels["single"]["init_opt"]
        else:
            init = self.kernels["epoch"]["fit_init_opt"]
        if init is None:
            return
        fresh = jax.eval_shape(init, self.initial_params)
        carried = jax.tree_util.tree_map(
            lambda x: jax.ShapeDtypeStruct(np.shape(x), np.result_type(x)), self.optimizer_state
        )
        if jax.tree_util.tree_structure(fresh) != jax.tree_util.tree_structure(carried) or any(
            a.shape != b.shape
            for a, b in zip(jax.tree_util.tree_leaves(fresh), jax.tree_util.tree_leaves(carried))
        ):
            raise ValueError(
                "The new training settings change the structure of the optimizer state "
                "(optimizer or grad_clip_norm); a run cannot continue with them"
            )


#: Histories of a run kept by the method (lists, copied by ``VESPER.with_training``).
_RUN_HISTORIES = (
    "loss_history",
    "xi_history",
    "si_history",
    "params_history",
    "last_checkpoint_epoch_stats",
)


def continue_run(result: Result, training: Training, epochs: Optional[int] = None) -> Result:
    """
    Continues a VESPER run with other ``Training`` settings.

    Returns a ``Result`` that holds ``result.method.with_training(training, epochs)`` (see
    :meth:`VESPER.with_training`) together with the states, callbacks and snapshots of
    ``result``. Pass it to ``pysages.run`` to run the next ``epochs`` epochs (by default as many
    as the previous run) from where ``result`` ended, for example with a lower learning rate,
    fewer optimizer steps per epoch or parameter averaging turned on::

        result = pysages.run(method, generate_context, 0)
        training = dataclasses.replace(method.training, learning_rate=1e-5, ema_decay=0.99)
        result = pysages.run(continue_run(result, training), generate_context, 0)
    """
    method = result.method
    if not isinstance(method, VESPER):
        raise TypeError("continue_run needs the Result of a VESPER run")
    return Result(
        method.with_training(training, epochs), result.states, result.callbacks, result.snapshots
    )


def _sync_method_from_single_state(method: VESPER, state: VesperState):
    """Copies the trained network, optimizer and histories of a single replica to ``method``."""
    method.model.parameters = state.nn_packed
    method.initial_params = state.nn.params
    method.optimizer_state = state.opt_state
    method.optimizer_global_step = int(numpy.asarray(state.optimizer_global_step))
    loss_hist = numpy.asarray(state.loss_history, dtype=numpy.float32)
    fit_steps_hist = numpy.asarray(state.fit_steps_history, dtype=numpy.int32)
    snis_hist = numpy.asarray(state.snis_diagnostics_history, dtype=numpy.float32)
    valid = numpy.logical_not(numpy.isnan(loss_hist))
    n_valid = int(valid.sum())
    method.loss_history = [float(x) for x in loss_hist[valid]]
    has_snis = (
        snis_hist.ndim == 2
        and snis_hist.shape[0] > 0
        and not numpy.all(numpy.isnan(snis_hist[:n_valid]))
    )
    # A resumed run starts a fresh history buffer, so ``state.ncalls`` counts only the steps of
    # the current segment; the earlier ones are tracked by ``_global_epoch_offset``.
    total_ncalls = int(numpy.asarray(state.ncalls))
    spe = int(getattr(method, "steps_per_epoch", 1)) or 1
    total_epochs_completed = total_ncalls // spe
    checkpoint_epoch_offset = int(getattr(method, "_global_epoch_offset", 0) or 0)
    epoch_global_start = checkpoint_epoch_offset + total_epochs_completed - n_valid
    stats = []
    for i in range(n_valid):
        snis_diag = None
        if has_snis and not numpy.all(numpy.isnan(snis_hist[i])):
            snis_diag = unflatten_snis_diagnostics(snis_hist[i])
        stats.append(
            make_epoch_stats(
                method,
                i,
                epoch_global_start + i,
                loss_hist[i],
                fit_steps_hist[i],
                0,
                0,
                snis_diagnostics=snis_diag,
            )
        )
    if stats and (rate := mala_acceptance_rate(state.mala_acceptance)) is not None:
        stats[-1]["walker_mala_accept"] = [rate]
    method.last_checkpoint_epoch_stats = stats


def _initial_g_ref(method, nn_packed, xi):
    """Reference of the bias cap at the start: the network output at the physical walker."""
    if method.bias_cap_kT is None:
        return None
    g = np.mean(method.model.apply(nn_packed, np.reshape(xi, (1, -1))))
    return np.asarray(g, dtype=np.float32)


def build_single_bindings(
    method, single_kernel, snapshot, helpers, *, initial_state: Optional[VesperState] = None
):
    """Returns ``(snapshot, initialize, update)`` for a single replica."""
    if getattr(method, "walker_metropolis", False):
        cv = None
        cv_eval = _build_cvs(*method.cvs, differentiate=False)
    else:
        cv = _build_cvs(*method.cvs, differentiate=True)
        cv_eval = None
    step_kernel = method.kernels["single_step"]
    epoch_fn = single_kernel["epoch_fn"]
    init_opt = single_kernel["init_opt"]
    natoms = np.size(snapshot.positions, 0)
    walker_dtype = getattr(method, "walker_dtype", None)

    def initialize():
        if initial_state is not None:
            restored = initial_state.with_(ncalls=int(numpy.asarray(initial_state.ncalls)))
            if method.bias_cap_kT is not None and restored.g_ref is None:
                restored = restored.with_(
                    g_ref=_initial_g_ref(method, restored.nn_packed, restored.xi)
                )
            si = _cast_walkers(restored.si, walker_dtype)
            return restored if si is restored.si else restored.with_(si=si)
        xi = (
            cv_eval(helpers.query(snapshot))
            if cv_eval is not None
            else cv(helpers.query(snapshot))[0]
        )
        bias = np.zeros((natoms, helpers.dimensionality()))
        si = _cast_walkers(np.tile(xi.reshape(1, -1), (method.n_walkers_si, 1)), walker_dtype)
        key_main = random.PRNGKey(method.seed)
        xi_key, si_key = random.split(key_main, 2)
        current_params, _ = unpack(method.model.parameters)
        nn = NNData(
            current_params,
            np.asarray(0.0, dtype=np.float32),
            np.asarray(method.kT, dtype=np.float32),
        )
        nn_packed = pack(current_params, method.layout)
        opt_state = method.optimizer_state
        if opt_state is None:
            opt_state = init_opt(current_params)
        g_ref = _initial_g_ref(method, nn_packed, xi)
        loss_history, fit_steps_history, snis_diag_history = empty_history_arrays(method.epochs)
        return VesperState(
            StepState(
                xi=xi,
                bias=bias,
                si=si,
                xi_key=xi_key,
                si_key=si_key,
                xi_epoch_rows=np.zeros(
                    (int(method._minibatch_layout["n_xi_rows_per_replica"]), method.dims),
                    dtype=np.float32,
                ),
                xi_write_idx=np.asarray(0, dtype=np.int32),
            ),
            TrainState(
                nn=nn,
                nn_packed=nn_packed,
                opt_state=opt_state,
                optimizer_global_step=np.asarray(method.optimizer_global_step, dtype=np.int32),
                si_epoch_rows=np.zeros(
                    (
                        int(method._minibatch_layout["n_si_snapshots"]),
                        method.n_walkers_si,
                        method.dims,
                    ),
                    dtype=np.float32,
                ),
                si_write_idx=np.asarray(0, dtype=np.int32),
                loss_history=loss_history,
                fit_steps_history=fit_steps_history,
                snis_diagnostics_history=snis_diag_history,
                g_ref=g_ref,
            ),
            0,
        )

    update = build_host_update(
        step_kernel,
        cv,
        helpers,
        natoms,
        epoch_fn=epoch_fn,
        steps_per_epoch=int(method.steps_per_epoch),
        cv_eval=cv_eval,
    )
    return snapshot, initialize, update


def _run_single_fused(
    method_or_result: Union[VESPER, Result[VESPER]],
    context_generator: Callable,
    epochs: int,
    steps_per_epoch: int,
    context_args: dict,
    post_run_action: Optional[Callable],
    **backend_kwargs,
):
    method = get_method(method_or_result)
    total_steps = int(epochs) * int(steps_per_epoch)
    if isinstance(method_or_result, Result):
        prev_state = _final_value(method_or_result.states[0])
        prev_snapshot = method_or_result.snapshots[0]
        # Reset per-checkpoint history arrays and dense epoch slabs so resumed
        # checkpoints record only fresh within-checkpoint training statistics.
        prev_state = reset_epoch_buffers(
            prev_state,
            prev_state.nn,
            prev_state.nn_packed,
            prev_state.opt_state,
            prev_state.optimizer_global_step,
        )
        loss_h, fit_h, snis_h = empty_history_arrays(int(epochs))
        prev_state = prev_state.with_(
            loss_history=loss_h,
            fit_steps_history=fit_h,
            snis_diagnostics_history=snis_h,
            mala_acceptance=None,
        )
        replica_input = ReplicaResult(
            method,
            prev_state,
            None,
            _final_value(prev_snapshot),
        )
    else:
        replica_input = method

    if isinstance(replica_input, ReplicaResult):
        replica_result = _run_replica(
            replica_input,
            context_generator,
            total_steps,
            context_args,
            post_run_action,
            **backend_kwargs,
        )
    else:
        replica_result = _run_replica(
            replica_input,
            context_generator,
            total_steps,
            context_args,
            None,
            post_run_action,
            **backend_kwargs,
        )
    final_state = replica_result.states
    _sync_method_from_single_state(method, final_state)
    return Result(method, [final_state], None, [replica_result.snapshots])


def _run_dispatch(
    method_or_result,
    context_generator,
    context_args,
    post_run_action,
    comm,
    backend_kwargs,
):
    method = get_method(method_or_result)
    epochs = int(method.epochs)
    steps_per_epoch = int(method.steps_per_epoch)
    if method.execution_mode == "single":
        if comm is not None:
            raise ValueError("A communicator can only be used with more than one replica")
        return _run_single_fused(
            method_or_result,
            context_generator,
            epochs,
            steps_per_epoch,
            context_args,
            post_run_action,
            **backend_kwargs,
        )
    unknown = sorted(set(backend_kwargs) - set(BIND_OPTIONS))
    if unknown:
        raise TypeError(f"Unexpected keyword arguments for a multi-replica run: {unknown}")
    return run_ladder(method_or_result, context_generator, context_args, comm, **backend_kwargs)


@dispatch
def run(
    method_or_result: VESPER,
    context_generator: CallableType,
    timesteps: UnionType[int, float],
    context_args: dict = {},
    post_run_action: OptionalType[CallableType] = None,
    executor=SerialExecutor(),
    executor_shutdown: bool = True,
    *,
    comm=None,
    **backend_kwargs,
):
    """
    Runs VESPER for ``method.epochs`` epochs of ``method.steps_per_epoch`` steps.

    ``timesteps`` and ``executor`` are accepted for compatibility with the other methods and are
    ignored; the length of the run is set by the method.

    Parameters
    ----------

    context_generator: Callable
        Function that sets up the simulation context of a replica.

    context_args: dict = {}
        Arguments of ``context_generator``. Replica ``i`` of a ladder gets ``replica_num=i``.

    post_run_action: Optional[Callable] = None
        Called after a single-replica run.

    comm: Optional[mpi4py.MPI.Comm] = None
        Distributes the replicas of a ladder over the ranks of this communicator. Every rank
        returns the result. Without it, all replicas run in this process.

    **backend_kwargs
        Options of the backend, for example ``jit_compile=False`` for JAX MD (VESPER cannot run
        in a compiled step). The binding options are applied when each replica is bound to its
        simulation context; other keywords are rejected for a ladder.
    """
    return _run_dispatch(
        method_or_result,
        context_generator,
        context_args,
        post_run_action,
        comm,
        backend_kwargs,
    )


@dispatch
def run(  # noqa: F811 # pylint: disable=C0116,E0102
    method_or_result: Result[VESPER],
    context_generator: CallableType,
    timesteps: UnionType[int, float],
    context_args: dict = {},
    post_run_action: OptionalType[CallableType] = None,
    executor=SerialExecutor(),
    executor_shutdown: bool = True,
    *,
    comm=None,
    **backend_kwargs,
):
    return _run_dispatch(
        method_or_result,
        context_generator,
        context_args,
        post_run_action,
        comm,
        backend_kwargs,
    )


@dispatch
def analyze(result: Result[VESPER]):  # noqa: F811 # pylint: disable=C0116,E0102
    """
    Returns the histories recorded during a run as a dictionary of arrays: the configurations of
    the simulated system (``"xi"``) and of the auxiliary walkers (``"si"``) of each epoch, the
    network parameters (``"params"``) and the loss (``"loss"``).
    """
    method = result.method
    return numpyfy_vals(
        {
            "xi": method.xi_history,
            "si": method.si_history,
            "params": method.params_history,
            "loss": method.loss_history,
        }
    )
