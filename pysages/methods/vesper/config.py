# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Configuration objects for :class:`pysages.methods.vesper.VESPER`.

Each group of options is a small frozen dataclass that validates its fields on construction.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

__all__ = ["AuxiliaryWalkers", "Exchange", "SNIS", "Training", "WalkerIndependence"]

OPTIMIZERS = ("adamw", "adam")
AVERAGING_MODES = ("ema", "running", "none")
AUX_SWAP_MODES = ("block", "per_walker")
ACCEPTANCE_MODES = ("logged", "current")
MODELS = ("siren", "siren_mlp", "mlp")


def _positive(value, name):
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")


def _nonnegative_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _per_replica(value, name):
    """Check that ``value`` is a positive number or a non-empty sequence of positive numbers."""
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            raise ValueError(f"{name} must not be an empty sequence")
        for item in value:
            _positive(item, name)
    else:
        _positive(value, name)


@dataclass(frozen=True)
class AuxiliaryWalkers:
    """
    Auxiliary walkers that sample the biased ensemble used to train the bias potential.

    The walkers evolve under overdamped Langevin dynamics in collective-variable space,
    driven by the current bias and the optional restraints.

    Parameters
    ----------

    n: int
        Number of auxiliary walkers per replica.

    friction: Union[float, Sequence[float]]
        Friction coefficient of the walkers' dynamics. A sequence gives one value per replica.

    timestep: Union[float, Sequence[float]]
        Integration time step of the walkers' dynamics. A sequence gives one value per replica.

    warmup_steps: int = 0
        Number of initial steps during which the walkers feel no bias force.

    restraints: Optional[CVRestraints] = None
        Harmonic walls that keep the walkers inside the sampled region.

    log_period: Optional[int] = None
        Number of steps between stored walker configurations. ``None`` stores one
        configuration per epoch, at its last step.

    training_fraction: float = 1.0
        Fraction of the walkers of each stored configuration that is used for training;
        the count is rounded down and is at least one.

    dtype: Optional[str] = None
        Floating-point dtype of the auxiliary walkers (``None``, ``"float32"`` or
        ``"float64"``). ``None`` uses the default JAX dtype.
    """

    n: int
    friction: Union[float, Sequence[float]]
    timestep: Union[float, Sequence[float]]
    warmup_steps: int = 0
    restraints: Optional[object] = None
    log_period: Optional[int] = None
    training_fraction: float = 1.0
    dtype: Optional[str] = None

    def __post_init__(self):
        _positive_int(self.n, "n")
        _per_replica(self.friction, "friction")
        _per_replica(self.timestep, "timestep")
        _nonnegative_int(self.warmup_steps, "warmup_steps")
        if self.log_period is not None:
            _positive_int(self.log_period, "log_period")
        if not 0.0 < self.training_fraction <= 1.0:
            raise ValueError(f"training_fraction must be in (0, 1], got {self.training_fraction!r}")
        if self.dtype is not None and self.dtype not in ("float32", "float64"):
            raise ValueError(f"dtype must be None, 'float32' or 'float64', got {self.dtype!r}")


@dataclass(frozen=True)
class Training:
    """
    Settings of the network fit that runs at the end of every epoch.

    Parameters
    ----------

    optimizer: str = "adamw"
        Either ``"adamw"`` or ``"adam"``.

    learning_rate: float = 1e-4
        Step size of the optimizer.

    lr_decay_t0: Optional[float] = None
        Time scale of the decaying step size
        ``learning_rate * (1 + k / lr_decay_t0) ** -lr_decay_power``, where ``k`` is the global
        count of committed fit steps (it persists in checkpoints).
        ``None`` keeps the step size constant. Requires ``damp_lambda = 1``.

    lr_decay_power: float = 1.0
        Exponent of the decaying step size. Only used with ``lr_decay_t0``.

    max_iters: int = 100
        Number of optimizer steps per epoch.

    l2_reg: float = 0.0
        Weight of the L2 regularization of the network parameters.

    grad_clip_norm: Optional[float] = None
        Clips the global norm of the loss gradient before each optimizer step.

    cautious_mask: bool = False
        Keeps only the components of each optimizer step that descend along the gradient and
        rescales them to preserve the step size. Only used with
        ``SNIS(soft_step_scaling=True)``.

    damp_lambda: float = 0.0
        Fraction of the optimizer moments carried over from one epoch to the next
        (``0`` resets them every epoch, ``1`` keeps them).

    replica_loss_weights: Optional[Sequence[float]] = None
        Weight of each replica in the loss. ``None`` weighs all replicas equally.

    ema_decay: float = 0.0
        Decay of the exponential moving average of the parameters across epochs.

    ema_epoch: int = 0
        First epoch to which the averaging decay of the single-replica path applies.

    averaging: str = "ema"
        Parameter averaging across epochs of the multi-replica path: ``"ema"``, ``"running"``
        or ``"none"``.

    averaging_start_epoch: int = 0
        First epoch to which the averaging of the multi-replica path applies.

    mean_grad_weights: Union[float, Sequence[float]] = 0.0
        Weight of the mean-gradient regularizer, a scalar or one value per CV.

    ism_weights: Union[float, Sequence[float]] = 0.0
        Weight of the implicit score matching regularizer, a scalar or one value per CV.

    sobolev_weights: Union[float, Sequence[float]] = 0.0
        Weight of the Sobolev regularizer, a scalar or one value per CV.

    log_period: int = 1
        Number of steps between stored configurations of the physical system.

    log_offset: int = 0
        Number of initial steps of each epoch for which no configuration is stored.
        It applies to the physical system and to the auxiliary walkers.
    """

    optimizer: str = "adamw"
    learning_rate: float = 1e-4
    lr_decay_t0: Optional[float] = None
    lr_decay_power: float = 1.0
    max_iters: int = 100
    l2_reg: float = 0.0
    grad_clip_norm: Optional[float] = None
    cautious_mask: bool = False
    damp_lambda: float = 0.0
    replica_loss_weights: Optional[Tuple[float, ...]] = None
    ema_decay: float = 0.0
    ema_epoch: int = 0
    averaging: str = "ema"
    averaging_start_epoch: int = 0
    mean_grad_weights: Union[float, Sequence[float]] = 0.0
    ism_weights: Union[float, Sequence[float]] = 0.0
    sobolev_weights: Union[float, Sequence[float]] = 0.0
    log_period: int = 1
    log_offset: int = 0

    def __post_init__(self):
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {self.optimizer!r}")
        _positive(self.learning_rate, "learning_rate")
        if self.lr_decay_t0 is not None:
            _positive(self.lr_decay_t0, "lr_decay_t0")
            if self.damp_lambda != 1.0:
                raise ValueError("lr_decay_t0 needs damp_lambda = 1 (persistent moments)")
        if self.lr_decay_power < 0:
            raise ValueError(f"lr_decay_power must be non-negative, got {self.lr_decay_power!r}")
        _positive_int(self.max_iters, "max_iters")
        if self.l2_reg < 0:
            raise ValueError(f"l2_reg must be non-negative, got {self.l2_reg!r}")
        if self.grad_clip_norm is not None:
            _positive(self.grad_clip_norm, "grad_clip_norm")
        if not 0.0 <= self.damp_lambda <= 1.0:
            raise ValueError(f"damp_lambda must be in [0, 1], got {self.damp_lambda!r}")
        if self.replica_loss_weights is not None:
            object.__setattr__(self, "replica_loss_weights", tuple(self.replica_loss_weights))
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in [0, 1), got {self.ema_decay!r}")
        _nonnegative_int(self.ema_epoch, "ema_epoch")
        if self.averaging not in AVERAGING_MODES:
            raise ValueError(f"averaging must be one of {AVERAGING_MODES}, got {self.averaging!r}")
        _nonnegative_int(self.averaging_start_epoch, "averaging_start_epoch")
        _positive_int(self.log_period, "log_period")
        _nonnegative_int(self.log_offset, "log_offset")


@dataclass(frozen=True)
class SNIS:
    """
    Self-normalized importance sampling of the training objective across epochs.

    Each of the options below is a pair ``(x, s)``, one value for the physical system and one for
    the auxiliary walkers. A ``None`` pair, or a ``None`` entry, disables that criterion.

    Parameters
    ----------

    delta: Optional[Tuple[float, float]] = (5.0, 5.0)
        Bound on the ``quantile`` of the absolute log importance weights, above which the
        reweighted fit stops.

    delta_hard: Optional[Tuple[float, float]] = (8.0, 8.0)
        Bound on the largest absolute log importance weight, above which the fit stops.

    ess_threshold: Optional[Tuple[float, float]] = (0.2, 0.2)
        Smallest fraction of effective samples tolerated by the fit.

    quantile: Tuple[float, float] = (0.95, 0.95)
        Quantile of the absolute log importance weights compared with ``delta``.

    soft_step_scaling: bool = False
        Replaces the binary stop at ``delta`` by a step scaled with ``1 / q**2``, where ``q`` is
        the largest ratio of the weight quantile to ``delta`` (at least one). The stops at
        ``delta_hard`` and ``ess_threshold`` stay binary.

    center_log_weights: bool = False
        Apply the log-weight bounds to the normalized density ratio in each population and
        replica. This makes the bounds invariant under an additive free-energy shift.
        The default retains the raw log-weight bounds used by existing configurations.

    max_backtracks: int = 0
        When positive, check each proposed optimizer step against the active overlap bounds.
        Halve its displacement up to this many times and stop the fit if none of the
        proposals passes. The default checks only the parameters used to compute the gradient.
    """

    delta: Optional[Tuple[Optional[float], Optional[float]]] = (5.0, 5.0)
    delta_hard: Optional[Tuple[Optional[float], Optional[float]]] = (8.0, 8.0)
    ess_threshold: Optional[Tuple[Optional[float], Optional[float]]] = (0.2, 0.2)
    quantile: Tuple[float, float] = (0.95, 0.95)
    soft_step_scaling: bool = False
    center_log_weights: bool = False
    max_backtracks: int = 0

    def __post_init__(self):
        _nonnegative_int(self.max_backtracks, "max_backtracks")
        for name in ("delta", "delta_hard", "ess_threshold"):
            pair = getattr(self, name)
            if pair is None:
                continue
            if len(pair) != 2:
                raise ValueError(f"{name} must be a pair (x, s) or None, got {pair!r}")
            for value in pair:
                if value is not None and not value >= 0.0:
                    raise ValueError(f"{name} entries must be non-negative or None, got {pair!r}")
        if len(self.quantile) != 2 or not all(0.0 <= q <= 1.0 for q in self.quantile):
            raise ValueError(f"quantile must be a pair of values in [0, 1], got {self.quantile!r}")
        if all(
            getattr(self, name) is None or all(v is None for v in getattr(self, name))
            for name in ("delta", "delta_hard", "ess_threshold")
        ):
            raise ValueError("SNIS needs at least one of delta, delta_hard or ess_threshold")


@dataclass(frozen=True)
class Exchange:
    """
    Replica exchange between neighboring replicas of the ladder.

    Parameters
    ----------

    interval: int = 1
        Attempt exchanges every ``interval`` epochs.

    exclude: Sequence[int] = ()
        Replicas that take part in no exchange, neither their physical configuration nor their
        auxiliary walkers. Pairs that contain one of them are not attempted and not counted, and
        the random numbers of the other pairs are the same as without exclusion. The second pass
        of an epoch is decided on the values after the swaps that actually happened in the first,
        so an excluded replica in the middle splits the ladder into independent ladders.

    aux_swaps: str = "block"
        How the auxiliary walkers are exchanged: ``"block"`` swaps the whole walker population of
        two replicas, ``"per_walker"`` attempts an independent swap for each walker.

    warmup_steps: int = 0
        Number of initial steps without exchange.

    acceptance: str = "current"
        Values the acceptance is computed from. ``"current"`` (the default) uses the configuration
        that is actually exchanged and the live walkers, with the network that the next epoch runs
        with. ``"logged"`` uses the energies of the network before the fit at the last logged
        configuration of each replica and at its last logged auxiliary walkers; it is the rule of
        the runs of the paper and is kept to reproduce them.
    """

    interval: int = 1
    exclude: Tuple[int, ...] = ()
    aux_swaps: str = "block"
    warmup_steps: int = 0
    acceptance: str = "current"

    def __post_init__(self):
        _positive_int(self.interval, "interval")
        object.__setattr__(self, "exclude", tuple(int(r) for r in self.exclude))
        if self.aux_swaps not in AUX_SWAP_MODES:
            raise ValueError(f"aux_swaps must be one of {AUX_SWAP_MODES}, got {self.aux_swaps!r}")
        _nonnegative_int(self.warmup_steps, "warmup_steps")
        if self.acceptance not in ACCEPTANCE_MODES:
            raise ValueError(
                f"acceptance must be one of {ACCEPTANCE_MODES}, got {self.acceptance!r}"
            )


@dataclass(frozen=True)
class WalkerIndependence:
    """
    Independence Metropolis-Hastings move of the auxiliary walkers, once per epoch.

    After each fit every walker of a replica proposes a point ``y`` from a law ``q`` that does
    not depend on the walkers and accepts it with the Metropolis-Hastings ratio for the law the
    walker step targets, ``exp(-alpha * E / kT)`` with ``E`` the deployed energy of the new
    network. ``q = (1 - broad_weight) * KDE + broad_weight * broad``: the KDE is an isotropic
    Gaussian of width ``sigma`` around up to ``centers`` collective-variable rows of the
    simulated system of that replica in the epoch just fitted, and ``broad`` is uniform over the
    period on periodic axes and a Gaussian with the standard deviation of the centers (at least
    ``sigma``) on the others. ``q`` is fixed during the move, so the move is exact for the
    current parameters, and a walker whose energy lies far above the proposals is moved with
    probability near one.

    Parameters
    ----------

    sigma: float = 0.2
        Width of the KDE kernel in units of the collective variables. On periodic axes the
        kernel sums the nearest image and its two neighbors (``±P``), so ``sigma`` must not
        exceed one eighth of the period (keeping omitted images below ``exp(-64)`` relative
        to the nearest).

    broad_weight: float = 0.1
        Weight of the broad component, in ``[0, 1]``.

    centers: int = 2048
        Largest number of KDE centers, drawn without replacement from the rows of the epoch.
    """

    sigma: float = 0.2
    broad_weight: float = 0.1
    centers: int = 2048

    def __post_init__(self):
        _positive(self.sigma, "sigma")
        if not (isinstance(self.broad_weight, (int, float)) and 0.0 <= self.broad_weight <= 1.0):
            raise ValueError(f"broad_weight must be in [0, 1], got {self.broad_weight!r}")
        _positive_int(self.centers, "centers")

    @classmethod
    def of(cls, value):
        """``None``, an instance, or a mapping of its fields; returns ``None`` or an instance."""
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(**value)
        raise TypeError("walker_independence must be None, a WalkerIndependence or a mapping")
