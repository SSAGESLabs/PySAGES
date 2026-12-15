# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

from dataclasses import dataclass
from functools import partial
from itertools import chain

from jax import numpy as np
from jax import random

from pysages.approxfun import scale as _scale
from pysages.ml.utils import dispatch, rng_key, uniform_scaling
from pysages.typing import Callable, JaxArray, Optional
from pysages.utils import identity, try_import

stax = try_import("jax.example_libraries.stax", "jax.experimental.stax")


@dataclass
class Model:
    """
    Base class for all models. Contains the model parameters and function that,
    given an input, return the approximation defined by the model.
    """

    parameters: JaxArray
    apply: Callable


@dataclass
class MLPBase(Model):
    """
    Multilayer-perceptron network base class. Provides a convenience constructor.
    """

    def __init__(self, indim, layers, seed):
        # Build initialization and application functions for the network
        init, apply = stax.serial(*layers)
        # Randomly initialize network parameters with seed
        _, parameters = init(rng_key(seed), (-1, indim))

        super().__init__(parameters, apply)


@dataclass
class MLP(MLPBase):
    """
    Multilayer-perceptron network.
    """

    def __init__(self, indim, outdim, topology, activation=stax.Tanh, transform=None, seed=0):
        """
        Arguments
        ---------

        indim:
            Dimensionality of the a single data input.

        outdim:
            Dimensionality of the a single data output.

        topology: Tuple
            Defines the structure of the inner layers for the network.

        activation:
            Activation function from `stax` (defaults to `stax.Tanh`).

        transform: Optional[Callable]
            Optional pre-network transformation function.

        seed: Optional[int]
            Initial seed for weight initialization.
        """

        tlayer = build_transform_layer(transform)
        σ = activation
        # Concatenate inner layers and activation functions
        layers = list(chain.from_iterable((stax.Dense(i), σ) for i in topology))
        # Add output layer
        layers = [stax.Flatten, *tlayer] + layers + [stax.Dense(outdim)]
        #
        super().__init__(indim, layers, seed)


@dataclass
class Siren(MLPBase):
    """
    Sinusoidal Representation Network as described in [1]

    [1] Sitzmann, V., Martel, J., Bergman, A., Lindell, D., and Wetzstein, G. "Implicit
    neural representations with periodic activation functions." Advances in Neural
    Information Processing Systems 33 (2020).
    """

    def __init__(self, indim, outdim, topology, omega_0=16, omega=1, transform=None, seed=0):
        """
        Arguments
        ---------

        indim:
            Dimensionality of the a single data input.

        outdim:
            Dimensionality of the a single data output.

        topology: Tuple
            Defines the structure of the inner layers for the network.

        omega_0:
            Weight distribution factor ω₀ for the first layer (as described in [1]).

        transform: Optional[Callable]
            Optional pre-network transformation function.

        seed: Optional[int]
            Initial seed for weight initialization.
        """

        tlayer = build_transform_layer(transform)
        # Weight initialization for the first layer of Sirens
        pdf_0 = uniform_scaling(1.0, "fan_in", scale_transform=identity)
        # Build layers
        layers_0 = [stax.Flatten, *tlayer, SirenLayer(topology[0], omega_0, pdf_0)]
        layers = [SirenLayer(i, omega) for i in topology[1:]]
        layers = layers_0 + layers + [SirenLayer(outdim, omega, is_linear=True)]
        #
        super().__init__(indim, layers, seed)


@dataclass
class SirenMLP(MLPBase):
    """
    Hybrid network with a linear first hidden layer followed by SIREN layers.

    This avoids the input-level sin∘sin composition when periodic embeddings are
    already present, while preserving sinusoidal expressivity in deeper layers.
    """

    def __init__(self, indim, outdim, topology, omega_0=16, omega=1, transform=None, seed=0):
        tlayer = build_transform_layer(transform)
        if len(topology) == 0:
            layers = [stax.Flatten, *tlayer, stax.Dense(outdim)]
        elif len(topology) == 1:
            layers = [stax.Flatten, *tlayer, stax.Dense(topology[0]), stax.Dense(outdim)]
        else:
            pdf_0 = uniform_scaling(1.0, "fan_in", scale_transform=identity)
            layers_0 = [
                stax.Flatten,
                *tlayer,
                stax.Dense(topology[0]),
                stax.elementwise(lambda x: np.pi * np.tanh(x)),
                SirenLayer(topology[1], omega_0, pdf_0),
            ]
            layers = [SirenLayer(i, omega) for i in topology[2:]]
            layers = layers_0 + layers + [SirenLayer(outdim, omega, is_linear=True)]
        super().__init__(indim, layers, seed)


def SirenLayer(
    out_dim,
    omega,
    W_init: Optional[Callable] = None,
    b_init: Optional[Callable] = None,
    is_linear: bool = False,
):
    """
    Constructor function for a dense (fully-connected) layer for Sinusoidal Representation
    Networks. Similar to `jax.example_libraries.stax.Dense`.
    """

    if W_init is None:
        W_init = uniform_scaling(6.0 / omega**2, "fan_in")

    if b_init is None:
        b_init = uniform_scaling(1.0, "fan_in", bias_like=True)

    if is_linear:
        σ = identity(lambda x, omega: x)
    else:
        σ = identity(lambda x, omega: np.sin(omega * x))

    def init(rng, input_shape):
        k1, k2 = random.split(rng)
        inner_shape = (input_shape[-1], out_dim)
        output_shape = input_shape[:-1] + (out_dim,)
        W, b = W_init(k1, inner_shape), b_init(k2, inner_shape)
        return output_shape, (W, b)

    def apply(params, inputs, **_):
        # NOTE: experiment with having omega in params
        W, b = params
        return σ(np.dot(inputs, W) + b, omega)

    return init, apply


@dispatch
def build_transform_layer(transform: Optional[Callable] = None):
    """Return a single-element stax layer tuple wrapping ``transform``, or an empty tuple."""
    return () if transform is None else (stax.elementwise(transform),)


@dataclass
class PeriodicNN(Model):
    """
    Neural network wrapper that handles periodic CVs via sin/cos encoding.

    Automatically embeds periodic CVs as [sin(2π*x), cos(2π*x)] to enforce
    periodicity. Builds the base model (MLP or Siren) with correct dimensions.

    Example
    -------
    >>> # Instead of: model = MLP(len(cvs), 1, topology, seed=3)
    >>> periods = [(0.0, 1.0), None, None]  # S1 periodic, CNs not
    >>> model = PeriodicNN(MLP, n_cvs=3, outdim=1, topology=(14, 4),
    ...                    periods=periods, seed=3)

    Parameters
    ----------
    base_model_class : type
        Model class (MLP or Siren)
    n_cvs : int
        Number of collective variables
    outdim : int
        Output dimension (typically 1)
    topology : tuple
        Hidden layer sizes
    periods : list
        Per-CV periodicity: (lower, upper) tuple or None
        Example: [(0, 1), None, None, (-pi, pi)]
    seed : int = 0
        Seed of the parameter initialization.
    omega_0 : Optional[float] = None
        Frequency of the first layer for sinusoidal base models.
    grid : Optional[Grid] = None
        Grid used to scale the non-periodic CVs to ``[-1, 1]``.
    periodic_input_gain_mode : str = "none"
        Either ``"none"`` or ``"match_median_nonperiodic"``, which rescales the periodic features
        to the typical sensitivity of the scaled non-periodic CVs.
    """

    def __init__(
        self,
        base_model_class,
        n_cvs,
        outdim,
        topology,
        periods,
        *,
        seed=0,
        omega_0=None,
        grid=None,
        periodic_input_gain_mode="none",
    ):
        self.grid = grid
        self.periodic_input_gain_mode = str(periodic_input_gain_mode).strip().lower()

        # Parse periods
        if periods is None:
            self.periods = [None] * n_cvs
        else:
            self.periods = list(periods)
            if len(self.periods) != n_cvs:
                raise ValueError("periods length must match n_cvs")

        self.n_cvs = n_cvs
        self.periodic_mask = [p is not None for p in self.periods]
        n_periodic = sum(self.periodic_mask)
        self.n_expanded = n_cvs + n_periodic
        self.periodic_feature_gains = self._compute_periodic_feature_gains()

        # Build base model with expanded dimension
        base_args = {"seed": seed}
        if omega_0 is not None:
            base_args["omega_0"] = omega_0
        self.base_model = base_model_class(
            indim=self.n_expanded, outdim=outdim, topology=topology, **base_args
        )

        # Pre-compute normalization constants
        self.period_info = []
        for period in self.periods:
            if period is not None:
                lower, upper = period
                self.period_info.append((lower, upper - lower))
            else:
                self.period_info.append(None)

        # Create apply function
        self._create_apply_function()

    def _compute_periodic_feature_gains(self):
        gains = [1.0] * self.n_cvs
        mode = self.periodic_input_gain_mode
        if mode in ("", "none"):
            return gains
        if mode != "match_median_nonperiodic":
            raise ValueError(
                "Unsupported periodic_input_gain_mode=" f"{self.periodic_input_gain_mode!r}"
            )
        if self.grid is None or not any(self.periodic_mask):
            return gains

        grid_size = np.array(self.grid.size, dtype=np.float64)
        nonperiodic_leverages = [
            float(2.0 / grid_size[i])
            for i, is_periodic in enumerate(self.periodic_mask)
            if not is_periodic and float(grid_size[i]) > 0.0
        ]
        if not nonperiodic_leverages:
            return gains

        target_leverage = float(np.median(np.asarray(nonperiodic_leverages, dtype=np.float64)))
        if target_leverage <= 0.0:
            return gains

        for i, is_periodic in enumerate(self.periodic_mask):
            if not is_periodic:
                continue
            lower, upper = self.periods[i]
            period_size = float(upper - lower)
            if period_size <= 0.0:
                continue
            gains[i] = target_leverage * period_size / (2.0 * float(np.pi))
        return gains

    def _create_apply_function(self):
        """Create periodic-aware apply function."""
        base_apply = self.base_model.apply
        has_periodic = any(self.periodic_mask)

        if not has_periodic:
            self._apply_periodic = base_apply
            return

        periodic_mask = self.periodic_mask
        period_info = self.period_info
        periodic_feature_gains = self.periodic_feature_gains
        n_cvs = self.n_cvs

        # Pre-compute scaling info for non-periodic CVs
        grid = self.grid
        if grid is not None:
            grid_lower = np.array(grid.lower)
            grid_size = np.array(grid.size)
        else:
            grid_lower = None
            grid_size = None

        def apply_with_encoding(params, inputs):
            """Apply periodic encoding and scaling, then apply model.

            For periodic CVs: encode as [sin(2π*x_norm), cos(2π*x_norm)] - already in [-1,1]
            For non-periodic CVs: scale to [-1,1] using grid bounds
            """
            # Handle 1D input (single sample) by adding batch dim
            squeeze_output = False
            if inputs.ndim == 1:
                inputs = inputs.reshape(1, -1)
                squeeze_output = True

            # Process each CV appropriately
            # inputs: (batch, n_cvs) → (batch, n_expanded)
            encoded = []
            for i in range(n_cvs):
                cv = inputs[..., i]
                if periodic_mask[i]:
                    # Periodic: encode as sin/cos (output already in [-1, 1])
                    lower, period_size = period_info[i]
                    x_norm = (cv - lower) / period_size
                    phase = 2.0 * np.pi * x_norm
                    gain = periodic_feature_gains[i]
                    encoded.append(gain * np.sin(phase))
                    encoded.append(gain * np.cos(phase))
                else:
                    # Non-periodic: scale to [-1, 1] using grid bounds
                    if grid_lower is not None:
                        lo_val = grid_lower[i].astype(cv.dtype)
                        size_val = grid_size[i].astype(cv.dtype)
                        cv_scaled = (cv - lo_val) * 2 / size_val - 1
                        encoded.append(cv_scaled)
                    else:
                        encoded.append(cv)

            result = base_apply(params, np.stack(encoded, axis=-1))
            # Remove batch dimension only (not output dim) when single sample input
            return result[0] if squeeze_output else result

        self._apply_periodic = apply_with_encoding

    @property
    def parameters(self):
        return self.base_model.parameters

    @parameters.setter
    def parameters(self, value):
        self.base_model.parameters = value

    @property
    def apply(self):
        return self._apply_periodic


def build_model(
    name,
    n_cvs,
    grid,
    topology,
    periods,
    seed,
    omega_0,
    periodic_embedding,
    periodic_input_gain_mode,
):
    """
    Builds the network that represents the bias potential.

    Parameters
    ----------

    name: str
        One of ``"siren"``, ``"siren_mlp"`` or ``"mlp"``.

    n_cvs: int
        Number of collective variables.

    grid: Grid
        Grid whose bounds scale the non-periodic CVs.

    topology: tuple
        Sizes of the hidden layers.

    periods: list
        Per-CV ``(lower, upper)`` period, or ``None`` for non-periodic CVs.

    seed: int
        Seed of the parameter initialization.

    omega_0: float
        Frequency of the first layer of the sinusoidal networks.

    periodic_embedding: bool
        Whether the periodic CVs are encoded as sines and cosines.

    periodic_input_gain_mode: str
        Gain policy of the periodic features, see ``PeriodicNN``.
    """
    base, sinusoidal = _BASE_MODELS[name]
    base_args = {"omega_0": omega_0} if sinusoidal else {}
    if periodic_embedding:
        return PeriodicNN(
            base,
            n_cvs,
            1,
            topology,
            periods,
            seed=seed,
            grid=grid,
            periodic_input_gain_mode=periodic_input_gain_mode,
            **base_args,
        )
    return base(n_cvs, 1, topology, seed=seed, transform=partial(_scale, grid=grid), **base_args)


_BASE_MODELS = {"siren": (Siren, True), "siren_mlp": (SirenMLP, True), "mlp": (MLP, False)}
