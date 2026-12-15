# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

from dataclasses import dataclass

import jax
from jax import numpy as np
from jax.tree_util import tree_flatten

from pysages.ml.utils import dispatch, pack, unpack
from pysages.typing import Any, Callable, NamedTuple, Union
from pysages.utils import try_import

from .objectives import SSE, L2Regularization, Loss, Regularizer, sum_squares

jopt = try_import("jax.example_libraries.optimizers", "jax.experimental.optimizers")


@jopt.optimizer
def adamw(step_size, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01):
    """
    Adam with decoupled weight decay, as an ``(init, update, get_params)`` triple.

    Parameters
    ----------

    step_size: Union[float, Callable]
        Step size, or a schedule that maps the iteration index to a step size.

    b1: float = 0.9
        Decay rate of the first moment estimate.

    b2: float = 0.999
        Decay rate of the second moment estimate.

    eps: float = 1e-8
        Small constant added to the denominator for numerical stability.

    weight_decay: float = 0.01
        Coefficient of the decoupled weight decay.
    """
    step_size = jopt.make_schedule(step_size)

    def init(x0):
        return x0, np.zeros_like(x0), np.zeros_like(x0)

    def update(i, g, state):
        x, m, v = state
        m = (1 - b1) * g + b1 * m
        v = (1 - b2) * np.square(g) + b2 * v
        mhat = m / (1 - np.asarray(b1, m.dtype) ** (i + 1))
        vhat = v / (1 - np.asarray(b2, m.dtype) ** (i + 1))
        x = x - step_size(i) * mhat / (np.sqrt(vhat) + eps) - step_size(i) * weight_decay * x
        return x, m, v

    def get_params(state):
        x, _, _ = state
        return x

    return init, update, get_params


# Optimizers parameters


class JaxOptimizerParams(NamedTuple):
    """
    Parameters for the jax.example_libraries optimizers.
    """

    step_size: Union[float, Callable] = 1e-4


# Optimizers state


class JaxOptimizerState(NamedTuple):
    """
    Opaque optimizer state bundled with the global optimizer step.
    """

    state: Any
    step: int = 0


class Optimizer:
    """
    Abstract base class for all optimizers.
    """


@dataclass
class JaxOptimizer(Optimizer):
    """
    Setup class for stax.example_libraries.optimizers.
    """

    constructor: Callable
    params: JaxOptimizerParams = JaxOptimizerParams()
    loss: Loss = SSE()
    reg: Regularizer = L2Regularization(0.0)
    tol: float = 1e-5
    max_iters: int = 100
    grad_clip_norm: float = None

    def __call__(self):
        return self.constructor(self.params.step_size)


def get_optimizer_state_step(opt_state):
    """Return the tracked optimizer step when it is stored explicitly."""
    if opt_state is None:
        return None
    if isinstance(opt_state, JaxOptimizerState):
        return int(opt_state.step)
    return None


def _rebase_raw_optimizer_state(opt_state, packed_params):
    """Replace only the parameter leaves in a jopt OptimizerState."""
    leaves, _ = tree_flatten(packed_params)
    if len(leaves) != len(opt_state.packed_state):
        raise ValueError(
            "Packed parameter leaves do not match optimizer state leaves: "
            f"{len(leaves)} != {len(opt_state.packed_state)}"
        )

    new_packed_state = []
    for leaf_state, leaf_param in zip(opt_state.packed_state, leaves):
        if not isinstance(leaf_state, (tuple, list)) or len(leaf_state) <= 0:
            raise ValueError("Unexpected optimizer leaf state layout")
        rebased_leaf = list(leaf_state)
        rebased_leaf[0] = leaf_param
        new_packed_state.append(rebased_leaf)

    return type(opt_state)(tuple(new_packed_state), opt_state.tree_def, opt_state.subtree_defs)


@dispatch.abstract
def build_minibatch(optimizer, model):
    """Build optimizer primitives for minibatch fori_loop training."""


@dispatch
def build_minibatch(optimizer: JaxOptimizer, model):  # noqa: F811
    """Build optimizer primitives for minibatch fori_loop training.

    Returns (init_opt, step_fn, get_packed_params, extract_flat_params) where:
    - step_fn takes a SUMMED gradient over replicas (not per-replica batches)
      and a GLOBAL step index for correct Adam/AdamW bias correction
    - get_packed_params returns params in packed pytree form (for objective/grad)
    - extract_flat_params returns flat params array (for FitOutput)
    - The caller is responsible for computing per-replica losses via vmap
      and summing with replica weights before passing to step_fn
    """
    _init, _update, get_params = optimizer()
    _, layout = unpack(model.parameters)
    clip_norm = getattr(optimizer, "grad_clip_norm", None)

    def flatten(params):
        return unpack(params)[0]

    def clip_grad(dp):
        if clip_norm is None or clip_norm <= 0:
            return dp
        flat = flatten(dp)
        norm = np.sqrt(sum_squares(flat))
        clip = np.asarray(clip_norm, dtype=flat.dtype)
        safe_norm = np.maximum(norm, np.asarray(1e-12, dtype=flat.dtype))
        scale = np.where(
            np.isfinite(norm),
            np.minimum(np.asarray(1.0, dtype=flat.dtype), clip / safe_norm),
            np.asarray(0.0, dtype=flat.dtype),
        )
        return jax.tree_util.tree_map(lambda x: x * scale.astype(x.dtype), dp)

    def init_opt(params):
        return _init(pack(params, layout))

    def step_fn(opt_state, grads, global_step_idx):
        """Apply one optimizer step given pre-computed (clipped) gradients.

        global_step_idx: MUST be the global cumulative step count (not per-epoch).
        Adam/AdamW use (1 - beta^(i+1)) for bias correction; resetting to 0
        each epoch causes gradient spikes when momentum is persistent.
        """
        grads = clip_grad(grads)
        return _update(global_step_idx, grads, opt_state)

    def get_packed_params(opt_state):
        """Return params in packed pytree form (for objective/gradient)."""
        return get_params(opt_state)

    def extract_flat_params(opt_state):
        """Return flat param array (for FitOutput / NN update)."""
        return unpack(get_params(opt_state))[0]

    return init_opt, step_fn, get_packed_params, extract_flat_params


def lr_schedule(learning_rate, decay_t0=None, decay_power=1.0):
    """
    Step size as a function of the global fit step ``k``:
    ``learning_rate * (1 + k / decay_t0) ** (-decay_power)``.

    Without ``decay_t0`` the plain ``learning_rate`` is returned, so the optimizer is the
    unscheduled one. ``k`` is the global count of committed fit steps, which the run state keeps
    in ``optimizer_global_step`` and the checkpoints store with it.
    """
    if decay_t0 is None:
        return learning_rate
    lr, t0, power = float(learning_rate), float(decay_t0), float(decay_power)

    def schedule(k):
        return lr * (1.0 + np.asarray(k, np.float32) / t0) ** (-power)

    return schedule


def build_optimizer(
    name,
    loss,
    learning_rate,
    l2_reg,
    max_iters,
    grad_clip_norm,
    lr_decay_t0=None,
    lr_decay_power=1.0,
):
    """
    Builds the :class:`JaxOptimizer` that fits the network, for ``name`` in ``"adamw"`` or
    ``"adam"``. ``lr_decay_t0`` and ``lr_decay_power`` set the decaying step size of
    :func:`lr_schedule`.
    """
    constructor, tol = (adamw, 1e-6) if name == "adamw" else (jopt.adam, 1e-5)
    optimizer = JaxOptimizer(
        constructor,
        JaxOptimizerParams(step_size=lr_schedule(learning_rate, lr_decay_t0, lr_decay_power)),
        loss=loss,
        tol=tol,
        reg=L2Regularization(l2_reg),
        grad_clip_norm=grad_clip_norm,
    )
    optimizer.max_iters = int(max_iters)
    return optimizer
