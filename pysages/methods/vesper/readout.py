# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Free-energy readout of a VESPER run.

The network ``G`` of VESPER estimates the free energy as a function of the collective variables.
The bias on the physical system of the level ``k`` of a ladder is the energy
``b_k(xi) = -(1 - alpha_k) G(xi)``: its force is ``+(1 - alpha_k)`` times the gradient of ``G``, so
the bias lowers the energy where ``G`` is large, and flattens the free energy where ``G`` equals
it. With the bias cap ``c`` the energy that is applied is ``c * tanh((G - G_ref) / c)`` in place of
``G`` (``G`` in ``kT``), and ``G_ref`` is the reference stored in the state.

- :func:`free_energy` gives ``G`` itself, the estimate of the free energy (the paper's estimator),
  up to an additive constant.
- :func:`level_reduced_energies` gives the reduced bias energies ``u_kn = b_k(xi_n) / kT`` of the
  levels, for pooling the physical samples of all levels with :func:`pysages.replicas.mbar`,
  :func:`~pysages.replicas.reweight` and :func:`~pysages.replicas.pool`. The energy of the system
  without bias is common to all levels and drops out of the MBAR equations, so weights computed
  with these energies and the target ``u = 0`` give the unbiased ensemble.
"""

import numpy
from jax import numpy as np

from pysages.methods.core import Result
from pysages.ml.utils import pack

__all__ = ["free_energy", "level_reduced_energies"]


def _final(value):
    return value[-1] if isinstance(value, list) and value else value


def _network(method_or_result, params):
    """The packed parameters, the scale and the cap reference of the network to evaluate."""
    is_result = isinstance(method_or_result, Result)
    method = method_or_result.method if is_result else method_or_result
    g_ref, std = None, float(method.kT)
    if is_result:
        # The network is shared by all replicas of a ladder.
        state = _final(method_or_result.states[0])
        packed, std, g_ref = state.nn_packed, float(state.nn.std), state.g_ref
    else:
        packed = method.model.parameters
    if params is not None:
        packed = pack(np.asarray(params), method.layout)
    return method, packed, std, g_ref


def _points(method, xi):
    xi = np.asarray(xi, dtype=np.float32)
    if xi.ndim == 1:
        xi = xi[:, None] if method.dims == 1 else xi[None, :]
    return xi


def _output(method, packed, xi):
    return method.model.apply(packed, _points(method, xi)).reshape(-1)


def free_energy(method_or_result, xi, params=None):
    """
    Free energy learned by VESPER at the collective-variable points ``xi``.

    This is the network ``G`` (times its scale ``kT``) evaluated at ``xi``, the paper's estimator
    of the free energy. It is defined up to an additive constant, which the objective of the fit
    does not fix. The bias applied to the level ``k`` of a ladder is ``-(1 - alpha_k) G``; the
    levels sample ``exp(-(F - (1 - alpha_k) G) / kT)``, flat where ``G = F``.

    Parameters
    ----------
    method_or_result: Union[VESPER, Result[VESPER]]
        The trained method, or the result of a run (whose state has the final network).
    xi: array
        Points of shape ``(n, d)``, or ``(n,)`` for one collective variable.
    params: Optional[array]
        Unpacked parameters of the network (for example a row of ``analyze(result)["params"]``)
        to use instead of the final ones.

    Returns
    -------
    Array of shape ``(n,)`` with ``G(xi)`` in the units of ``kT``.
    """
    method, packed, std, _ = _network(method_or_result, params)
    return std * _output(method, packed, xi)


def level_reduced_energies(method_or_result, xi, params=None):
    """
    Reduced bias energies ``u_kn = b_k(xi_n) / kT`` of the levels of the ladder at ``xi``.

    ``b_k = -(1 - alpha_k) G`` for the level ``k``; with the bias cap it is
    ``-(1 - alpha_k) c * tanh((G - G_ref) / c)``, the energy that is applied, with ``G_ref`` of the
    result. Use it as the ``u_kn`` of :func:`pysages.replicas.mbar` for physical samples pooled
    over all levels, with ``N_k`` the number of samples of each level and the target ``u = 0``
    (the unbiased system); see :func:`pysages.replicas.pool`.

    Parameters
    ----------
    method_or_result: Union[VESPER, Result[VESPER]]
        The trained method, or the result of a run. With the bias cap the result is needed, as
        it holds the reference ``G_ref``.
    xi: array
        Points of shape ``(n, d)``, or ``(n,)`` for one collective variable. They should be
        sampled with the network that is given: when it changes from epoch to epoch, take the
        parameters of each epoch (``params``) for the samples of that epoch.
    params: Optional[array]
        Unpacked parameters of the network to use instead of the final ones. With the bias cap
        ``G_ref`` is still that of the result, so this is only exact for the final epoch.

    Returns
    -------
    Array of shape ``(K, n)`` for the ``K`` levels of the method.
    """
    method, packed, std, g_ref = _network(method_or_result, params)
    g = _output(method, packed, xi)
    cap = method.bias_cap_kT if hasattr(method, "bias_cap_kT") else None
    if cap is not None:
        if g_ref is None:
            raise ValueError("with the bias cap the reference G_ref is needed: pass the Result")
        g = cap * np.tanh((g - g_ref) / cap)
    scale = std / float(method.kT)
    alphas = numpy.asarray(method.alphas, dtype=numpy.float32)
    return -((1.0 - alphas)[:, None] * (scale * g)[None, :])
