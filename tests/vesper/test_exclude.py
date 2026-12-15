# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Tests of ``Exchange.exclude``: an excluded replica takes part in no exchange, neither its physical
configuration nor its auxiliary walkers, and the pairs that contain it are not attempted.
"""

import numpy
import pytest
from jax import numpy as np
from jax import random

from pysages.methods.vesper import kernels

from .test_ladder import _config, _run

ALPHA = np.array([0.5, 1.0, 1.5, 2.0])
KT = 1.0
# Replica 0 is excluded, so the pair 0 (replicas 0 and 1) may not swap.
ALLOWED = np.array([False, True, True])
EVERY_PAIR = np.ones(3, dtype=bool)


def _reference_masks(alpha, kT, G, rng_even, rng_odd, excluded, per_walker):
    """
    Exchange masks decided with the excluded replicas removed only at the end: the even and odd
    masks are decided for all pairs, the odd one on the values permuted by all even swaps, and then
    the pairs that contain an excluded replica are cleared. It differs from the rule of the kernels
    when a swap of the first pass that touches an excluded replica changes an odd decision.
    """
    n_pairs = G.shape[0] - 1
    allowed = np.array([not (p in excluded or p + 1 in excluded) for p in range(n_pairs)])
    shape = (n_pairs, G.shape[1]) if per_walker else (n_pairs,)
    pair = np.arange(n_pairs).reshape((-1,) + (1,) * (len(shape) - 1))
    d_alpha = (alpha[1:] - alpha[:-1]).reshape(pair.shape) / kT
    log_u_even = np.log(random.uniform(rng_even, shape=shape))
    log_u_odd = np.log(random.uniform(rng_odd, shape=shape))
    even = (log_u_even < d_alpha * (G[1:] - G[:-1])) & (pair % 2 == 0)
    permuted = kernels._apply_adjacent_swaps(G, even)
    odd = (log_u_odd < d_alpha * (permuted[1:] - permuted[:-1])) & (pair % 2 == 1)
    allowed = allowed.reshape(pair.shape)
    return even & allowed, odd & allowed, even, odd


def _odd_on(alpha, kT, G, rng_odd, even_swapped, per_walker):
    """Odd decision computed on the values after the even swaps that are given."""
    shape = (G.shape[0] - 1, G.shape[1]) if per_walker else (G.shape[0] - 1,)
    pair = np.arange(shape[0]).reshape((-1,) + (1,) * (len(shape) - 1))
    d_alpha = (alpha[1:] - alpha[:-1]).reshape(pair.shape) / kT
    after = kernels._apply_adjacent_swaps(G, even_swapped)
    log_u = np.log(random.uniform(rng_odd, shape=shape))
    return (log_u < d_alpha * (after[1:] - after[:-1])) & (pair % 2 == 1)


def test_block_masks_decide_the_second_pass_on_the_swaps_that_happened():
    G = np.array([0.0, 4.0, 1.0, 3.0])
    rng_even, rng_odd = random.split(random.PRNGKey(0))
    # without exclusion the kernel is the rule that decides all pairs
    free = kernels.swap_masks_block(ALPHA, KT, G, rng_even, rng_odd, EVERY_PAIR)
    ref = _reference_masks(ALPHA, KT, G, rng_even, rng_odd, (), False)
    assert numpy.array_equal(free[0], ref[0]) and numpy.array_equal(free[1], ref[1])
    # with replica 0 excluded
    even, odd = kernels.swap_masks_block(ALPHA, KT, G, rng_even, rng_odd, ALLOWED)
    old_even, old_odd, raw_even, raw_odd = _reference_masks(
        ALPHA, KT, G, rng_even, rng_odd, (0,), False
    )
    # the pair (0, 1) would swap and then lead the other rule to accept the pair (1, 2)
    assert list(raw_even) == [True, False, True] and list(old_odd) == [False, True, False]
    # the even masks agree, the draws are the same, the odd decision is taken without that swap
    assert list(even) == list(old_even) == [False, False, True]
    assert list(odd) == [False, False, False]
    swapped = np.logical_and(raw_even, ALLOWED)
    assert numpy.array_equal(odd, _odd_on(ALPHA, KT, G, rng_odd, swapped, False))
    # by hand: after the swap of the pair (2, 3) the energies are 0, 4, 3, 1 and the pair (1, 2)
    # has the log acceptance 0.5 * (3 - 4); the same uniform draw as in the other rule decides it
    log_u = numpy.log(numpy.asarray(random.uniform(rng_odd, shape=(3,))))
    assert bool(odd[1]) == bool(log_u[1] < -0.5) and log_u[1] > -0.5 - 1.0 and not odd[1]


def test_per_walker_masks_decide_the_second_pass_on_the_swaps_that_happened():
    G = np.array([[0.0, 0.0, 3.0], [4.0, 4.0, 1.0], [1.0, 1.0, 4.0], [3.0, 3.0, 0.0]])
    rng_even, rng_odd = random.split(random.PRNGKey(2))
    free = kernels.swap_masks_per_walker(ALPHA, KT, G, rng_even, rng_odd, EVERY_PAIR)
    ref = _reference_masks(ALPHA, KT, G, rng_even, rng_odd, (), True)
    assert numpy.array_equal(free[0], ref[0]) and numpy.array_equal(free[1], ref[1])
    even, odd = kernels.swap_masks_per_walker(ALPHA, KT, G, rng_even, rng_odd, ALLOWED)
    old_even, old_odd, raw_even, _ = _reference_masks(ALPHA, KT, G, rng_even, rng_odd, (0,), True)
    # walkers 0 and 1: the pair (0, 1) would swap and the other rule accepts the pair (1, 2)
    assert numpy.asarray(raw_even)[0, :2].all()
    assert numpy.asarray(old_odd)[1, :2].all() and not numpy.asarray(odd)[1, :2].any()
    assert numpy.array_equal(even, old_even) and not numpy.asarray(even)[0].any()
    swapped = np.logical_and(raw_even, ALLOWED[:, None])
    assert numpy.array_equal(odd, _odd_on(ALPHA, KT, G, rng_odd, swapped, True))
    # the pairs that do not touch an excluded replica keep the decisions of the unconstrained draws
    assert numpy.array_equal(numpy.asarray(even)[2], numpy.asarray(free[0])[2])


def _pairs(out, key):
    pairs = out[key].reshape(-1, 2)
    return {tuple(int(i) for i in p) for p in pairs if p[0] >= 0}


@pytest.mark.parametrize(
    "acceptance, excluded, allowed_pairs",
    [("logged", (0,), {1, 2}), ("current", (0,), {1, 2}), ("current", (2,), {0})],
)
def test_block_ladder_never_exchanges_an_excluded_replica(acceptance, excluded, allowed_pairs):
    cfg = _config("chignolin_lre", 1, re_exclude_replicas=excluded, re_acceptance=acceptance)
    method, out = _run(cfg)
    ok = {(p, p + 1) for p in allowed_pairs}
    assert _pairs(out, "epoch_xi_pairs") <= ok and _pairs(out, "epoch_si_pairs") <= ok
    attempted = method._replicas_exchange_state.attempted
    for p in range(3):
        assert (attempted[p] > 0) == (p in allowed_pairs), list(attempted)


@pytest.mark.parametrize(
    "acceptance, excluded, allowed_pairs",
    [("logged", (0,), {1}), ("current", (0,), {1}), ("current", (1,), set())],
)
def test_per_walker_ladder_never_exchanges_an_excluded_replica(acceptance, excluded, allowed_pairs):
    cfg = _config("ladder_perwalker", 1, re_exclude_replicas=excluded, re_acceptance=acceptance)
    method, out = _run(cfg)
    ok = {(p, p + 1) for p in allowed_pairs}
    assert _pairs(out, "epoch_xi_pairs") <= ok
    attempted = method._replicas_exchange_state.attempted
    for p in range(2):
        assert (attempted[p] > 0) == (p in allowed_pairs), list(attempted)
    changed = numpy.asarray(out["epoch_pw_changed"])
    for r in excluded:
        assert not changed[:, r].any(), "walkers of an excluded replica were exchanged"
    if not allowed_pairs:
        assert not changed.any()
