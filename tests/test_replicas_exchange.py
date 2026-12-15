# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Tests of bias replica exchange on exactly solvable Gaussian levels.

Level k has the potential U(x) = kappa0 x^2 / 2 plus the bias b_k(x) = kappa (x - c_k)^2 / 2 at
kT = 1, so its law is N(m_k, sigma^2) with m_k = kappa c_k / (kappa0 + kappa) and
sigma^2 = 1 / (kappa0 + kappa). Each level is propagated with the exact Ornstein-Uhlenbeck kernel
for that law (autocorrelation rho = 0.9 per step), so exchange moves are what couple the levels.

Statistical checks use batch means: the chain is cut into NBATCH batches that are much longer than
its correlation time (a few tens of steps), the batch means are treated as independent, and a
deviation is reported as a z-score with the standard error of their mean. A correct implementation
must stay within Z_MAX = 4 (two-sided p ~ 4e-4 for the Student t law with 29 degrees of freedom, per
statistic). Seeds are fixed, so the outcome is reproducible.
"""

from math import erfc, sqrt

import numpy
import pytest
from jax import numpy as np
from jax import random
from jax_md import dataclasses
from replicas_fakes import FakeContext, FakeMethod, generate_fake

from pysages.backends.contexts import JaxMDContext, JaxMDContextState
from pysages.colvars import Component
from pysages.methods import HarmonicBias
from pysages.replicas import core
from pysages.replicas.core import run_replicas
from pysages.replicas.exchange import BiasExchange, ExchangeState

KAPPA0, KAPPA = 1.0, 2.0
SIGMA = 1.0 / sqrt(KAPPA0 + KAPPA)
RHO = 0.9
NBATCH = 30
Z_MAX = 4.0
Z_FAIL = 10.0  # a broken exchange must be at least this far off
BURN = 500
TAIL = 0.15865525393145707  # P(Z > 1)


def _bias(centers):
    def bias_energy(k, xi):
        return 0.5 * KAPPA * (xi - centers[k]) ** 2

    return bias_energy


def _mean(c):
    return KAPPA * c / (KAPPA0 + KAPPA)


def _z(x, target):
    batches = numpy.asarray(x)[: len(x) // NBATCH * NBATCH].reshape(NBATCH, -1).mean(axis=1)
    return (batches.mean() - target) / (batches.std(ddof=1) / sqrt(NBATCH))


def _level_z(samples, centers):
    """Largest z-score over mean, variance and upper tail fraction, for each level."""
    out = []
    for k, c in enumerate(centers):
        x, m = samples[BURN:, k], _mean(c)
        out.append(
            max(
                abs(_z(x, m)),
                abs(_z((x - m) ** 2, SIGMA**2)),
                abs(_z(x > m + SIGMA, TAIL)),
            )
        )
    return numpy.array(out)


class _Sampling:
    """Coupling that records the position of every replica."""

    interval = 1

    def __init__(self, getter):
        self.getter, self.samples = getter, []

    def synchronize(self, replicas, timestep):
        self.samples.append([self.getter(s) for s in replicas.samplers])


class _Recording(BiasExchange):
    """Records the outcome of every attempted exchange."""

    outcomes = None

    def __call__(self, replicas, timestep=0):
        before = None if self.state is None else self.state.accepted.copy()
        attempted = None if self.state is None else self.state.attempted.copy()
        super().__call__(replicas, timestep)
        if self.outcomes is None:
            self.outcomes = []
        if before is None:
            before = numpy.zeros_like(self.state.accepted)
            attempted = numpy.zeros_like(self.state.attempted)
        for i in numpy.flatnonzero(self.state.attempted > attempted):
            self.outcomes.append(int(self.state.accepted[i] - before[i]))


class _AlwaysExchange:
    """Negative control: swaps every neighbour pair of the sweep parity."""

    def __init__(self, interval):
        self.interval, self.state, self.sweep = interval, None, 0

    def __call__(self, replicas, timestep):
        for i in range(self.sweep % 2, len(replicas) - 1, 2):
            replicas.swap(i, i + 1)
        self.sweep += 1


def _fake_levels(monkeypatch, centers, exchange, steps, seed=0):
    monkeypatch.setattr(core, "SamplingContext", FakeContext)
    args = [
        dict(mean=_mean(c), sigma=SIGMA, rho=RHO, seed=seed + k, x0=_mean(c))
        for k, c in enumerate(centers)
    ]
    sampling = _Sampling(lambda s: float(s.snapshot.positions[0]))
    run_replicas(
        [FakeMethod()] * len(centers),
        generate_fake,
        steps,
        coupling=sampling,
        exchange=exchange,
        context_args=args,
    )
    return numpy.array(sampling.samples)


@pytest.fixture(scope="module")
def two_levels():
    centers = [0.0, 1.5]
    exchange = _Recording(_bias(centers), 1.0, 1, seed=3)
    with pytest.MonkeyPatch.context() as mp:
        samples = _fake_levels(mp, centers, exchange, 60000, seed=10)
    return centers, exchange, samples


def test_levels_two(two_levels):
    centers, exchange, samples = two_levels
    z = _level_z(samples, centers)
    assert z.max() < Z_MAX, z
    assert exchange.state.sweep == 60000


def test_levels_four(monkeypatch):
    centers = [0.0, 0.6, 1.2, 1.8]
    exchange = BiasExchange(_bias(centers), 1.0, 1, seed=4)
    samples = _fake_levels(monkeypatch, centers, exchange, 40000, seed=20)
    z = _level_z(samples, centers)
    assert z.max() < Z_MAX, z
    labels = exchange.state.labels
    assert sorted(labels) == [0, 1, 2, 3] and not numpy.array_equal(labels, numpy.arange(4))
    assert (exchange.state.attempted > 10000).all()
    assert (exchange.state.accepted > 0).all()


def test_always_accept_control_fails(monkeypatch):
    centers = [0.0, 1.5]
    samples = _fake_levels(monkeypatch, centers, _AlwaysExchange(1), 60000, seed=10)
    z = _level_z(samples, centers)
    assert z.min() > Z_FAIL, z


def test_acceptance_matches_analytic(two_levels):
    centers, exchange, _ = two_levels
    # log A = -D with D ~ N(s^2 / 2, s^2), s^2 = 2 sigma^2 kappa^2 (c_0 - c_1)^2 (beta = 1), so
    # the mean acceptance E min(1, exp(-D)) is 2 Phi(-s / 2) = erfc(s / (2 sqrt(2))).
    s = sqrt(2) * SIGMA * KAPPA * abs(centers[0] - centers[1])
    expected = erfc(s / (2 * sqrt(2)))
    outcomes = numpy.array(exchange.outcomes, dtype=float)
    assert len(outcomes) == 30000  # only even sweeps attempt the single pair
    z = _z(outcomes, expected)
    assert abs(z) < Z_MAX, z
    assert 0.15 < expected < 0.3  # the point is informative: neither 0 nor 1
    assert numpy.isclose(exchange.acceptance_rates()[0], outcomes.mean())


# End to end on the jax-md backend


@dataclasses.dataclass
class _State:
    position: np.ndarray
    velocity: np.ndarray
    force: np.ndarray
    mass: np.ndarray
    rng: np.ndarray
    count: np.ndarray


def _generate_context(mean=0.0, sigma=1.0, rho=RHO, seed=0, **_):
    # The position is only updated on even steps. The snapshot (and the CV) of the jax-md backend
    # lags the integrator state by one step, so after an even number of steps both agree exactly
    # and the exchange acts on the configuration that is actually swapped.
    def init_fn(**kwargs):
        zeros = np.zeros((1, 3))
        state = _State(
            zeros + mean, zeros, zeros, np.ones((1,)), random.PRNGKey(seed), np.zeros(())
        )
        return JaxMDContextState(state, None)

    def step_fn(cs):
        s = cs.state
        key, sub = random.split(s.rng)
        x = (
            mean
            + rho * (s.position - mean)
            + np.sqrt(1 - rho**2) * sigma * random.normal(sub, (1, 3))
        )
        x = np.where(s.count % 2 == 0, x, s.position)
        return cs._replace(state=dataclasses.replace(s, position=x, rng=key, count=s.count + 1))

    return JaxMDContext(init_fn, step_fn, np.eye(3) * 10.0, 0.01)


def test_levels_jax_md_end_to_end():
    centers = [0.0, 1.5]
    exchange = BiasExchange(_bias(centers), 1.0, 2, seed=7)

    class Sampling:
        interval = 2

        def __init__(self):
            self.samples = []

        def synchronize(self, replicas, timestep):
            self.samples.append([float(numpy.ravel(x)[0]) for x in replicas.collective_variables()])

    sampling = Sampling()
    args = [dict(mean=_mean(c), sigma=SIGMA, seed=30 + k) for k, c in enumerate(centers)]
    methods = [HarmonicBias([Component([0], 0)], 1.0, 0.0) for _ in centers]
    res = run_replicas(
        methods,
        _generate_context,
        24000,
        coupling=sampling,
        exchange=exchange,
        context_args=args,
    )
    samples = numpy.array(sampling.samples)
    assert samples.shape == (12000, 2)
    z = _level_z(samples, centers)
    assert z.max() < Z_MAX, z
    assert res.exchange_state.accepted[0] > 100


def test_state_layout_and_determinism():
    centers = [0.0, 1.5, 3.0]
    positions = {0: 0.2, 1: 1.0, 2: 2.5}

    class Replicas:
        def __init__(self):
            self.swaps = []

        def __len__(self):
            return 3

        def collective_variables(self, cv=None):
            return [np.asarray([positions[k]]) for k in range(3)]

        def swap(self, i, j):
            self.swaps.append((i, j))

    runs = []
    for _ in range(2):
        replicas, exchange = Replicas(), BiasExchange(_bias(centers), 0.5, 1, seed=1)
        for t in range(6):
            exchange(replicas, t)
        runs.append((replicas.swaps, exchange.state))
    assert runs[0][0] == runs[1][0]
    state = runs[0][1]
    assert isinstance(state, ExchangeState) and state.sweep == 6
    # even sweeps try pair (0, 1), odd sweeps pair (1, 2)
    assert list(state.attempted) == [3, 3]
    assert state.labels.dtype.kind == "i" and sorted(state.labels) == [0, 1, 2]
    pairs = [p for p in runs[0][0]]
    assert all(p in [(0, 1), (1, 2)] for p in pairs)
    assert int(state.accepted.sum()) == len(pairs)


def test_custom_swap_hook():
    calls = []
    centers = [0.0, 1.5]

    class Replicas:
        def __len__(self):
            return 2

        def collective_variables(self, cv=None):
            return [np.asarray([5.0]), np.asarray([-5.0])]  # strongly favoured: log A > 0

    exchange = BiasExchange(_bias(centers), 1.0, 1, swap=lambda r, i, j: calls.append((i, j)))
    exchange(Replicas(), 1)
    assert calls == [(0, 1)] and list(exchange.state.labels) == [1, 0]


# Passes, observed values, closed-form acceptance, exclusions


class _ToySet:
    """Replica set that records swaps and has no collective variables."""

    def __init__(self, size):
        self.size, self.swaps = size, []

    def __len__(self):
        return self.size

    def collective_variables(self, cv=None):
        raise AssertionError("observe must replace collective_variables")

    def swap(self, i, j):
        self.swaps.append((i, j))


def _draws(key, n, passes):
    """The log of the uniform numbers of ``passes`` successive passes, and the final key."""
    out = []
    for _ in range(passes):
        key, sub = random.split(key)
        out.append(numpy.asarray(np.log(random.uniform(sub, (n,)))))
    return out, key


def _descending(i, j, v_i, v_j):
    return 100.0 * (v_i - v_j)  # accepted if the lower level holds the larger value


def test_both_passes_chain_values_between_passes():
    # Four levels with values [3, 1, 2, 0]. The even pass accepts (0, 1) and (2, 3), leaving the
    # values [1, 3, 0, 2] at the levels. The odd pass then sees 3 at level 1 and 0 at level 2 and
    # accepts (1, 2); with the original values 1 and 2 it would be rejected.
    replicas = _ToySet(4)
    seen = []

    def log_acceptance(i, j, v_i, v_j):
        seen.append((i, j, v_i, v_j))
        return _descending(i, j, v_i, v_j)

    exchange = BiasExchange(
        None, 1.0, 1, seed=3, passes="both", observe=lambda r: [3, 1, 2, 0],
        log_acceptance=log_acceptance,
    )  # fmt: skip
    exchange(replicas, 1)
    assert replicas.swaps == [(0, 1), (2, 3), (1, 2)]
    assert seen == [(0, 1, 3, 1), (2, 3, 2, 0), (1, 2, 3, 0)]
    state = exchange.state
    assert list(state.attempted) == [1, 1, 1] and list(state.accepted) == [1, 1, 1]
    assert list(state.labels) == [1, 3, 0, 2]  # replica trajectory sitting at each level
    _, key = _draws(random.PRNGKey(3), 3, 2)
    assert numpy.array_equal(state.key, key)


def test_both_passes_reproduce_the_documented_random_numbers():
    key = random.PRNGKey(11)
    (even, odd), final = _draws(key, 3, 2)
    values = [0.0, 0.0, 0.0, 0.0]
    # Accept the pair exactly when the odd/even parity of its index selects it: place the
    # threshold 0.1 above the draw for pairs 0 and 2 (even pass) and below it for pair 1.
    margins = {0: 0.1, 1: -0.1, 2: 0.1}
    calls = []

    def log_acceptance(i, j, v_i, v_j):
        calls.append(i)
        draws = even if len(calls) <= 2 else odd
        return draws[i] + margins[i]

    exchange = BiasExchange(
        None, 1.0, 1, passes="both", observe=lambda r: values, log_acceptance=log_acceptance
    )
    exchange.state = exchange._initial_state(4)._replace(key=key)
    replicas = _ToySet(4)
    exchange(replicas, 1)
    assert calls == [0, 2, 1]
    assert replicas.swaps == [(0, 1), (2, 3)]
    assert list(exchange.state.attempted) == [1, 1, 1] and list(exchange.state.accepted) == [
        1,
        0,
        1,
    ]
    assert numpy.array_equal(exchange.state.key, final)


def test_both_passes_do_not_use_the_sweep_parity():
    replicas = _ToySet(3)
    exchange = BiasExchange(
        None, 1.0, 1, passes="both", observe=lambda r: [1, 0, 1],
        log_acceptance=lambda i, j, a, b: 1e3,
    )  # fmt: skip
    for sweep in range(3):
        exchange(replicas, sweep)
    assert list(exchange.state.attempted) == [3, 3] and exchange.state.sweep == 3
    assert replicas.swaps[:2] == [(0, 1), (1, 2)]


def test_alternate_with_hooks_uses_one_parity_per_call():
    replicas = _ToySet(4)
    exchange = BiasExchange(
        None, 1.0, 1, observe=lambda r: [0, 0, 0, 0], log_acceptance=lambda i, j, a, b: 1e3
    )
    exchange(replicas, 1)
    exchange(replicas, 2)
    assert replicas.swaps == [(0, 1), (2, 3), (1, 2)]


def test_log_acceptance_compares_float32_against_float64():
    # log_a is the float32 rounding of the first draw. In float64 it lies above the draw when the
    # rounding went up (accept) and below when it went down (reject); a comparison in float32
    # would never accept.
    outcomes = set()
    for seed in range(12):
        (log_u,), _ = _draws(random.PRNGKey(seed), 1, 1)
        value = np.asarray(log_u[0], dtype=np.float32)
        expected = bool(numpy.float64(value) > log_u[0])
        replicas = _ToySet(2)
        exchange = BiasExchange(
            None, 1.0, 1, passes="both", observe=lambda r: [0.0, 0.0],
            log_acceptance=lambda i, j, a, b, v=value: v,
        )  # fmt: skip
        exchange.state = exchange._initial_state(2)._replace(key=random.PRNGKey(seed))
        exchange(replicas, 1)
        assert (len(replicas.swaps) > 0) == expected
        outcomes.add(expected)
    assert outcomes == {True, False}


def test_default_observe_and_bias_energy_still_work_in_both_mode():
    class Replicas(_ToySet):
        def collective_variables(self, cv=None):
            return [np.asarray([5.0]), np.asarray([-5.0])]

    replicas = Replicas(2)
    exchange = BiasExchange(_bias([0.0, 1.5]), 1.0, 1, passes="both")
    exchange(replicas, 1)
    assert replicas.swaps == [(0, 1)] and list(exchange.state.attempted) == [1]


def test_exclude_skips_pairs_without_changing_the_draws():
    replicas = _ToySet(4)
    calls = []

    def log_acceptance(i, j, a, b):
        calls.append(i)
        return 1e3

    exchange = BiasExchange(
        None, 1.0, 1, passes="both", observe=lambda r: [0] * 4, log_acceptance=log_acceptance,
        exclude=[1],
    )  # fmt: skip
    exchange(replicas, 1)
    assert calls == [2] and replicas.swaps == [(2, 3)]
    assert list(exchange.state.attempted) == [0, 0, 1]


def test_validation():
    with pytest.raises(ValueError):
        BiasExchange(None, 1.0, 1)
    with pytest.raises(ValueError):
        BiasExchange(lambda k, x: 0.0, 1.0, 1, passes="three")
