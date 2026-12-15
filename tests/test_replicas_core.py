# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

import dill
import jax
import numpy
import pytest
from jax import numpy as np
from jax import random
from jax_md import dataclasses
from replicas_fakes import FakeContext, FakeMethod, generate_fake

import pysages
from pysages.backends.contexts import JaxMDContext, JaxMDContextState
from pysages.colvars import Component
from pysages.methods import HarmonicBias
from pysages.methods.utils import ReplicasConfiguration
from pysages.replicas import core
from pysages.replicas.core import ReplicaSet, ReplicasResult, run_replicas


@dataclasses.dataclass
class OUState:
    position: np.ndarray
    velocity: np.ndarray
    force: np.ndarray
    mass: np.ndarray
    rng: np.ndarray


def generate_context(rho=0.9, mean=0.0, sigma=1.0, seed=0, **_):
    """Jax-md context with an exact Ornstein-Uhlenbeck step (stationary law N(mean, sigma^2))."""

    def init_fn(**kwargs):
        zeros = np.zeros((1, 3))
        state = OUState(zeros, zeros, zeros, np.ones((1,)), random.PRNGKey(seed))
        return JaxMDContextState(state, None)

    def step_fn(cs):
        s = cs.state
        key, sub = random.split(s.rng)
        noise = random.normal(sub, s.position.shape)
        x = mean + rho * (s.position - mean) + np.sqrt(1 - rho**2) * sigma * noise
        return cs._replace(state=dataclasses.replace(s, position=x, rng=key))

    return JaxMDContext(init_fn, step_fn, np.eye(3) * 10.0, 0.01)


def _method():
    return HarmonicBias([Component([0], 0)], 1.0, 0.5)


def _leaves_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(numpy.array_equal(x, y) for x, y in zip(la, lb))


# Aliasing of live snapshot views


def _naive_swap(ctx_i, ctx_j):
    snap_i, snap_j = ctx_i.sampler.snapshot, ctx_j.sampler.snapshot
    ctx_i.sampler.restore(snap_j)
    ctx_j.sampler.restore(snap_i)


def _fake_pair():
    args = [dict(x0=1.0, seed=0), dict(x0=2.0, seed=1)]
    ctxs = [FakeContext(FakeMethod(), generate_fake, None, a) for a in args]
    ctxs[0].sampler.snapshot.counter[:] = 3
    ctxs[1].sampler.snapshot.counter[:] = 7
    return ctxs


def _positions(replicas):
    return [float(c.sampler.snapshot.positions[0]) for c in replicas.contexts]


def test_naive_live_view_swap_duplicates():
    ctxs = _fake_pair()
    _naive_swap(*ctxs)
    assert [float(c.sampler.snapshot.positions[0]) for c in ctxs] == [2.0, 2.0]


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_swap_through_copies_exchanges(order):
    replicas = ReplicaSet(_fake_pair())
    replicas.swap(*order)
    assert _positions(replicas) == [2.0, 1.0]
    assert [int(c.sampler.snapshot.counter[0]) for c in replicas.contexts] == [7, 3]


def test_openmm_swap_exchanges_only_native_particle_state():
    contexts = _fake_pair()
    states = [(1, 3), (2, 4)]
    for index, context in enumerate(contexts):
        sampler = context.sampler
        context.backend_name = "openmm"
        sampler.take_exchange_state = lambda i=index: states[i]
        sampler.restore_exchange_state = lambda state, i=index: states.__setitem__(i, state)

    replicas = ReplicaSet(contexts)
    replicas.swap(0, 1)

    assert states == [(2, 4), (1, 3)]
    assert _positions(replicas) == [1.0, 2.0]
    assert [int(c.sampler.snapshot.counter[0]) for c in replicas.contexts] == [3, 7]


def test_snapshots_are_copies():
    replicas = ReplicaSet(_fake_pair())
    snaps = replicas.snapshots()
    snaps[0].positions[0] = 99.0
    assert _positions(replicas) == [1.0, 2.0]


# Swap on the jax-md backend


def test_swap_jax_md():
    methods = [_method(), _method()]
    args = [dict(mean=5.0, seed=1), dict(mean=-5.0, seed=2)]
    replicas = ReplicaSet.create(methods, generate_context, args)
    replicas.advance(50)
    cs0, cs1 = (s.context_state for s in replicas.samplers)
    xi = [s.state.xi for s in replicas.samplers]
    pos = [s.snapshot.positions for s in replicas.samplers]

    replicas.swap(0, 1)
    new0, new1 = (s.context_state for s in replicas.samplers)
    assert numpy.array_equal(new0.state.position, cs1.state.position)
    assert numpy.array_equal(new0.state.rng, cs1.state.rng)
    assert numpy.array_equal(new1.state.position, cs0.state.position)
    assert numpy.array_equal(new1.state.rng, cs0.state.rng)
    s0, s1 = replicas.samplers
    assert numpy.array_equal(s0.snapshot.positions, pos[1])
    assert numpy.array_equal(s1.snapshot.positions, pos[0])
    # the method states stay with their level
    assert numpy.array_equal(s0.state.xi, xi[0]) and numpy.array_equal(s1.state.xi, xi[1])

    # dynamics continues from the swapped configurations, with the level's own dynamics
    step0, step1 = (c.context.step_fn for c in replicas.contexts)
    expected0, expected1 = step0(cs1), step1(cs0)
    replicas.advance(1)
    # eager reference versus the jitted step: equal up to rounding
    for sampler, expected in ((s0, expected0), (s1, expected1)):
        assert numpy.allclose(
            sampler.context_state.state.position, expected.state.position, rtol=1e-12, atol=0
        )
        assert numpy.array_equal(sampler.context_state.state.rng, expected.state.rng)


def test_collective_variables_follow_the_integrator_jax_md():
    replicas = ReplicaSet.create([_method()], generate_context, [dict(mean=3.0, seed=4)])
    replicas.advance(5)
    (sampler,) = replicas.samplers
    live = sampler.context_state.state.position
    assert not numpy.array_equal(sampler.snapshot.positions, live)
    (x,) = replicas.collective_variables(lambda s: s.positions)
    assert numpy.array_equal(x, live)


# Equivalence with a single replica


class _NoCoupling:
    def __init__(self, interval):
        self.interval = interval
        self.calls = []

    def synchronize(self, replicas, timestep):
        self.calls.append(timestep)


@pytest.mark.parametrize("interval", [None, 5, 7])
def test_single_replica_matches_run(interval):
    steps = 20
    ref = pysages.run(_method(), generate_context, steps, context_args={})
    coupling = None if interval is None else _NoCoupling(interval)
    res = run_replicas([_method()], generate_context, steps, coupling=coupling)
    assert res.timestep == steps
    assert _leaves_equal(res.states, ref.states)
    assert _leaves_equal(res.snapshots[0].positions, ref.snapshots[0].positions)
    assert _leaves_equal(res.snapshots[0].vel_mass, ref.snapshots[0].vel_mass)
    if interval is not None:
        assert coupling.calls == list(range(interval, steps + 1, interval))


def test_coupling_and_exchange_events(monkeypatch):
    seen = []

    class Recorder:
        def __init__(self, name, interval):
            self.name, self.interval, self.state = name, interval, None

        def synchronize(self, replicas, timestep):
            seen.append((timestep, self.name))

        def __call__(self, replicas, timestep):
            seen.append((timestep, self.name))

    monkeypatch.setattr(core, "SamplingContext", FakeContext)

    def checkpoint(replicas, timestep, exchange_state):
        assert len(replicas.contexts) == 2
        assert exchange_state is None
        seen.append((timestep, "checkpoint"))

    run_replicas(
        [FakeMethod()] * 2,
        generate_fake,
        12,
        coupling=Recorder("c", 4),
        exchange=Recorder("e", 6),
        checkpoint_interval=6,
        checkpoint_observer=checkpoint,
    )
    assert seen == [
        (4, "c"),
        (6, "e"),
        (6, "checkpoint"),
        (8, "c"),
        (12, "c"),
        (12, "e"),
        (12, "checkpoint"),
    ]


# Restart, pickling and argument checks


def _fake_run(monkeypatch, steps, exchange, previous=None):
    monkeypatch.setattr(core, "SamplingContext", FakeContext)
    methods = previous if previous is not None else [FakeMethod(), FakeMethod()]
    args = [dict(mean=0.0, seed=1, x0=2.0), dict(mean=1.0, seed=2, x0=-1.0)]
    return run_replicas(methods, generate_fake, steps, exchange=exchange, context_args=args)


def _exchange():
    from pysages.replicas.exchange import BiasExchange

    return BiasExchange(lambda k, x: 0.5 * 2.0 * (x - 0.5 * k) ** 2, 1.0, 3, seed=5)


def test_restart_is_bitwise(monkeypatch):
    # The fake dynamics is deterministic given the snapshot (position and noise counter) and
    # method state. The jax-md backend would not do: its restore does not reach the integrator.
    full = _fake_run(monkeypatch, 60, _exchange())
    first = _fake_run(monkeypatch, 30, _exchange())
    second = run_replicas(
        first,
        generate_fake,
        30,
        exchange=_exchange(),
        context_args=[dict(mean=0.0, seed=1), dict(mean=1.0, seed=2)],
    )
    assert second.timestep == full.timestep == 60
    assert int(first.exchange_state.sweep) == 10 and int(full.exchange_state.sweep) == 20
    for a, b in zip(full.snapshots, second.snapshots):
        assert numpy.array_equal(a.positions, b.positions)
        assert numpy.array_equal(a.counter, b.counter)
    assert _leaves_equal(full.states, second.states)
    assert _leaves_equal(full.exchange_state, second.exchange_state)


def test_result_roundtrips_with_dill():
    methods = [_method(), _method()]
    args = [dict(mean=1.0, seed=1), dict(mean=-1.0, seed=2)]
    res = run_replicas(methods, generate_context, 6, exchange=_exchange(), context_args=args)
    back = dill.loads(dill.dumps(res))
    assert isinstance(back, ReplicasResult) and back.timestep == 6
    assert _leaves_equal(back.states, res.states)
    assert _leaves_equal(back.exchange_state, res.exchange_state)
    for a, b in zip(back.snapshots, res.snapshots):
        assert numpy.array_equal(a.positions, b.positions)


def test_mismatched_copies_raise():
    methods = [_method()] * 3
    with pytest.raises(ValueError):
        run_replicas(methods, generate_context, 1, config=ReplicasConfiguration(copies=2))
    with pytest.raises(ValueError):
        run_replicas(
            _method(),
            generate_context,
            1,
            config=ReplicasConfiguration(copies=2),
            context_args=[{}],
        )


def test_copies_replicate_a_single_method(monkeypatch):
    monkeypatch.setattr(core, "SamplingContext", FakeContext)
    res = run_replicas(
        _method(), generate_fake, 5, config=ReplicasConfiguration(copies=3), context_args={}
    )
    assert len(res.states) == 3 and len(res.methods) == 3


def test_executor_and_post_run_action(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(core, "SamplingContext", FakeContext)
    seen = []
    args = [dict(seed=1), dict(seed=2)]
    serial = run_replicas(
        [FakeMethod()] * 2, generate_fake, 10, context_args=args, post_run_action=lambda **a: None
    )
    pool = ReplicasConfiguration(executor=ThreadPoolExecutor(2))
    res = run_replicas(
        [FakeMethod()] * 2,
        generate_fake,
        10,
        context_args=args,
        config=pool,
        post_run_action=lambda **a: seen.append(a["context"]),
    )
    assert len(seen) == 2 and all(hasattr(c, "mean") for c in seen)
    assert _leaves_equal(res.states, serial.states)


# Gathering values and moving per-replica payloads


def test_gather_and_pair_swap_in_one_process():
    from types import SimpleNamespace

    contexts = [SimpleNamespace(payload={"k": np.asarray([float(k)]), "n": k}) for k in range(3)]
    replicas = ReplicaSet(contexts)
    assert replicas.gather([4, 5, 6]) == [4, 5, 6]

    def get(k):
        return contexts[k].payload

    def put(k, own, other):
        assert own is contexts[k].payload
        contexts[k].payload = other

    first = [c.payload for c in contexts]
    replicas.pair_swap(0, 2, get, put)
    assert contexts[0].payload is first[2] and contexts[2].payload is first[0]
    assert contexts[1].payload is first[1]
