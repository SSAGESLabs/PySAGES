# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
The cached view used by the OpenMM backend to add the bias to the engine forces.
"""

import jax
import numpy
import pytest
from jax import numpy as np

from pysages.backends.utils import cached_view, view


def _engine_buffer(n):
    """A 64-byte aligned host buffer seen by jax without a copy, like an engine force array."""
    raw = numpy.zeros(n * 3 + 8)
    offset = (-raw.__array_interface__["data"][0] % 64) // 8
    end = offset + n * 3
    buffer = raw[offset:end].reshape(n, 3)
    array = jax.dlpack.from_dlpack(buffer)
    assert array.unsafe_buffer_pointer() == buffer.__array_interface__["data"][0]
    return buffer, array


def test_writes_reach_the_buffer_and_the_view_is_reused():
    calls = []

    def counting_view(array):
        calls.append(1)
        return view(array)

    buffer, forces = _engine_buffer(5)
    force_view = cached_view(counting_view)
    bias = np.arange(15.0).reshape(5, 3)
    for _ in range(3):
        f = force_view(forces)
        f += numpy.asarray(bias)
    assert numpy.array_equal(buffer, 3 * numpy.arange(15.0).reshape(5, 3))
    assert len(calls) == 1


def test_a_new_buffer_gets_a_new_view():
    force_view = cached_view(view)
    buffer_a, forces_a = _engine_buffer(4)
    buffer_b, forces_b = _engine_buffer(4)
    force_view(forces_a)[...] += 1.0
    force_view(forces_b)[...] += 2.0
    force_view(forces_a)[...] += 1.0
    assert numpy.all(buffer_a == 2.0) and numpy.all(buffer_b == 2.0)
    _, forces_c = _engine_buffer(6)
    assert force_view(forces_c).shape == (6, 3)


@pytest.fixture
def openmm_cpu_simulation():
    openmm = pytest.importorskip("openmm")
    pytest.importorskip("openmm_dlext")
    from openmm import app

    def generate(replica=0, stochastic=False):
        system = openmm.System()
        system.addParticle(12.0)
        if stochastic:
            integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
            integrator.setRandomNumberSeed(75 + replica)
        else:
            integrator = openmm.VerletIntegrator(0.002)
        platform = openmm.Platform.getPlatformByName("CPU")
        simulation = app.Simulation(app.Topology(), system, integrator, platform, {"Threads": "1"})
        simulation.context.setPositions([[0.1 + replica, 0.2, 0.3]])
        simulation.context.setVelocities([[0.0, 0.0, 0.0]])
        return simulation

    return generate


def _bias():
    from pysages.colvars import Component
    from pysages.methods import HarmonicBias

    return HarmonicBias([Component([0], 0)], 3.0, 0.5)


def test_openmm_cpu_bias_and_live_snapshot(openmm_cpu_simulation):
    from openmm import unit

    from pysages.backends.core import SamplingContext

    context = SamplingContext(_bias(), openmm_cpu_simulation)
    initial = context.sampler.take_snapshot().positions
    context.run(10)
    state = context.context.context.getState(getPositions=True)
    actual = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    numpy.testing.assert_array_equal(context.sampler.snapshot.positions, actual)
    assert actual[0, 0] > initial[0, 0]
    numpy.testing.assert_array_equal(actual[0, 1:], initial[0, 1:])


def test_openmm_force_retry_reuses_pre_step_state(openmm_cpu_simulation, monkeypatch):
    from openmm import unit

    from pysages.backends import openmm as backend
    from pysages.backends.core import SamplingContext

    simulation = openmm_cpu_simulation()
    step = simulation.step
    evaluated_forces = []
    force_type = backend.Force

    class ForceWithConstantTimestamp:
        def __init__(self):
            self.force = force_type()
            self.add_to = self.force.add_to
            self.view = self.force.view

        def set_callback_in(self, context, callback):
            self.force.set_callback_in(context, lambda _step: callback(0))

    monkeypatch.setattr(backend, "Force", ForceWithConstantTimestamp)

    def step_with_retry(timesteps):
        for _ in range(2):
            state = simulation.context.getState(getForces=True)
            forces = state.getForces(asNumpy=True)
            evaluated_forces.append(forces.value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
        step(timesteps)

    simulation.step = step_with_retry
    calls = []
    context = SamplingContext(
        _bias(),
        lambda: simulation,
        lambda _snapshot, state, timestep: calls.append((int(state.ncalls), timestep)),
        openmm_once_per_step=True,
    )
    context.run(2)
    context.run(2)

    assert calls == [(1, 0), (2, 1), (3, 2), (4, 3)]
    assert context.sampler.state.ncalls == simulation.currentStep == 4
    assert numpy.any(evaluated_forces[0])
    numpy.testing.assert_array_equal(evaluated_forces[0], evaluated_forces[1])
    numpy.testing.assert_array_equal(evaluated_forces[2], evaluated_forces[3])


def test_openmm_cpu_native_restart_preserves_dynamics(openmm_cpu_simulation):
    from pysages.replicas import BiasExchange, ReplicasResult, run_replicas

    methods = [_bias(), _bias()]
    args = [dict(replica=i, stochastic=True) for i in range(2)]
    checkpoints = {}

    def observe(replicas, timestep, exchange_state):
        assert exchange_state.sweep == timestep // 10
        for context in replicas.contexts:
            assert context.context.currentStep == timestep
        checkpoints[timestep] = (
            ReplicasResult(
                methods, replicas.states, None, replicas.snapshots(), timestep, exchange_state
            ),
            [context.context.context.createCheckpoint() for context in replicas.contexts],
        )

    def exchange():
        return BiasExchange(lambda _k, _x: 0.0, 1.0, 10, passes="both")

    uninterrupted = run_replicas(
        methods,
        openmm_cpu_simulation,
        20,
        exchange=exchange(),
        context_args=args,
        checkpoint_interval=10,
        checkpoint_observer=observe,
    )
    saved, native = checkpoints[10]

    def restore(context, index):
        context.context.context.loadCheckpoint(native[index])
        assert context.context.currentStep == 10

    resumed = run_replicas(
        saved,
        openmm_cpu_simulation,
        10,
        exchange=exchange(),
        context_args=args,
        restore_native=restore,
    )
    assert resumed.timestep == uninterrupted.timestep == 20
    numpy.testing.assert_array_equal(resumed.exchange_state.key, uninterrupted.exchange_state.key)
    numpy.testing.assert_array_equal(resumed.exchange_state.accepted, [2])
    for left, right in zip(resumed.snapshots, uninterrupted.snapshots):
        numpy.testing.assert_array_equal(left.positions, right.positions)
        numpy.testing.assert_array_equal(left.vel_mass[0], right.vel_mass[0])
