# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

import numpy
from jax import jit
from jax import numpy as np
from jax import tree_util
from jax_md import dataclasses

from pysages.backends.core import BIND_OPTIONS, SamplingContext
from pysages.backends.snapshot import (
    Box,
    HelperMethods,
    Snapshot,
    SnapshotMethods,
    build_data_querier,
)
from pysages.typing import Callable
from pysages.utils import check_device_array, copy


class Sampler:
    def __init__(self, method_bundle, context_state, callback: Callable):
        initial_snapshot, initialize, method_update = method_bundle
        self.state = initialize()
        self.callback = callback
        self.context_state = context_state
        self.snapshot = initial_snapshot
        self.update = method_update

    def restore(self, prev_snapshot):
        """
        Restores the simulation from a snapshot given by `take_snapshot`. If the snapshot carries
        the integrator state (`extras["context_state"]`) it is installed as is, otherwise the
        positions (and velocities and forces, when the integrator has them) are written into the
        current integrator state.
        """
        prev_snapshot = tree_util.tree_map(_to_device, prev_snapshot)
        extras = prev_snapshot.extras
        if extras is not None and "context_state" in extras:
            context_state = extras["context_state"]
        else:
            state = self.context_state.state
            fields = dict(position=prev_snapshot.positions)
            if hasattr(state, "velocity"):
                fields["velocity"] = prev_snapshot.vel_mass[0]
            if hasattr(state, "force"):
                fields["force"] = prev_snapshot.forces
            context_state = self.context_state._replace(state=dataclasses.replace(state, **fields))
        self.context_state = context_state
        # The snapshot given to the method update keeps the structure it has during a run.
        self.snapshot = prev_snapshot._replace(extras=None)

    def take_snapshot(self):
        """
        Returns a copy of the snapshot of the current integrator state, which also carries the
        integrator state (random key, thermostat variables, ...) as `extras["context_state"]`.
        Note that `self.snapshot` is refreshed before each integration step, so it trails the
        integrator by one step.
        """
        snapshot = update_snapshot(self.snapshot, self.context_state.state)
        return copy(snapshot._replace(extras={"context_state": self.context_state}))


def _to_device(x):
    return np.asarray(x) if isinstance(x, numpy.ndarray) else x


def take_snapshot(state, box, dt):
    dims = box.shape[0]
    positions = state.position
    forces = getattr(state, "force", state.position)
    ids = np.arange(len(positions))
    velocities = getattr(state, "velocity", state.position)
    masses = state.mass.reshape(-1, 1)
    vel_mass = (velocities, masses)
    origin = tuple(0.0 for _ in range(dims))

    check_device_array(positions)  # currently, we only support `DeviceArray`s

    return Snapshot(positions, vel_mass, forces, ids, Box(box, origin), dt)


def update_snapshot(snapshot, state):
    _, masses = snapshot.vel_mass
    positions = state.position
    vel_mass = (state.velocity, masses)
    forces = state.force
    return snapshot._replace(positions=positions, vel_mass=vel_mass, forces=forces)


def build_snapshot_methods(context, sampling_method):
    def indices(snapshot):
        return snapshot.ids

    def masses(snapshot):
        _, M = snapshot.vel_mass
        return M

    def positions(snapshot):
        return snapshot.positions

    def momenta(snapshot):
        V, M = snapshot.vel_mass
        return (V * M).flatten()

    return SnapshotMethods(positions, indices, jit(momenta), masses)


def build_helpers(context, sampling_method):
    def dimensionality():
        return context.box.shape[0]

    snapshot_methods = build_snapshot_methods(context, sampling_method)
    flags = sampling_method.snapshot_flags
    helpers = HelperMethods(build_data_querier(snapshot_methods, flags), dimensionality)

    return helpers


def build_runner(context, sampler, jit_compile=True):
    step_fn = context.step_fn

    def _step(sampling_context_state, snapshot, sampler_state):
        context_state = sampling_context_state.state
        snapshot = update_snapshot(snapshot, context_state)
        sampling_context_state = step_fn(sampling_context_state)  # jax_md simulation step
        sampler_state = sampler.update(snapshot, sampler_state)  # pysages update
        if sampler_state.bias is not None:  # bias the simulation
            context_state = sampling_context_state.state
            biased_forces = context_state.force + sampler_state.bias
            context_state = dataclasses.replace(context_state, force=biased_forces)
            sampling_context_state = sampling_context_state._replace(state=context_state)
        return sampling_context_state, snapshot, sampler_state

    step = jit(_step) if jit_compile else _step

    def run(timesteps):
        # TODO: Allow to optionally batch timesteps with `lax.fori_loop`
        for i in range(timesteps):
            context_state, snapshot, state = step(
                sampler.context_state, sampler.snapshot, sampler.state
            )
            sampler.context_state = context_state
            sampler.snapshot = snapshot
            sampler.state = state
            if sampler.callback:
                sampler.callback(sampler.snapshot, sampler.state, i)

    return run


def bind(sampling_context: SamplingContext, callback: Callable, **kwargs):
    context = sampling_context.context
    sampling_method = sampling_context.method
    init_kwargs = {key: value for key, value in kwargs.items() if key not in BIND_OPTIONS}
    context_state = context.init_fn(**init_kwargs)
    snapshot = take_snapshot(context_state.state, context.box, context.dt)
    helpers = build_helpers(context, sampling_method)
    method_bundle = sampling_method.build(snapshot, helpers)
    sampler = Sampler(method_bundle, context_state, callback)
    sampling_context.run = build_runner(
        context, sampler, jit_compile=kwargs.get("jit_compile", True)
    )
    return sampler
