# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

import importlib
from functools import partial

import jax
import numpy
import openmm_dlext as dlext
from jax import jit
from jax import numpy as np
from jax.dlpack import from_dlpack
from jax.lax import cond
from openmm_dlext import ContextView, DeviceType, Force

from pysages.backends.core import SamplingContext
from pysages.backends.snapshot import (
    Box,
    HelperMethods,
    Snapshot,
    SnapshotMethods,
    build_data_querier,
)
from pysages.backends.snapshot import restore as _restore
from pysages.backends.snapshot import restore_vm as _restore_vm
from pysages.typing import Callable
from pysages.utils import check_device_array, copy, identity, try_import

openmm = try_import("openmm", "simtk.openmm")
unit = try_import("openmm.unit", "simtk.unit")


class _HostCapsule:
    """Expose the OpenMM plugin's CPU DLPack capsule to NumPy."""

    def __init__(self, capsule):
        self.capsule = capsule

    def __dlpack__(self):
        return self.capsule


def _host_view(capsule):
    if not hasattr(numpy, "from_dlpack"):
        raise RuntimeError("OpenMM on CPU requires NumPy 1.22 or later for live engine buffers")
    if not hasattr(capsule, "__dlpack__"):
        capsule = _HostCapsule(capsule)
    return numpy.from_dlpack(capsule)


class Sampler:
    def __init__(self, context, sampling_method, callback: Callable, *, once_per_step=False):
        force = Force()
        force.add_to(context)  # OpenMM will handle the lifetime of the force

        self.context = context
        self.view = force.view(context)

        initial_snapshot = self._take_snapshot()
        helpers, restore, bias = build_helpers(self.view, sampling_method)
        bias = partial(bias, sync_backend=self.view.synchronize)
        _, initialize, method_update = sampling_method.build(initial_snapshot, helpers)

        self.callback = callback
        self.snapshot = initial_snapshot
        self.state = initialize()
        self._restore = restore
        last_step = None
        state_before_step = None

        def update(timestep=0):
            nonlocal last_step, state_before_step
            if once_per_step:
                # Some DLExt CUDA builds pass a constant callback timestamp.
                timestep = context.getStepCount()
            repeated = once_per_step and timestep == last_step
            if once_per_step and not repeated:
                state_before_step = self.state
                last_step = timestep
            # CUDA can retry a force evaluation without advancing the integrator.
            # Recompute on the current engine buffers with the same pre-step RNG and state.
            pre_step = state_before_step if repeated else self.state
            self.state = method_update(self.snapshot, pre_step)
            bias(self.snapshot, self.state)
            if self.callback and not repeated:
                self.callback(self.snapshot, self.state, timestep)

        def run(step, timesteps):
            nonlocal last_step, state_before_step
            try:
                return step(timesteps)
            finally:
                # A coupling or restore can replace sampler state between calls to step().
                last_step = state_before_step = None

        self.run = run
        force.set_callback_in(context, update)

    def restore(self, prev_snapshot):
        self._restore(self.snapshot, prev_snapshot)

    def take_snapshot(self):
        return copy(self.snapshot)

    def take_exchange_state(self):
        """Read positions and velocities in OpenMM's particle order."""
        state = self.context.getState(getPositions=True, getVelocities=True)
        return (
            state.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
            state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
        )

    def restore_exchange_state(self, state):
        """Replace the particle state while retaining the receiving integrator."""
        positions, velocities = state
        # The native setters maintain atom order, periodic offsets and the
        # mixed-precision coordinate correction that the raw buffers omit.
        self.context.setPositions(unit.Quantity(positions, unit.nanometer))
        self.context.setVelocities(unit.Quantity(velocities, unit.nanometer / unit.picosecond))

    def _take_snapshot(self):
        context = self.context
        context_view = self.view
        on_gpu = is_on_gpu(context_view)
        # JAX may copy unaligned CPU buffers. Keep host views of those live engine
        # buffers and let the JAX update read them on each invocation.
        view = from_dlpack if on_gpu else _host_view

        positions = view(dlext.positions(context_view))
        forces = view(dlext.forces(context_view))
        ids = view(dlext.atom_ids(context_view))

        velocities = view(dlext.velocities(context_view))
        if on_gpu:
            vel_mass = velocities
            check_device_array(positions)
        else:
            inverse_masses = view(dlext.inverse_masses(context_view))
            vel_mass = (velocities, inverse_masses.reshape((-1, 1)))

        box_vectors = context.getSystem().getDefaultPeriodicBoxVectors()
        a = box_vectors[0].value_in_unit(unit.nanometer)
        b = box_vectors[1].value_in_unit(unit.nanometer)
        c = box_vectors[2].value_in_unit(unit.nanometer)
        H = ((a[0], b[0], c[0]), (a[1], b[1], c[1]), (a[2], b[2], c[2]))
        origin = (0.0, 0.0, 0.0)
        dt = context.getIntegrator().getStepSize() / unit.picosecond

        return Snapshot(positions, vel_mass, forces, ids, Box(H, origin), dt)


def is_on_gpu(view: ContextView):
    return view.device_type() == DeviceType.GPU


def safe_divide(v, invm):
    return cond(invm[0] == 0, lambda x: v, lambda x: np.divide(v, x), invm)


def build_snapshot_methods(context, sampling_method):
    if is_on_gpu(context):

        def unpack(vel_mass):
            return vel_mass[:, :3], vel_mass[:, 3:]

        def indices(snapshot):
            return snapshot.ids.argsort()

        def masses(snapshot):
            return snapshot.vel_mass[:, 3:]

    else:
        unpack = identity

        def indices(snapshot):
            return snapshot.ids

        def masses(snapshot):
            _, invM = snapshot.vel_mass
            return jax.vmap(safe_divide)(1, invM)

    def positions(snapshot):
        return snapshot.positions

    def momenta(snapshot):
        V, invM = unpack(snapshot.vel_mass)
        return jax.vmap(safe_divide)(V, invM).flatten()

    return SnapshotMethods(jit(positions), jit(indices), jit(momenta), jit(masses))


def build_helpers(context, sampling_method):
    utils = importlib.import_module(".utils", package="pysages.backends")

    # Depending on the device being used we need to use either cupy or numpy
    # (or numba) to generate a view of jax's DeviceArrays
    if is_on_gpu(context):
        restore_vm = _restore_vm
        sync_forces, view = utils.cupy_helpers()

        @jit
        def adapt(biases):
            return np.int64(2**32 * biases.T)

        def host_bias(biases):
            return view(biases.block_until_ready())

    else:
        adapt = identity
        view = utils.view
        # `numpy.asarray` of a jax CPU array waits for it and does not copy
        host_bias = numpy.asarray

        def restore_vm(view, snapshot, prev_snapshot):
            # TODO: Check if we can omit modifying the masses
            # (in general the masses are unlikely to change)
            velocities = view(snapshot.vel_mass[0])
            masses = view(snapshot.vel_mass[1])
            velocities[:] = view(prev_snapshot.vel_mass[0])
            masses[:] = view(prev_snapshot.vel_mass[1])

        def sync_forces():
            pass

    # The force buffer lives as long as the context, so its view is built once.
    force_view = utils.cached_view(view)

    # Methods may set ``_has_physical_bias = False`` on unbiased replicas (e.g. alpha == 1
    # without active restraints or external force) to skip the GPU force-buffer sync.
    if not getattr(sampling_method, "_has_physical_bias", True):

        def bias(snapshot, state, sync_backend):
            """Unbiased replica: physical bias is identically zero."""
            return

    else:

        def bias(snapshot, state, sync_backend):
            """Adds the computed bias to the forces."""
            if state.bias is None:
                return
            # Forces may be computed asynchronously on the GPU, so we need to
            # synchronize them before applying the bias.
            sync_backend()
            forces = force_view(snapshot.forces)
            forces += host_bias(adapt(state.bias))
            sync_forces()

    def dimensionality():
        return 3  # all OpenMM simulations boxes are 3-dimensional

    snapshot_methods = build_snapshot_methods(context, sampling_method)
    flags = sampling_method.snapshot_flags
    restore = partial(_restore, view, restore_vm=restore_vm)
    helpers = HelperMethods(build_data_querier(snapshot_methods, flags), dimensionality)

    return helpers, restore, bias


def check_integrator(context):
    integrator = context.getIntegrator()
    if isinstance(integrator, openmm.VariableLangevinIntegrator) or isinstance(
        integrator, openmm.VariableVerletIntegrator
    ):
        raise ValueError("Variable step size integrators are not supported")


def bind(
    sampling_context: SamplingContext, callback: Callable, *, openmm_once_per_step=False, **kwargs
):
    # For OpenMM we need to store a Simulation object as the context,
    simulation = sampling_context.context
    context = simulation.context
    check_integrator(context)
    sampling_method = sampling_context.method
    sampler = Sampler(context, sampling_method, callback, once_per_step=openmm_once_per_step)
    sampling_context.run = (
        partial(sampler.run, simulation.step) if openmm_once_per_step else simulation.step
    )
    return sampler
