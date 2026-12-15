# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Fake contexts for testing the replica layer without a molecular dynamics engine.

``FakeContext`` mirrors the ``SamplingContext`` interface. Its sampler keeps the configuration in
live mutable numpy buffers, ``restore`` writes through them in place and ``take_snapshot`` returns
copies, which is how some engines (e.g. OpenMM) behave. The dynamics is an exact Ornstein-Uhlenbeck
propagator whose noise is read from a fixed table indexed by a counter stored in the snapshot, so it
is deterministic given the snapshot.
"""

from functools import lru_cache
from typing import NamedTuple

import numpy
from jax import numpy as np

import pysages  # noqa: F401  (enables 64-bit precision)

TABLE_SIZE = 1 << 17


@lru_cache(maxsize=None)
def noise_table(seed):
    return numpy.random.default_rng(seed).standard_normal(TABLE_SIZE).tolist()


class FakeMethod:
    """Placeholder for a sampling method."""


class FakeState(NamedTuple):
    xi: np.ndarray


class FakeSnapshot:
    def __init__(self, positions, counter):
        self.positions = positions
        self.counter = counter


class FakeSpec:
    """Parameters of the Gaussian level: stationary law N(mean, sigma^2), autocorrelation rho."""

    def __init__(self, mean=0.0, sigma=1.0, rho=0.9, seed=0, x0=0.0):
        self.mean, self.sigma, self.rho, self.seed, self.x0 = mean, sigma, rho, seed, x0


def generate_fake(mean=0.0, sigma=1.0, rho=0.9, seed=0, x0=0.0, **_):
    return FakeSpec(mean, sigma, rho, seed, x0)


class FakeSampler:
    def __init__(self, spec, positions=None):
        self.spec = spec
        positions = numpy.full(1, spec.x0) if positions is None else positions
        self.snapshot = FakeSnapshot(positions, numpy.zeros(1, dtype=numpy.int64))
        self.state = FakeState(np.asarray(self.snapshot.positions.copy()))
        self.callback = None

    def take_snapshot(self):
        return FakeSnapshot(self.snapshot.positions.copy(), self.snapshot.counter.copy())

    def restore(self, prev):
        self.snapshot.positions[:] = prev.positions
        self.snapshot.counter[:] = prev.counter

    def advance(self, n):
        s, snap = self.spec, self.snapshot
        table = noise_table(s.seed)
        x, c = float(snap.positions[0]), int(snap.counter[0])
        amp = numpy.sqrt(1 - s.rho**2) * s.sigma
        for _ in range(n):
            x = s.mean + s.rho * (x - s.mean) + amp * table[c % TABLE_SIZE]
            c += 1
        snap.positions[0], snap.counter[0] = x, c
        self.state = FakeState(np.asarray(snap.positions.copy()))


class FakeContext:
    """Same constructor signature as ``pysages.backends.SamplingContext``."""

    backend_name = "fake"

    def __init__(self, method, context_generator, callback=None, context_args={}, **kwargs):
        self.context = context_generator(**context_args)
        self.method = method
        self.sampler = FakeSampler(self.context)

    def run(self, timesteps, **kwargs):
        self.sampler.advance(timesteps)

    def __enter__(self):
        return self.context

    def __exit__(self, *exc_info):
        return False
