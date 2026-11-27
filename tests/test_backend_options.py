# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Binding options of the backends (``jit_compile`` of JAX MD) given to ``pysages.run`` and
``run_replicas`` reach the binding of the method; the other keyword arguments reach the backend
``run`` function.
"""

import jax
import pytest
from test_replicas_core import generate_context

import pysages
from pysages.backends import split_bind_options
from pysages.colvars import Component
from pysages.methods import HarmonicBias
from pysages.replicas.core import run_replicas


def spying_method(seen):
    """A harmonic bias that records whether its update is traced by the backend."""

    class Spy(HarmonicBias):
        def build(self, snapshot, helpers, *args, **kwargs):
            snapshot, initialize, update = super().build(snapshot, helpers, *args, **kwargs)

            def spy(snapshot, state):
                seen.append(isinstance(snapshot.positions, jax.core.Tracer))
                return update(snapshot, state)

            return snapshot, initialize, spy

    return Spy([Component([0], 0)], 1.0, 0.5)


def test_split_bind_options():
    bind, rest = split_bind_options({"jit_compile": False, "other": 1})
    assert bind == {"jit_compile": False} and rest == {"other": 1}
    assert split_bind_options({}) == ({}, {})


@pytest.mark.parametrize("jit_compile", [True, False])
def test_run_gives_jit_compile_to_the_jax_md_binding(jit_compile):
    seen = []
    pysages.run(spying_method(seen), generate_context, 3, jit_compile=jit_compile)
    assert seen and all(traced == jit_compile for traced in seen)


def test_default_is_compiled():
    seen = []
    pysages.run(spying_method(seen), generate_context, 3)
    assert seen and all(seen)


@pytest.mark.parametrize("jit_compile", [True, False])
def test_run_replicas_gives_jit_compile_to_every_replica(jit_compile):
    seen = []
    method = spying_method(seen)
    result = run_replicas(
        [method, method], generate_context, 4, context_args={}, jit_compile=jit_compile
    )
    assert len(result.states) == 2
    assert seen and all(traced == jit_compile for traced in seen)


def test_the_options_are_not_given_to_the_context_generator():
    """``init_fn`` of the simulation does not receive the binding options."""
    received = []

    def generator(**kwargs):
        context = generate_context(**kwargs)
        init_fn = context.init_fn

        def init(**init_kwargs):
            received.append(init_kwargs)
            return init_fn(**init_kwargs)

        return context._replace(init_fn=init)

    pysages.run(spying_method([]), generator, 2, jit_compile=False)
    assert received and all("jit_compile" not in kwargs for kwargs in received)
