# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Tests of the force clip and of the bias cap.

The force clip rescales the force field of the network, which is not a gradient wherever the clip
is active. The bias cap applies ``c * tanh((G - G_ref) / c)`` and takes its gradient, so the force
stays conservative. The tests compare the circulation of the physical-bias force along a closed
loop in the space of the collective variables.
"""

import copy
import warnings

import jax
import jax.numpy as jnp
import numpy
import pytest

from pysages.methods.vesper import replicas

from . import golden_configs, harness

CENTER = numpy.array([0.3, -0.4])
RADIUS = 1.5
N_LOOP = 4000


def build(clip=None, cap=None):
    cfg = copy.deepcopy(golden_configs.CONFIGS["adp"])
    cfg["kwargs"]["gradient_clip_kT"] = clip
    cfg["kwargs"]["bias_cap_kT"] = cap
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        method = harness.build_method(replicas, cfg)
    md = harness.FakeMD(cfg["system"], cfg["md"], 0)
    _, init, update = method.build(md.snapshot(), harness.FakeHelpers())
    return method, init(), update, md


def loop_points():
    theta = 2.0 * numpy.pi * numpy.arange(N_LOOP) / N_LOOP
    points = CENTER + RADIUS * numpy.stack([numpy.cos(theta), numpy.sin(theta)], axis=1)
    tangent = RADIUS * numpy.stack(
        [-numpy.sin(theta), numpy.cos(theta)], axis=1
    )  # d points / d theta
    return points, tangent, 2.0 * numpy.pi / N_LOOP


def physical_force(method, state, points):
    """Collective-variable force of the physical bias, from the kernel that the method steps."""
    kernel = method.kernels["single_step"]
    forces = kernel["cv_forces"](state.nn_packed, state.nn.std, jnp.asarray(points), state.g_ref)
    return (1.0 - method.alphas[0]) * numpy.asarray(forces)


def circulation(force, tangent, dtheta):
    """Trapezoid rule on the closed loop, and the integral of the force magnitude."""
    return (
        float(numpy.sum(numpy.sum(force * tangent, axis=1)) * dtheta),
        float(
            numpy.sum(numpy.linalg.norm(force, axis=1) * numpy.linalg.norm(tangent, axis=1))
            * dtheta
        ),
    )


def network_output(method, state, points):
    return numpy.asarray(method.model.apply(state.nn_packed, jnp.asarray(points))).reshape(-1)


@pytest.fixture(scope="module")
def loop():
    method, state, _, _ = build()
    points, tangent, dtheta = loop_points()
    raw = physical_force(method, state, points) / ((1.0 - method.alphas[0]) * float(state.nn.std))
    return dict(
        points=points,
        tangent=tangent,
        dtheta=dtheta,
        raw_norm=numpy.linalg.norm(raw, axis=1),
        g=network_output(method, state, points),
    )


def test_clip_force_has_circulation_and_cap_force_has_none(loop, record_property):
    points, tangent, dtheta = loop["points"], loop["tangent"], loop["dtheta"]

    # The unclipped force is the gradient of the network and has no circulation.
    method, state, _, _ = build()
    free, free_scale = circulation(physical_force(method, state, points), tangent, dtheta)
    assert abs(free) < 1e-8 * free_scale

    # A clip at the 60th percentile of the force norm on the loop is active on 40% of it.
    clip = float(numpy.percentile(loop["raw_norm"], 60))
    method, state, _, _ = build(clip=clip)
    active = float(numpy.mean(loop["raw_norm"] > clip))
    assert 0.2 < active < 0.6
    force = physical_force(method, state, points)
    norms = numpy.linalg.norm(force, axis=1) / (1.0 - method.alphas[0]) / float(state.nn.std)
    assert numpy.max(norms) <= clip * (1.0 + 1e-12)
    clipped, scale = circulation(force, tangent, dtheta)
    assert abs(clipped) > 1e-3 * scale  # observed about 3e-2, against 1e-16 without the clip

    # A cap that saturates the bias on the loop: its scale is a quarter of the spread of G.
    g = loop["g"]
    cap = 0.25 * float(numpy.std(g - numpy.mean(g)))
    method, state, _, _ = build(cap=cap)
    force = physical_force(method, state, points)
    capped, scale_cap = circulation(force, tangent, dtheta)
    assert scale_cap < 0.5 * free_scale  # the cap acts
    assert abs(capped) < 1e-8 * scale_cap

    record_property("clip_active_fraction", active)
    record_property("clipped_circulation", clipped)
    record_property("clipped_circulation_over_path_integral", clipped / scale)
    record_property("capped_circulation", capped)
    record_property("capped_circulation_over_path_integral", capped / scale_cap)
    print(
        f"clip={clip:.4g} active_fraction={active:.3f} circulation_clip={clipped:.4e} "
        f"(rel {clipped / scale:.3e}); cap={cap:.4g} circulation_cap={capped:.3e} "
        f"(rel {capped / scale_cap:.3e}); unclipped rel {free / free_scale:.3e}"
    )


def test_cap_force_is_minus_gradient_of_the_capped_energy(loop):
    cap = 0.25 * float(numpy.std(loop["g"] - numpy.mean(loop["g"])))
    method, state, _, _ = build(cap=cap)
    alpha, std = method.alphas[0], float(state.nn.std)
    g_ref = float(state.g_ref)

    def energy(x):  # bias energy of the physical walker, written independently of the kernel
        g = method.model.apply(state.nn_packed, x.reshape(1, -1)).reshape(())
        return -(1.0 - alpha) * std * cap * jnp.tanh((g - g_ref) / cap)

    points = jnp.asarray(loop["points"][::40])
    expected = -jax.vmap(jax.grad(energy))(points)
    obtained = physical_force(method, state, numpy.asarray(points))
    numpy.testing.assert_allclose(obtained, numpy.asarray(expected), rtol=1e-10, atol=1e-12)
    # Far from G_ref the capped force is smaller than the force of the network.
    free_method, free_state, _, _ = build()
    uncapped = physical_force(free_method, free_state, numpy.asarray(points))
    assert numpy.all(
        numpy.linalg.norm(obtained, axis=1) <= numpy.linalg.norm(uncapped, axis=1) * (1 + 1e-12)
    )


def test_conservative_bias_flag_warning_and_exclusivity():
    from pysages.methods.vesper import Exchange
    from tests.vesper.test_api import make_method

    with pytest.warns(UserWarning, match="not conservative"):
        method = make_method(force_clip_kT=10.0)
    assert method.conservative_bias is False

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert make_method().conservative_bias is True
        assert make_method(bias_cap_kT=2.0).conservative_bias is True

    with pytest.raises(ValueError, match="mutually exclusive"):
        make_method(force_clip_kT=10.0, bias_cap_kT=2.0)
    with pytest.raises(ValueError):
        make_method(bias_cap_kT=-1.0)
    # several replicas: the exchange needs the capped energy (the default), see test_ladder_cap.py
    with pytest.raises(ValueError, match="acceptance"):
        make_method(alphas=(0.3, 0.6), bias_cap_kT=2.0, exchange=Exchange(acceptance="logged"))
    make_method(alphas=(0.3, 0.6), bias_cap_kT=2.0)


def test_short_run_with_cap_is_finite_and_reference_follows_training():
    method, state, update, md = build(cap=3.0)
    first = float(state.g_ref)
    spe = int(method.steps_per_epoch)
    for _ in range(2 * spe):
        state = update(md.snapshot(), state)
        md.step(state.bias)
        assert numpy.all(numpy.isfinite(numpy.asarray(state.bias)))
        assert numpy.all(numpy.isfinite(numpy.asarray(state.si)))
    # g_ref is the mean of G (new parameters) over the rows used in that epoch's fit.
    assert float(state.g_ref) != first
    assert numpy.isfinite(float(state.g_ref))
    assert numpy.all(numpy.isfinite(numpy.asarray(state.nn.params)))


def test_off_by_default_leaves_no_reference_in_the_state():
    method, state, update, md = build()
    assert state.g_ref is None
    assert method.bias_cap_kT is None and method.force_clip_kT is None
    state = update(md.snapshot(), state)
    assert state.g_ref is None
