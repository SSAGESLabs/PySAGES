# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Tests of the walker options of VESPER on frozen targets and on the ladder: the Metropolis-adjusted
walker step (``walker_metropolis``), the rows of the force clip (``force_clip_target``) and the
independence Metropolis-Hastings move once per epoch (``walker_independence``).
"""

import copy

import dill
import jax
import numpy
import pytest
from jax import numpy as np
from jax import random
from scipy.special import i0, i1

from pysages.methods.vesper import WalkerIndependence, kernels, replicas
from pysages.methods.vesper.kernels import build_replica_step_kernel

from . import golden_configs, harness

PI = numpy.pi


def _kernel(
    model_apply, dims, *, alpha=1.0, dt=0.05, clip=None, periodic=True, si_restraints=None, **kwargs
):
    return build_replica_step_kernel(
        model_apply,
        alpha=alpha,
        kT=1.0,
        dims=dims,
        gamma_si=1.0,
        dt_si=dt,
        xi_warmup_steps=0,
        si_warmup_steps=0,
        periodic_axes=(periodic,) * dims,
        cv_periods=[(-PI, PI) if periodic else None] * dims,
        grid_lower=None,
        grid_upper=None,
        xi_restraints=None,
        si_restraints=si_restraints,
        force_clip_kT=clip,
        hist_periods_xi=1,
        hist_periods_si=1,
        hist_offsets=0,
        external_force_fn=None,
        **kwargs,
    )


# Frozen targets ------------------------------------------------------------------------------


def von_mises(params, x):
    """Energy in kT: ``kappa * sum(1 - cos x)``, with ``kappa = params[0]``."""
    return (params[0] * np.sum(1.0 - np.cos(x), axis=-1)).reshape(-1, 1)


def four_wells(params, x):
    """Periodic 2-D energy in kT with four wells at ``(+-pi/2, +-pi/2)`` of unequal depth."""
    g = 3.0 * np.cos(2.0 * x[:, 0]) + 2.0 * np.cos(2.0 * x[:, 1]) + 0.8 * np.sin(x[:, 0])
    return g.reshape(-1, 1)


def _well(x):
    x = numpy.asarray(x)
    return 2 * (x[:, 0] > 0).astype(int) + (x[:, 1] > 0).astype(int)


def _four_well_law(alpha, n_grid=512):
    """Cell centers of a fine grid and their probabilities under ``exp(-alpha G)``."""
    g = numpy.linspace(-PI, PI, n_grid + 1)[:-1] + PI / n_grid
    X, Y = numpy.meshgrid(g, g, indexing="ij")
    pts = numpy.stack([X.ravel(), Y.ravel()], axis=1)
    w = numpy.exp(-alpha * numpy.asarray(four_wells(None, np.asarray(pts))).ravel())
    return pts, w / w.sum()


def _draw(pts, w, n, seed, n_grid=512):
    rng = numpy.random.default_rng(seed)
    half = PI / n_grid
    return pts[rng.choice(len(pts), n, p=w)] + rng.uniform(-half, half, (n, 2))


def _run_moves(move, si, rows, n_moves, seed, si_mask=1.0):
    """``n_moves`` independence moves with fixed rows; returns the walkers and acceptances."""
    rows = np.asarray(rows, dtype=np.float32)
    mask = np.float32(si_mask)

    def body(si, key):
        si, accepted = move(si, rows, key, None, 1.0, mask)
        return si, accepted

    keys = random.split(random.PRNGKey(seed), n_moves)
    si, accepted = jax.jit(lambda s: jax.lax.scan(body, s, keys))(si)
    return numpy.asarray(si), numpy.asarray(accepted)


def _assert_populations(si, exact, n_se=5.0):
    n = si.shape[0]
    est = numpy.bincount(_well(si), minlength=4) / n
    se = numpy.sqrt(exact * (1.0 - exact) / n)
    assert numpy.all(numpy.abs(est - exact) < n_se * se), (est, exact)


# Independence move -----------------------------------------------------------------------------


@pytest.mark.parametrize("pool", ["exact", "one_well"])
def test_independence_move_samples_the_exact_law(pool):
    alpha = 1.0
    spec = WalkerIndependence(sigma=0.2, broad_weight=0.1, centers=512)
    move = _kernel(four_wells, 2, alpha=alpha, walker_independence=spec)["independence_move"]
    pts, w = _four_well_law(alpha)
    exact = numpy.bincount(_well(pts), weights=w, minlength=4)
    rows = _draw(pts, w, 5000, seed=3)
    if pool == "one_well":
        # Centers in the well (+, +) only; the other wells are reached through the broad part.
        rows = rows[_well(rows) == 3]
    # All walkers start in the well (-, +), which the one-well pool does not cover.
    si = np.tile(np.asarray([[-PI / 2, PI / 2]], dtype=np.float32), (2000, 1))
    si, accepted = _run_moves(move, si, rows, 1500, seed=11)
    assert numpy.all((accepted >= 0) & (accepted <= 1))
    _assert_populations(si, exact)


def test_independence_move_targets_the_flat_law_during_the_walker_warmup():
    spec = WalkerIndependence(sigma=0.2, broad_weight=0.1, centers=512)
    move = _kernel(four_wells, 2, walker_independence=spec)["independence_move"]
    pts, w = _four_well_law(1.0)
    rows = _draw(pts, w, 5000, seed=4)
    si = np.tile(np.asarray([[-PI / 2, PI / 2]], dtype=np.float32), (2000, 1))
    si, _ = _run_moves(move, si, rows, 1500, seed=12, si_mask=0.0)
    _assert_populations(si, numpy.full(4, 0.25))


def test_a_walker_far_above_the_proposals_escapes():
    x0 = numpy.asarray([2.5, -2.5, 2.5])

    def spike(params, x):
        d = x - x0
        d = d - 2 * PI * np.round(d / (2 * PI))
        return (200.0 * np.exp(-np.sum(d * d, axis=-1) / (2 * 0.3**2))).reshape(-1, 1)

    spec = WalkerIndependence(sigma=0.2, broad_weight=0.1, centers=256)
    move = _kernel(spike, 3, walker_independence=spec)["independence_move"]
    rows = random.uniform(random.PRNGKey(0), (1000, 3), minval=-0.5, maxval=0.5)
    si = np.tile(np.asarray(x0, dtype=np.float32).reshape(1, -1), (4000, 1))
    out, accepted = move(si, rows, random.PRNGKey(1), None, 1.0, np.float32(1.0))
    moved = numpy.any(numpy.asarray(out) != numpy.asarray(si), axis=1)
    assert float(accepted) == pytest.approx(moved.mean())
    assert moved.mean() > 0.995


def test_proposals_with_a_non_finite_energy_are_rejected():
    def half_nan(params, x):
        g = np.cos(x[:, 0]) + np.cos(x[:, 1])
        return np.where(x[:, 0] > 0, np.nan, g).reshape(-1, 1)

    spec = WalkerIndependence(sigma=0.2, broad_weight=0.5, centers=256)
    move = _kernel(half_nan, 2, walker_independence=spec)["independence_move"]
    rows = random.uniform(random.PRNGKey(2), (500, 2), minval=-PI, maxval=PI)
    si = np.tile(np.asarray([[-1.0, 0.5]], dtype=np.float32), (2000, 1))
    out, accepted = _run_moves(move, si, rows, 20, seed=13)
    assert accepted.max() > 0.05
    assert numpy.all(numpy.isfinite(out)) and numpy.all(out[:, 0] <= 0)


def test_the_kde_does_not_depend_on_the_chunk_size(monkeypatch):
    spec = WalkerIndependence(sigma=0.2, broad_weight=0.1, centers=300)
    pts, w = _four_well_law(1.0)
    rows = np.asarray(_draw(pts, w, 1000, seed=5), dtype=np.float32)
    si = np.asarray(_draw(pts, w, 777, seed=6), dtype=np.float32)
    outs = []
    for chunk in (kernels._KDE_CHUNK_ELEMENTS, 1000):
        monkeypatch.setattr(kernels, "_KDE_CHUNK_ELEMENTS", chunk)
        move = _kernel(four_wells, 2, walker_independence=spec)["independence_move"]
        outs.append(move(si, rows, random.PRNGKey(7), None, 1.0, np.float32(1.0)))
    assert numpy.array_equal(numpy.asarray(outs[0][0]), numpy.asarray(outs[1][0]))
    assert float(outs[0][1]) == float(outs[1][1])


def test_walker_independence_settings_are_validated():
    assert WalkerIndependence.of(None) is None
    spec = WalkerIndependence.of({"sigma": 0.1, "broad_weight": 0.2, "centers": 64})
    assert spec == WalkerIndependence(0.1, 0.2, 64)
    assert WalkerIndependence.of(spec) is spec
    for bad in (dict(sigma=0.0), dict(broad_weight=1.5), dict(centers=0)):
        with pytest.raises(ValueError):
            WalkerIndependence(**bad)
    with pytest.raises(TypeError):
        WalkerIndependence.of(0.2)
    # The wrapped KDE uses a finite image sum with this width bound.
    with pytest.raises(ValueError, match="eighth"):
        _kernel(four_wells, 2, walker_independence=WalkerIndependence(sigma=1.0))


# Metropolis-adjusted walker step and clip rows -------------------------------------------------


def test_mala_fraction_counts_moves_without_changing_the_step():
    step = _kernel(von_mises, 3, dt=0.5, walker_metropolis=True)["core_step"]
    params, masks, xi = np.asarray([5.0]), np.ones(2), np.zeros(3)
    args = (params, 1.0, masks, xi, np.eye(3), None, None, (3,))
    initial = random.uniform(random.PRNGKey(17), (1024, 3), minval=-PI, maxval=PI)
    xkey, skey = random.split(random.PRNGKey(18))
    with_fraction = jax.jit(step, static_argnums=(10,))
    without_fraction = jax.jit(lambda si, xk, sk: step(si, xk, sk, *args)[:4])
    for _ in range(8):
        expected = without_fraction(initial, xkey, skey)
        bias, si, next_xkey, next_skey, fraction = with_fraction(initial, xkey, skey, *args)
        for left, right in zip((bias, si, next_xkey, next_skey), expected):
            numpy.testing.assert_array_equal(left, right)
        moved = numpy.any(numpy.asarray(si) != numpy.asarray(initial), axis=1)
        assert 0 < moved.sum() < len(moved)
        assert float(fraction) == pytest.approx(moved.mean(), abs=1e-7)
        initial, xkey, skey = si, next_xkey, next_skey


def _harmonic_restraint():
    zero = np.zeros(1)
    one = np.ones(1)
    return zero, zero, one, one


@pytest.mark.parametrize("mask", [0.0, 1.0])
def test_restrained_mala_preserves_gaussian(mask):
    def energy(params, x):
        return 0.5 * params[0] * x**2

    step = _kernel(
        energy,
        1,
        dt=0.6,
        alpha=0.5,
        periodic=False,
        si_restraints=_harmonic_restraint(),
        walker_metropolis=True,
    )["core_step"]
    params = np.asarray([2.0])
    variance = 1.0 / (1.0 + mask)
    initial = random.normal(random.PRNGKey(29), (32768, 1)) * numpy.sqrt(variance)
    masks, xi, jxi = np.asarray([1.0, mask]), np.zeros(1), np.eye(1)
    xi_key, si_key = random.split(random.PRNGKey(30))

    def body(carry, _):
        si, xk, sk = carry
        _, si, xk, sk, _ = step(si, xk, sk, params, 1.0, masks, xi, jxi, None, None, (1,))
        return (si, xk, sk), None

    (final, _, _), _ = jax.lax.scan(body, (initial, xi_key, si_key), None, length=20)
    assert abs(float(final.mean())) < 0.025
    assert float(final.var()) == pytest.approx(variance, rel=0.035)


def test_restrained_independence_move_preserves_gaussian_during_warmup():
    def flat(_, x):
        return np.zeros_like(x)

    spec = WalkerIndependence(sigma=0.7, broad_weight=1.0, centers=128)
    move = _kernel(
        flat,
        1,
        periodic=False,
        si_restraints=_harmonic_restraint(),
        walker_independence=spec,
    )["independence_move"]
    rows = 2.0 + 2.0 * random.normal(random.PRNGKey(31), (256, 1))
    initial = random.normal(random.PRNGKey(32), (16384, 1))
    final, accepted = _run_moves(move, initial, rows, 20, seed=33, si_mask=0.0)
    assert accepted.min() > 0.1
    assert abs(final.mean()) < 0.04
    assert final.var() == pytest.approx(1.0, rel=0.045)


def _run_steps(kernel, kappa, n=4000, dims=3, steps=1500, seed=0):
    params = np.asarray([kappa])
    si = random.uniform(random.PRNGKey(seed), (n, dims), minval=-PI, maxval=PI)
    masks = np.asarray([1.0, 1.0])
    xi = np.full(dims, 0.3)

    def body(carry, _):
        si, xk, sk = carry
        _, si, xk, sk, _ = kernel["core_step"](
            si, xk, sk, params, 1.0, masks, xi, np.eye(dims), None, None, (dims,)
        )
        return (si, xk, sk), ()

    carry = (si, random.PRNGKey(seed + 1), random.PRNGKey(seed + 2))
    (si, _, _), _ = jax.jit(lambda c: jax.lax.scan(body, c, None, length=steps))(carry)
    c = numpy.cos(numpy.asarray(si)).ravel()
    # The walkers and the axes are independent under the product target.
    return float(c.mean()), float(c.std() / numpy.sqrt(c.size))


# (5, 1, 0.5): drift and noise reach a sizable fraction of the period, so the proposal density
# needs its periodic images; (40, 1, 0.01, 10): a 10 kT clip is active on most walkers.
@pytest.mark.parametrize(
    "kappa, alpha, dt, clip",
    [(5.0, 1.0, 0.5, None), (5.0, 0.5, 0.3, None), (40.0, 1.0, 0.01, 10.0)],
)
def test_metropolis_walker_step_samples_the_exact_law(kappa, alpha, dt, clip):
    exact = i1(kappa * alpha) / i0(kappa * alpha)
    common = dict(alpha=alpha, dt=dt, clip=clip)
    adjusted, se = _run_steps(_kernel(von_mises, 3, walker_metropolis=True, **common), kappa)
    euler, se_euler = _run_steps(_kernel(von_mises, 3, **common), kappa)
    assert abs(adjusted - exact) < 5.0 * se, (adjusted, exact, se)
    # The unadjusted Euler step is visibly biased at these steps and clips.
    assert abs(euler - exact) > max(0.01, 20.0 * se_euler), (euler, exact, se_euler)


@pytest.mark.parametrize(
    "target, clipped", [("both", (True, True)), ("md", (True, False)), ("walkers", (False, True))]
)
def test_force_clip_target_selects_the_rows(target, clipped):
    kernel = _kernel(von_mises, 3, clip=1.0, force_clip_target=target)
    pts = np.asarray([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    forces = numpy.asarray(kernel["cv_forces"](np.asarray([5.0]), 1.0, pts))
    norms = numpy.linalg.norm(forces, axis=1)
    raw = 5.0 * numpy.sin(1.0) * numpy.sqrt(3.0)
    expected = [1.0 if clipped[0] else raw] + [1.0 if clipped[1] else raw] * 2
    assert norms == pytest.approx(expected, rel=1e-6)
    with pytest.raises(ValueError):
        _kernel(von_mises, 3, clip=1.0, force_clip_target="xi")


def test_default_walker_options_leave_the_step_unchanged():
    def run(**kwargs):
        kernel = _kernel(von_mises, 3, dt=0.3, clip=2.0, **kwargs)
        assert kernel["independence_move"] is None
        params, masks, xi = np.asarray([5.0]), np.asarray([1.0, 1.0]), np.full(3, 0.3)
        si = random.uniform(random.PRNGKey(0), (64, 3), minval=-PI, maxval=PI)
        xk, sk = random.PRNGKey(1), random.PRNGKey(2)
        out = []
        for _ in range(20):
            bias, si, xk, sk, acceptance = kernel["core_step"](
                si, xk, sk, params, 1.0, masks, xi, np.eye(3), None, None, (3,)
            )
            assert acceptance is None
            out.append((numpy.asarray(bias), numpy.asarray(si)))
        return out

    plain = run()
    explicit = run(force_clip_target="both", walker_metropolis=False, walker_independence=None)
    for (b0, s0), (b1, s1) in zip(plain, explicit):
        assert b0.tobytes() == b1.tobytes() and s0.tobytes() == s1.tobytes()


# Ladder ----------------------------------------------------------------------------------------

IMH = WalkerIndependence(sigma=0.2, broad_weight=0.1, centers=64)


def _ladder(name="chignolin_lre", epochs=2, walker_independence=None, walker_metropolis=False):
    import pysages.methods.vesper as package

    cfg = copy.deepcopy(golden_configs.CONFIGS[name])
    cfg["epochs"] = cfg["kwargs"]["epochs"] = epochs
    if walker_independence is None and not walker_metropolis:
        return harness.build_method(replicas, cfg), cfg
    reference = harness.build_method(replicas, cfg)  # for the CVs, grid and restraints
    built = harness.translate_kwargs(
        cfg["kwargs"], package, reference.cvs, reference.grid, reference.xi_restraints
    )
    built["kwargs"]["walker_independence"] = walker_independence
    built["kwargs"]["walker_metropolis"] = walker_metropolis
    return package.VESPER(*built["args"], **built["kwargs"]), cfg


def test_the_ladder_without_the_move_is_unchanged():
    m0, cfg = _ladder()
    off = harness.run_multi(m0, cfg)
    off.pop("__result__")
    m1, _ = _ladder()
    m1.walker_independence = None  # set explicitly, as an unpickled old method would hold it
    same = harness.run_multi(m1, cfg)
    same.pop("__result__")
    assert sorted(off) == sorted(same)
    for key in off:
        assert harness.compare_arrays(off[key], same[key])[0], key
    assert m0.walker_independence_acceptance == []


@pytest.mark.parametrize("name", ["chignolin_lre", "ladder_perwalker"])
def test_the_ladder_records_the_acceptance_of_the_move(name):
    method, cfg = _ladder(name, walker_independence=IMH)
    out = harness.run_multi(method, cfg)
    out.pop("__result__")
    off_method, _ = _ladder(name)
    off = harness.run_multi(off_method, cfg)
    off.pop("__result__")
    history = method.walker_independence_acceptance
    assert [h["epoch_global"] for h in history] == [0, 1]
    for h in history:
        assert len(h["accept"]) == method.replicas
        assert all(0.0 <= a <= 1.0 for a in h["accept"])
    assert any(a > 0 for h in history for a in h["accept"])
    stats = method.last_checkpoint_epoch_stats
    assert [s["walker_independence_accept"] for s in stats] == [h["accept"] for h in history]
    assert numpy.isfinite(out["epoch_params"]).all()
    moved = [
        not numpy.array_equal(out[f"r{r}_final_si"], off[f"r{r}_final_si"])
        for r in range(method.replicas)
    ]
    assert all(moved)


def test_restart_with_the_move_continues_the_run_bitwise():
    _, straight_cfg = _ladder(epochs=4)
    straight_method, _ = _ladder(epochs=4, walker_independence=IMH)
    straight = harness.run_multi(straight_method, straight_cfg)
    straight.pop("__result__")
    method, cfg = _ladder(epochs=2, walker_independence=IMH)
    mds = {}
    first = harness.run_multi(method, cfg, mds=mds)
    restored = dill.loads(dill.dumps(method))
    assert restored.walker_independence == IMH
    assert restored.submethods[0]._compiled_functions["independence_move"] is not None
    assert restored.walker_independence_acceptance == method.walker_independence_acceptance
    second = harness.run_multi(method, cfg, mds=mds, previous=first.pop("__result__"))
    second.pop("__result__")
    for rid in range(method.replicas):
        for key in ("final_xi", "final_si", "final_si_key"):
            name = f"r{rid}_{key}"
            assert harness.compare_arrays(straight[name], second[name])[0], name
    assert numpy.array_equal(straight["epoch_params"][2:], second["epoch_params"])
    assert [h["accept"] for h in straight_method.walker_independence_acceptance] == [
        h["accept"] for h in method.walker_independence_acceptance
    ]
    continued = method.with_training(method.training)
    assert continued.walker_independence == IMH
    assert continued.walker_independence_acceptance == method.walker_independence_acceptance
    assert continued.walker_independence_acceptance is not method.walker_independence_acceptance


def test_mala_fraction_covers_only_the_steps_in_each_checkpoint():
    straight, straight_cfg = _ladder(epochs=4, walker_metropolis=True)
    full = harness.run_multi(straight, straight_cfg)
    whole = straight.last_checkpoint_epoch_stats[-1]["walker_mala_accept"]
    method, cfg = _ladder(epochs=2, walker_metropolis=True)
    mds = {}
    first = harness.run_multi(method, cfg, mds=mds)
    early = method.last_checkpoint_epoch_stats[-1]["walker_mala_accept"]
    resumed = harness.run_multi(method, cfg, mds=mds, previous=first["__result__"])
    late = method.last_checkpoint_epoch_stats[-1]["walker_mala_accept"]
    assert len(whole) == len(early) == len(late) == method.replicas
    assert not numpy.array_equal(early, late)
    numpy.testing.assert_allclose(whole, numpy.mean([early, late], axis=0), atol=1e-7)
    for i in range(method.replicas):
        for name in ("final_si", "final_si_key", "final_xi"):
            key = f"r{i}_{name}"
            numpy.testing.assert_array_equal(full[key], resumed[key])


def test_old_methods_without_the_option_unpickle_and_run():
    method, cfg = _ladder(epochs=1)
    state = method.__getstate__()
    del state["walker_independence"], state["walker_independence_acceptance"]
    old = type(method).__new__(type(method))
    old.__setstate__(state)
    assert old.submethods[0]._compiled_functions["independence_move"] is None
    out = harness.run_multi(old, cfg)
    out.pop("__result__")
    assert numpy.isfinite(out["epoch_params"]).all()


def test_the_move_needs_a_ladder():
    method, cfg = _ladder("chignolin_lre")
    import pysages.methods.vesper as package

    built = harness.translate_kwargs(
        cfg["kwargs"], package, method.cvs, method.grid, method.xi_restraints
    )
    args = list(built["args"])
    args[4] = args[4][:1]
    with pytest.raises(ValueError, match="ladder"):
        package.VESPER(*args, **dict(built["kwargs"], walker_independence=IMH))


# Speedups: walker_scan, float32 walkers, VJP physical forces, unbiased fast path ------------


@pytest.mark.parametrize(
    "clip, target, restrained",
    [
        (None, "both", False),
        (None, "both", True),
        (5.0, "both", False),
        (5.0, "walkers", True),
        (5.0, "md", False),
    ],
)
def test_walker_scan_matches_core_step_fp64(clip, target, restrained):
    dims = 3
    restraints = (
        (np.zeros(dims), np.zeros(dims), np.ones(dims), np.ones(dims)) if restrained else None
    )
    kernel = _kernel(
        von_mises,
        dims,
        alpha=0.5,
        dt=0.3,
        clip=clip,
        force_clip_target=target,
        si_restraints=restraints,
        walker_metropolis=True,
    )
    params = np.asarray([5.0])
    masks = np.asarray([1.0, 1.0])
    xi = np.full(dims, 0.25)
    jxi = np.eye(dims)
    si0 = random.uniform(random.PRNGKey(40), (128, dims), minval=-PI, maxval=PI)
    xk0, sk0 = random.PRNGKey(41), random.PRNGKey(42)

    si_core, xk, sk = si0, xk0, sk0
    accs = []
    for _ in range(25):
        _, si_core, xk, sk, acc = kernel["core_step"](
            si_core, xk, sk, params, 1.0, masks, xi, jxi, None, None, (dims,)
        )
        accs.append(float(acc))

    scan_fn = jax.jit(lambda s, k: kernel["walker_scan"](s, k, params, 1.0, masks[1], None, 25))
    si_scan, sk_scan, acc_sum = scan_fn(si0, sk0)
    assert numpy.array_equal(numpy.asarray(sk_scan), numpy.asarray(sk))
    assert float(np.max(np.abs(si_scan - si_core))) < 1e-12
    assert float(acc_sum) / 25.0 == pytest.approx(numpy.mean(accs), abs=1e-6)


def test_float32_walkers_sample_exact_von_mises_and_restart_bitwise():
    import dataclasses

    import pysages.methods.vesper as package
    from pysages.methods.vesper import AuxiliaryWalkers

    with pytest.raises(ValueError, match="dtype"):
        AuxiliaryWalkers(n=4, friction=1.0, timestep=0.1, dtype="bfloat16")
    assert AuxiliaryWalkers(n=4, friction=1.0, timestep=0.1, dtype="float32").dtype == "float32"

    kappa = 5.0
    exact = i1(kappa) / i0(kappa)
    kernel = _kernel(
        von_mises, 3, alpha=1.0, dt=0.5, walker_metropolis=True, walker_dtype="float32"
    )
    params = np.asarray([kappa])
    si0 = random.uniform(random.PRNGKey(50), (4000, 3), minval=-PI, maxval=PI, dtype=np.float32)
    scan_fn = jax.jit(lambda s, k: kernel["walker_scan"](s, k, params, 1.0, 1.0, None, 1500))
    si_f32, _, _ = scan_fn(si0, random.PRNGKey(51))
    assert si_f32.dtype == np.float32
    cos_vals = numpy.cos(numpy.asarray(si_f32)).ravel()
    se = float(cos_vals.std() / numpy.sqrt(cos_vals.size))
    assert abs(float(cos_vals.mean()) - exact) < 5.0 * se

    # Also check unadjusted float32 core_step respects walker-only clipping.
    euler_k = _kernel(
        von_mises, 3, dt=0.05, clip=1.0, force_clip_target="walkers", walker_dtype="float32"
    )
    _, si_eul, _, _, acc_eul = euler_k["core_step"](
        si0[:8],
        random.PRNGKey(52),
        random.PRNGKey(53),
        params,
        1.0,
        np.ones(2),
        np.zeros(3),
        np.eye(3),
        None,
        None,
        (3,),
    )
    assert si_eul.dtype == np.float32 and acc_eul is None

    # Ladder bitwise restart with float32 walkers.
    cfg = copy.deepcopy(golden_configs.CONFIGS["chignolin_lre"])
    cfg["epochs"] = cfg["kwargs"]["epochs"] = 2
    ref = harness.build_method(replicas, cfg)
    built = harness.translate_kwargs(cfg["kwargs"], package, ref.cvs, ref.grid, ref.xi_restraints)
    built["kwargs"]["walker_metropolis"] = True
    built["kwargs"]["walkers"] = dataclasses.replace(built["kwargs"]["walkers"], dtype="float32")

    m_straight = package.VESPER(*built["args"], **built["kwargs"])
    full = harness.run_multi(m_straight, copy.deepcopy(cfg))
    whole = m_straight.last_checkpoint_epoch_stats[-1]["walker_mala_accept"]

    cfg_1 = copy.deepcopy(cfg)
    cfg_1["epochs"] = cfg_1["kwargs"]["epochs"] = 1
    built_1 = harness.translate_kwargs(
        cfg_1["kwargs"], package, ref.cvs, ref.grid, ref.xi_restraints
    )
    built_1["kwargs"]["walker_metropolis"] = True
    built_1["kwargs"]["walkers"] = dataclasses.replace(
        built_1["kwargs"]["walkers"], dtype="float32"
    )
    m_split = package.VESPER(*built_1["args"], **built_1["kwargs"])
    mds = {}
    first = harness.run_multi(m_split, copy.deepcopy(cfg_1), mds=mds)
    early = m_split.last_checkpoint_epoch_stats[-1]["walker_mala_accept"]
    resumed = harness.run_multi(
        m_split, copy.deepcopy(cfg_1), mds=mds, previous=first["__result__"]
    )
    late = m_split.last_checkpoint_epoch_stats[-1]["walker_mala_accept"]

    assert all(st.si.dtype == np.float32 for st in full["__result__"].states)
    assert all(st.si.dtype == np.float32 for st in resumed["__result__"].states)
    numpy.testing.assert_allclose(whole, numpy.mean([early, late], axis=0), atol=1e-7)
    for i in range(m_split.replicas):
        for name in ("final_si", "final_si_key", "final_xi"):
            key = f"r{i}_{name}"
            numpy.testing.assert_array_equal(full[key], resumed[key])


def test_vjp_bias_matches_dense_jacobian_and_unbiased_fast_path():
    import pysages
    from pysages.colvars import DihedralAngle
    from pysages.methods import CVRestraints
    from pysages.methods.vesper import VESPER, AuxiliaryWalkers, Training

    cfg = copy.deepcopy(golden_configs.CONFIGS["chignolin_lre"])
    system = cfg["system"]
    cvs = [DihedralAngle(tuple(int(i) for i in d)) for d in system["dihedrals"]]
    dims = len(cvs)
    edge = PI + 0.1
    restraints = CVRestraints(
        numpy.full(dims, -edge),
        numpy.full(dims, edge),
        numpy.full(dims, 100.0),
        numpy.full(dims, 100.0),
    )
    grid = pysages.Grid(lower=(-PI,) * dims, upper=(PI,) * dims, shape=(8,) * dims, periodic=True)
    method = VESPER(
        cvs,
        grid,
        (16,),
        2.8,
        [1.0, 0.5],
        4,
        1,
        walkers=AuxiliaryWalkers(n=8, friction=50.0, timestep=0.1),
        training=Training(max_iters=2),
        restraints=restraints,
        periodic_axes=(True,) * dims,
        walker_metropolis=True,
        seed=77,
    )
    assert method.submethods[0]._has_physical_bias is False
    assert method.submethods[1]._has_physical_bias is True

    md = harness.FakeMD(system, cfg["md"], 0)
    snapshot = md.snapshot()
    helpers = harness.FakeHelpers()

    # Check alpha == 1.0 unbiased replica produces exact zero bias via fast path.
    _, init0, upd0 = method.submethods[0].build(snapshot, helpers)
    s0 = upd0(snapshot, init0())
    assert float(np.max(np.abs(s0.bias))) == 0.0

    # Check alpha == 0.5 biased replica VJP bias matches dense Jxi.T @ cv_bias.
    r1 = method.submethods[1]
    _, init1, upd1 = r1.build(snapshot, helpers)
    s1 = init1()
    train = s1.train
    masks = np.asarray([1.0, 1.0], dtype=np.float32)
    xi_vjp, bias_vjp, _, _, _ = upd1.step(
        s1.step, train.nn_packed, train.nn.std, masks, snapshot, xi_log=True
    )
    from pysages.colvars.core import build as build_cvs

    cv_diff = build_cvs(*r1.cvs, differentiate=True)
    data = helpers.query(snapshot)
    xi_dense, jxi = cv_diff(data)
    bias_dense, _, _, _, _ = r1._compiled_functions["core_step"](
        s1.si,
        s1.xi_key,
        s1.si_key,
        train.nn_packed,
        train.nn.std,
        masks,
        xi_dense,
        jxi,
        data.positions[:, :3],
        data.indices,
        bias_vjp.shape,
    )
    assert float(np.max(np.abs(xi_vjp - xi_dense))) < 1e-12
    assert float(np.max(np.abs(bias_vjp - bias_dense))) < 1e-12


def test_old_pickles_without_walker_dtype_unpickle_and_run():
    method, cfg = _ladder(epochs=1, walker_metropolis=True)
    state = method.__getstate__()
    del state["walker_dtype"], state["_has_physical_bias"]
    old = type(method).__new__(type(method))
    old.__setstate__(state)
    assert old.walker_dtype is None
    out = harness.run_multi(old, cfg)
    out.pop("__result__")
    assert numpy.isfinite(out["epoch_params"]).all()
