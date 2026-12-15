# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Tree-agnostic golden harness for VESPER.

The harness drives a VESPER method on a fake snapshot and a host-side numpy dynamics, with
no simulation backend.  Everything that depends on the code under test (the VESPER class,
``pysages``) is imported lazily or passed in, so the same code can drive any implementation
that exposes the same interface.

Fake dynamics (float64, host side): overdamped Langevin step

    x += mobility * (-k_restoring * (x - x_ref) + bias) + sqrt(2 * mobility * kT) * noise

with ``noise`` from ``numpy.random.default_rng(md_seed + replica_id)`` and ``bias`` taken from
``state.bias`` after each update.
"""

from collections import namedtuple

import numpy

PositionsData = namedtuple("PositionsData", ["positions", "indices", "momenta"])


# ---------------------------------------------------------------------------
# Fake system
# ---------------------------------------------------------------------------


class FakeHelpers:
    """Minimal stand-in for the backend helpers."""

    def query(self, snapshot):
        import jax.numpy as jnp

        n = snapshot.positions.shape[0]
        return PositionsData(snapshot.positions, snapshot.ids, jnp.zeros((n, 3)))

    def dimensionality(self):
        return 3


def reference_structure(system):
    rng = numpy.random.default_rng(int(system["structure_seed"]))
    xyz = rng.normal(size=(int(system["n_atoms"]), 3)) * float(system["structure_scale"])
    return numpy.asarray(xyz, dtype=numpy.float64)


def make_snapshot(xyz):
    """Build a backend snapshot for the current positions, for either snapshot layout."""
    import jax.numpy as jnp

    from pysages.backends.snapshot import Box, Snapshot

    n = xyz.shape[0]
    positions = jnp.asarray(numpy.concatenate([xyz, numpy.ones((n, 1))], axis=1))
    vel_mass = (jnp.zeros((n, 3)), jnp.ones((n, 1)))
    forces = jnp.zeros((n, 3))
    ids = jnp.arange(n, dtype=jnp.int32)
    box = Box(jnp.eye(3), jnp.zeros(3))
    dt = 0.001
    fields = Snapshot._fields
    values = dict(positions=positions, vel_mass=vel_mass, forces=forces, ids=ids, box=box, dt=dt)
    if "images" in fields:
        values["images"] = jnp.zeros((n, 3), jnp.int32)
    return Snapshot(*(values[f] if f in values else None for f in fields))


class FakeMD:
    """Host-side overdamped dynamics for one replica."""

    def __init__(self, system, md, replica_id=0):
        self.x_ref = reference_structure(system)
        init_rng = numpy.random.default_rng(int(md["seed"]) + 1000 + int(replica_id))
        jitter = float(md.get("init_jitter", 0.0))
        self.x = self.x_ref + jitter * init_rng.normal(size=self.x_ref.shape)
        self.rng = numpy.random.default_rng(int(md["seed"]) + int(replica_id))
        self.mobility = float(md["mobility"])
        self.kT = float(md["kT"])
        self.k = float(md["k_restoring"])

    def snapshot(self):
        return make_snapshot(self.x.copy())

    def restore(self, snapshot):
        self.x = numpy.array(numpy.asarray(snapshot.positions)[:, :3], dtype=numpy.float64)

    def step(self, bias):
        bias = numpy.asarray(bias, dtype=numpy.float64)
        noise = self.rng.normal(size=self.x.shape)
        drift = -self.k * (self.x - self.x_ref) + bias
        self.x = self.x + self.mobility * drift + numpy.sqrt(2.0 * self.mobility * self.kT) * noise


# ---------------------------------------------------------------------------
# Building the method
# ---------------------------------------------------------------------------


def _threshold_pair(x, s):
    """Maps a pair of thresholds of the old API (negative means disabled) to the new one."""
    if x < 0 and s < 0:
        return None
    return (None if x < 0 else float(x), None if s < 0 else float(s))


def translate_kwargs(old, package, cvs, grid, restraints):
    """
    Translates the keyword arguments of the old ``VESPER`` constructor, as stored in the golden
    configurations, to the arguments of the explicit API of ``package``.
    """
    from importlib import import_module

    config = import_module(package.__name__ + ".config")
    o = dict(old)
    walkers = config.AuxiliaryWalkers(
        n=o["n_walkers_si"],
        friction=o["gamma_si"],
        timestep=o["dt_si"],
        warmup_steps=o["si_warmup_steps"],
        restraints=restraints,
        log_period=o["hist_periods_si"],
        training_fraction=o["si_training_samples"],
    )
    training = config.Training(
        optimizer=str(o["optimizer_type"]).lower(),
        learning_rate=1.0 / o["gamma_theta"],
        lr_decay_t0=o.get("lr_decay_t0"),
        lr_decay_power=o.get("lr_decay_power", 1.0),
        max_iters=o["max_iters"],
        l2_reg=o["l2_reg"],
        grad_clip_norm=o["optimizer_grad_clip_norm"],
        cautious_mask=o["cautious_mask"],
        damp_lambda=o["optimizer_damp_lambda"],
        replica_loss_weights=o["replica_loss_weights"],
        ema_decay=o["ema_decay"],
        ema_epoch=o["ema_epoch"],
        averaging=o["averaging_mode"],
        averaging_start_epoch=o["averaging_start_epoch"],
        mean_grad_weights=o["mean_grad_weights"],
        ism_weights=o["ism_weights"],
        sobolev_weights=o["sobolev_weights"],
        log_period=o["hist_periods_xi"],
        log_offset=o["hist_offsets"],
    )
    snis = None
    delta = _threshold_pair(o["snis_delta_x"], o["snis_delta_s"])
    delta_hard = _threshold_pair(o["snis_delta_x_hard"], o["snis_delta_s_hard"])
    ess = _threshold_pair(o["snis_ess_threshold_x"], o["snis_ess_threshold_s"])
    if any(p is not None for p in (delta, delta_hard, ess)):
        snis = config.SNIS(
            delta=delta,
            delta_hard=delta_hard,
            ess_threshold=ess,
            soft_step_scaling=o["soft_clip_enabled"],
        )
    exchange = None
    if o["re"]:
        exchange = config.Exchange(
            interval=o["re_interval"],
            exclude=tuple(o["re_exclude_replicas"]),
            aux_swaps="per_walker" if o.get("si_swap_mode", "block") == "perwalker" else "block",
            warmup_steps=o["re_warmup_steps"],
            acceptance=o.get("re_acceptance", "logged"),
        )
    workers = o.get("local_replica_workers")
    if not o.get("concurrent_local_replicas", True):
        workers = 1
    model = {"SIRENS": "siren", "SIREN": "siren", "SIRENSMLP": "siren_mlp"}.get(
        str(o["model"]).upper(), "mlp"
    )
    return dict(
        args=(cvs, grid, o["topology"], o["kT"], o["alphas"], o["steps_per_epoch"], o["epochs"]),
        kwargs=dict(
            walkers=walkers,
            training=training,
            snis=snis,
            exchange=exchange,
            restraints=restraints,
            warmup_steps=o["xi_warmup_steps"],
            force_clip_kT=o["gradient_clip_kT"],
            bias_cap_kT=o.get("bias_cap_kT"),
            periodic_axes=o["periodic_axes"],
            model=model,
            siren_omega_0=o["siren_omega_0"],
            periodic_embedding=o["use_periodic_embedding"],
            params=o["params"],
            seed=o["seed"],
            output_freq=o["output_freq"],
            replica_workers=workers,
        ),
    )


def build_method(module, cfg):
    """
    Instantiate ``VESPER`` from a configuration dictionary.

    ``module`` is the implementation module that defines ``_run_local_multi``. Its package gives
    the ``VESPER`` class; a package with the explicit configuration classes is built through the
    translation of the stored keyword arguments, any other one with the keyword arguments as is.
    """
    from importlib import import_module

    import pysages
    from pysages.colvars import DihedralAngle
    from pysages.methods import CVRestraints

    package = import_module(module.__package__)
    system = cfg["system"]
    cvs = [DihedralAngle(tuple(int(i) for i in d)) for d in system["dihedrals"]]
    g = system["grid"]
    grid = pysages.Grid(
        lower=tuple(g["lower"]),
        upper=tuple(g["upper"]),
        shape=tuple(g["shape"]),
        periodic=g["periodic"],
    )
    restraints = None
    if system["restraints"] is not None:
        r = system["restraints"]
        restraints = CVRestraints(
            lower=tuple(r["lower"]),
            upper=tuple(r["upper"]),
            ku=tuple(r["ku"]),
            kl=tuple(r["kl"]),
        )
    if hasattr(package, "AuxiliaryWalkers"):
        built = translate_kwargs(cfg["kwargs"], package, cvs, grid, restraints)
        return package.VESPER(*built["args"], **built["kwargs"])
    kwargs = dict(cfg["kwargs"])
    kwargs.update(cvs=cvs, grid=grid, xi_restraints=restraints, si_restraints=restraints)
    return package.VESPER(**kwargs)


# ---------------------------------------------------------------------------
# Recording helpers
# ---------------------------------------------------------------------------


def _np(x, dtype=None):
    return numpy.asarray(x if dtype is None else numpy.asarray(x, dtype=dtype))


def _key_data(key):
    import jax

    try:
        return numpy.asarray(jax.random.key_data(key), dtype=numpy.uint32).reshape(-1)
    except Exception:  # raw uint32 keys
        return numpy.asarray(key, dtype=numpy.uint32).reshape(-1)


def _leaves_flat(tree):
    import jax.tree_util as tu

    leaves = [numpy.asarray(x, dtype=numpy.float64).reshape(-1) for x in tu.tree_leaves(tree)]
    if not leaves:
        return numpy.zeros((0,), dtype=numpy.float64)
    return numpy.concatenate(leaves)


class StepRecorder:
    """Per-step record of one replica."""

    def __init__(self):
        self.bias, self.xi, self.si, self.xi_key, self.si_key, self.ncalls = [], [], [], [], [], []
        self.positions = []

    def add(self, state, xyz):
        self.bias.append(_np(state.bias, numpy.float64))
        self.xi.append(_np(state.xi, numpy.float64).reshape(-1))
        self.si.append(_np(state.si, numpy.float64))
        self.xi_key.append(_key_data(state.xi_key))
        self.si_key.append(_key_data(state.si_key))
        self.ncalls.append(int(state.ncalls))
        self.positions.append(numpy.array(xyz, dtype=numpy.float64))

    def arrays(self, prefix=""):
        return {
            prefix + "bias": numpy.stack(self.bias),
            prefix + "xi": numpy.stack(self.xi),
            prefix + "si": numpy.stack(self.si),
            prefix + "xi_key": numpy.stack(self.xi_key),
            prefix + "si_key": numpy.stack(self.si_key),
            prefix + "ncalls": numpy.asarray(self.ncalls, dtype=numpy.int64),
            prefix + "positions": numpy.stack(self.positions),
        }


def _epoch_snapshot(state):
    """Training-related state at an epoch boundary (single-replica states)."""
    return dict(
        params=_np(state.nn.params, numpy.float64).reshape(-1),
        nn_mean=_np(state.nn.mean, numpy.float64).reshape(-1),
        nn_std=_np(state.nn.std, numpy.float64).reshape(-1),
        nn_packed=_leaves_flat(state.nn_packed),
        opt_state=_leaves_flat(state.opt_state),
        opt_step=_np(state.optimizer_global_step, numpy.int64).reshape(-1),
        loss_history=_np(state.loss_history, numpy.float64),
        fit_steps_history=_np(state.fit_steps_history, numpy.int64),
        snis=_np(state.snis_diagnostics_history, numpy.float64),
    )


# ---------------------------------------------------------------------------
# Single replica
# ---------------------------------------------------------------------------


def run_single(method, cfg):
    """Drive a single-replica method; returns a dictionary of numpy arrays."""
    helpers = FakeHelpers()
    md = FakeMD(cfg["system"], cfg["md"], 0)
    spe = int(cfg["steps_per_epoch"])
    total = int(cfg["epochs"]) * spe
    _, init, update = method.build(md.snapshot(), helpers)
    state = init()
    out = {}
    init_snap = _epoch_snapshot(state)
    out["init_params"] = init_snap["params"]
    out["init_nn_std"] = init_snap["nn_std"]
    rec = StepRecorder()
    epochs = []
    for step in range(total):
        state = update(md.snapshot(), state)
        rec.add(state, md.x)
        if (step + 1) % spe == 0:
            epochs.append(_epoch_snapshot(state))
        md.step(state.bias)
    out.update(rec.arrays())
    for key in epochs[0]:
        out["epoch_" + key] = numpy.stack([e[key] for e in epochs])
    return out


# ---------------------------------------------------------------------------
# Local multi-replica
# ---------------------------------------------------------------------------


class _FakeSampler:
    def __init__(self, ctx):
        self._ctx = ctx
        self.state = None

    @property
    def snapshot(self):
        return self._ctx.md.snapshot()

    def take_snapshot(self):
        return self._ctx.md.snapshot()

    callback = None

    def restore(self, snapshot):
        self._ctx.md.restore(snapshot)


class _Bare:
    pass


class FakeContext:
    """Replacement for a sampling context: one replica, fake dynamics."""

    def __init__(self, replica_id, replica, system, md, helpers):
        self.replica_id = replica_id
        self.md = FakeMD(system, md, replica_id)
        self.sampler = _FakeSampler(self)
        self.context = _Bare()
        self.recorder = StepRecorder()
        _, init, self._update = replica.build(self.md.snapshot(), helpers)
        self.sampler.state = init()

    def run(self, n):
        state = self.sampler.state
        for _ in range(int(n)):
            state = self._update(self.md.snapshot(), state)
            self.recorder.add(state, self.md.x)
            self.md.step(state.bias)
        self.sampler.state = state


def _pad_pairs(pair_lists, width):
    out = -numpy.ones((len(pair_lists), width, 2), dtype=numpy.int64)
    for i, pairs in enumerate(pair_lists):
        for j, (a, b) in enumerate(pairs):
            out[i, j] = (a, b)
    return out


def run_local_multi(method, cfg, module):
    """Drive the local multi-replica loop of ``module`` with fake contexts.

    ``module`` is the implementation module that defines ``_run_local_multi``,
    ``_make_local_sampling_contexts``, ``_apply_local_replica_updates`` and
    ``_compute_perwalker_si_postswap``.
    """
    helpers = FakeHelpers()
    n_rep = len(method.submethods)
    contexts = [
        FakeContext(rid, method.submethods[rid], cfg["system"], cfg["md"], helpers)
        for rid in range(n_rep)
    ]
    init_params = _np(method.initial_params, numpy.float64).reshape(-1)
    log = dict(params=[], opt=[], key=[], xi_pairs=[], si_pairs=[], pw_changed=[], pw_post=[])
    pw_pending = {}

    orig_make = module._make_local_sampling_contexts
    orig_apply = module._apply_local_replica_updates
    orig_pw = module._compute_perwalker_si_postswap

    def fake_make(method_or_result, context_generator, context_args, *args, **kwargs):
        return contexts

    def wrapped_apply(m, ctxs, params, si_pairs, xi_pairs):
        log["params"].append(_np(params, numpy.float64).reshape(-1))
        log["opt"].append(_leaves_flat(m.optimizer_state))
        log["key"].append(_key_data(m.key))
        log["xi_pairs"].append([(int(a), int(b)) for a, b in xi_pairs])
        log["si_pairs"].append([(int(a), int(b)) for a, b in si_pairs])
        if "post" in pw_pending:
            log["pw_changed"].append(pw_pending.pop("changed"))
            log["pw_post"].append(pw_pending.pop("post"))
        else:
            log["pw_changed"].append(numpy.zeros(n_rep, dtype=bool))
            log["pw_post"].append(None)
        return orig_apply(m, ctxs, params, si_pairs, xi_pairs)

    def wrapped_pw(si_last, mask_even, mask_odd, n_replicas):
        post, changed = orig_pw(si_last, mask_even, mask_odd, n_replicas)
        pw_pending["post"] = numpy.array(post, dtype=numpy.float64)
        pw_pending["changed"] = numpy.array(changed, dtype=bool)
        return post, changed

    module._make_local_sampling_contexts = fake_make
    module._apply_local_replica_updates = wrapped_apply
    module._compute_perwalker_si_postswap = wrapped_pw
    try:
        module._run_local_multi(
            method,
            context_generator=None,
            epochs=int(cfg["epochs"]),
            steps_per_epoch=int(cfg["steps_per_epoch"]),
            context_args={},
        )
    finally:
        module._make_local_sampling_contexts = orig_make
        module._apply_local_replica_updates = orig_apply
        module._compute_perwalker_si_postswap = orig_pw

    return _multi_arrays(method, list(enumerate(contexts)), init_params, log)


def _multi_arrays(method, contexts, init_params, log):
    """Assembles the arrays of a multi-replica run from its contexts and per-epoch log."""
    n_rep = len(method.submethods)
    out = {"init_params": init_params}
    for rid, ctx in contexts:
        out.update(ctx.recorder.arrays("r%d_" % rid))
        st = ctx.sampler.state
        out["r%d_final_xi" % rid] = _np(st.xi, numpy.float64).reshape(-1)
        out["r%d_final_si" % rid] = _np(st.si, numpy.float64)
        out["r%d_final_xi_key" % rid] = _key_data(st.xi_key)
        out["r%d_final_si_key" % rid] = _key_data(st.si_key)
        out["r%d_final_positions" % rid] = numpy.array(ctx.md.x, dtype=numpy.float64)
    out["epoch_params"] = numpy.stack(log["params"])
    out["epoch_opt_state"] = numpy.stack(log["opt"])
    out["epoch_method_key"] = numpy.stack(log["key"])
    width = max(1, n_rep // 2 + 1)
    out["epoch_xi_pairs"] = _pad_pairs(log["xi_pairs"], width)
    out["epoch_si_pairs"] = _pad_pairs(log["si_pairs"], width)
    out["epoch_pw_changed"] = numpy.stack(log["pw_changed"])
    if any(p is not None for p in log["pw_post"]):
        shape = next(p for p in log["pw_post"] if p is not None).shape
        out["epoch_pw_si_post"] = numpy.stack(
            [p if p is not None else numpy.full(shape, numpy.nan) for p in log["pw_post"]]
        )
    stats = list(method.last_checkpoint_epoch_stats)
    if not stats:  # ranks other than 0 do not record statistics
        return out
    names = sorted(k for k in stats[0] if not isinstance(stats[0][k], (list, tuple)))
    out["epoch_stat_names"] = numpy.asarray(names)
    out["epoch_stats"] = numpy.asarray(
        [[float(s[k]) for k in names] for s in stats], dtype=numpy.float64
    )
    return out


class FakeSamplingContext(FakeContext):
    """
    Stand-in for ``SamplingContext`` with the same constructor, for ``pysages.replicas``.

    The replica is the position given by ``context_args["replica_num"]``.
    """

    backend_name = "fake"

    def __init__(self, method, context_generator, callback=None, context_args={}, **kwargs):
        system, md, helpers, registry = self._setup
        replica_id = context_args["replica_num"]
        super().__init__(replica_id, method, system, md, helpers)
        if registry is not None:
            # the dynamics (and its random stream) outlive the context, as the engine would
            if replica_id in registry:
                self.md = registry[replica_id]
            else:
                registry[replica_id] = self.md
        self.method = method
        self.bind_kwargs = kwargs
        self.context = _Bare()
        self.sampler.callback = callback

    def __enter__(self):
        return self.context

    def __exit__(self, *exc_info):
        return False


def run_multi(method, cfg, comm=None, mds=None, previous=None, backend_kwargs=None):
    """
    Drive the multi-replica run of ``pysages.methods.vesper.run`` with fake contexts.

    ``pysages.replicas.core.SamplingContext`` is replaced by :class:`FakeSamplingContext` and the
    coupling and exchange of the run are wrapped to log, for every epoch, the parameters pushed to
    the replicas, the optimizer state and key of the method after the fit, and the pairs and
    walkers exchanged. With ``comm`` the replicas are distributed over its ranks and only the
    arrays of the replicas of this rank are returned. ``mds`` keeps the dynamics of the replicas
    between runs. ``previous`` is the ``__result__`` of an earlier run to continue from.
    ``backend_kwargs`` are given to ``run`` like the options of the backend; the contexts keep
    what they were bound with as ``bind_kwargs``.
    """
    from pysages.methods.vesper import coupling as module
    from pysages.methods.vesper import run
    from pysages.replicas import core

    helpers = FakeHelpers()
    n_rep = len(method.submethods)
    contexts = {}
    init_params = _np(method.initial_params, numpy.float64).reshape(-1)
    log = dict(params=[], opt=[], key=[], xi_pairs=[], si_pairs=[], pw_changed=[], pw_post=[])

    class Context(FakeSamplingContext):
        _setup = (cfg["system"], cfg["md"], helpers, mds)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            contexts[self.replica_id] = self

    orig_sync = module.VesperCoupling.synchronize
    orig_call = module.VesperExchange.__call__

    def synchronize(self, replicas, timestep):
        orig_sync(self, replicas, timestep)
        m = self.method
        log["params"].append(_np(m.initial_params, numpy.float64).reshape(-1))
        log["opt"].append(_leaves_flat(m.optimizer_state))
        log["key"].append(_key_data(m.key))
        for name in ("xi_pairs", "si_pairs"):
            log[name].append([])
        log["pw_changed"].append(numpy.zeros(n_rep, dtype=bool))
        log["pw_post"].append(None)

    def call(self, replicas, timestep=0):
        orig_call(self, replicas, timestep)
        log["xi_pairs"][-1] = [(int(a), int(b)) for a, b in self.xi_pairs]
        log["si_pairs"][-1] = [(int(a), int(b)) for a, b in self.si_pairs]
        if self.pw_si_post is not None:
            log["pw_changed"][-1] = numpy.array(self.pw_changed, dtype=bool)
            log["pw_post"][-1] = numpy.array(self.pw_si_post, dtype=numpy.float64)

    saved = core.SamplingContext
    core.SamplingContext = Context
    module.VesperCoupling.synchronize = synchronize
    module.VesperExchange.__call__ = call
    try:
        result = run(
            method if previous is None else previous,
            lambda **kwargs: None,
            0,
            comm=comm,
            **(backend_kwargs or {}),
        )
    finally:
        core.SamplingContext = saved
        module.VesperCoupling.synchronize = orig_sync
        module.VesperExchange.__call__ = orig_call
    out = _multi_arrays(method, sorted(contexts.items()), init_params, log)
    out["__result__"] = result
    return out


def _tree_bytes(tree):
    import jax.tree_util as tu

    leaves, _ = tu.tree_flatten_with_path(tree)
    return {tu.keystr(path): numpy.asarray(leaf).tobytes() for path, leaf in leaves}


def continuation_mismatches(
    straight, first, second, epochs_first, steps_per_epoch, straight_method, method
):
    """
    Names of the arrays in which a run of ``a + b`` epochs differs from the runs of ``a`` epochs
    and ``b`` more epochs continued from its result (all as returned by :func:`run_multi`).

    The per-step arrays of every replica, the parameters, optimizer state, method key and pairs
    exchanged of every epoch, the final states, and the key, optimizer state, parameters and
    exchange state of the method (``straight_method`` ran the straight run, ``method`` the
    continued one) are compared bitwise.
    """
    cut = int(epochs_first) * int(steps_per_epoch)
    bad = []

    def check(name, expected, obtained):
        if not compare_arrays(expected, obtained)[0]:
            bad.append(name)

    for name in sorted(straight):
        value = straight[name]
        if name == "__result__" or name in ("init_params", "epoch_stat_names", "epoch_stats"):
            continue
        if name.startswith("epoch_"):
            check(name + "[first]", value[:epochs_first], first[name])
            check(name + "[second]", value[epochs_first:], second[name])
        elif "_final_" in name:
            check(name, value, second[name])
        else:  # per-step arrays
            check(name + "[first]", value[:cut], first[name])
            check(name + "[second]", value[cut:], second[name])
    straight_result, second_result = straight["__result__"], second["__result__"]
    if _tree_bytes(straight_result.states) != _tree_bytes(second_result.states):
        bad.append("final states")
    for what in ("_replicas_exchange_state", "key", "optimizer_state", "initial_params"):
        if _tree_bytes(getattr(straight_method, what)) != _tree_bytes(getattr(method, what)):
            bad.append(what)
    return bad


# ---------------------------------------------------------------------------
# Diagnostics (not part of the golden record): how often the force clip is active
# ---------------------------------------------------------------------------


def clip_activity(method, cfg, record, replica_prefixes):
    """Count walker evaluations whose raw force norm exceeds ``gradient_clip_kT``.

    Reads the method only through ``model.apply`` and ``layout``.  The network parameters are
    constant within an epoch, so the parameters in force at each step are the initial ones for
    epoch 1 and the recorded end-of-epoch parameters afterwards.
    """
    import jax
    import jax.numpy as jnp

    from pysages.ml.utils import pack

    clip = cfg["kwargs"].get("gradient_clip_kT")
    if clip is None:
        return None
    spe = int(cfg["steps_per_epoch"])
    params = [record["init_params"]] + list(record["epoch_params"][:-1])
    layout = method.layout

    def energy(packed, x):
        return method.model.apply(packed, x.reshape(1, -1)).squeeze()

    grad_fn = jax.jit(jax.vmap(jax.grad(energy, argnums=1), in_axes=(None, 0)))
    total = active = 0
    steps_active = 0
    for prefix in replica_prefixes:
        xi, si = record[prefix + "xi"], record[prefix + "si"]
        steps = xi.shape[0]
        for t in range(steps):
            packed = pack(jnp.asarray(params[t // spe]), layout)
            pts = numpy.concatenate([xi[t].reshape(1, -1), si[t]], axis=0)
            norms = numpy.linalg.norm(numpy.asarray(grad_fn(packed, jnp.asarray(pts))), axis=1)
            hit = norms > float(clip)
            total += hit.size
            active += int(hit.sum())
            steps_active += int(hit.any())
    return dict(evaluations=total, clipped=active, steps_with_clip=steps_active)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def compare_arrays(a, b):
    """Bitwise comparison of two arrays; returns ``(equal, max_abs_diff)``."""
    a, b = numpy.asarray(a), numpy.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False, float("inf")
    if a.dtype.kind in "fc":
        equal = a.tobytes() == b.tobytes()
        both_nan = numpy.isnan(a) & numpy.isnan(b)
        diff = numpy.where(both_nan, 0.0, numpy.abs(a.astype(numpy.float64) - b))
        return equal, float(numpy.max(diff)) if diff.size else 0.0
    if a.dtype.kind in "biu":
        equal = bool(numpy.array_equal(a, b))
        diff = numpy.abs(a.astype(numpy.float64) - b.astype(numpy.float64))
        return equal, float(numpy.max(diff)) if diff.size else 0.0
    return bool(numpy.array_equal(a, b)), 0.0
