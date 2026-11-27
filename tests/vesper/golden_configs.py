# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Golden-output configurations for the VESPER method.

Every configuration is a plain dictionary:

* ``system``: fake-system description (atoms, dihedral CVs, grid, restraints);
* ``md``: parameters of the host-side fake dynamics (see ``harness.py``);
* ``kwargs``: keyword arguments of the ``VESPER`` constructor, except ``cvs``, ``grid``,
  ``xi_restraints`` and ``si_restraints``, which the harness builds from ``system``;
* ``epochs`` / ``steps_per_epoch``: run length (also passed to ``VESPER``).

Values are the production values unless the "SCALED" notes below say otherwise.
Constructor keywords that the method never reads (they are accepted and ignored by the
reference implementation) are left out, for example ``adamw_weight_decay``, ``gauge_*``,
``model_seed``, ``seed_*_stride``, ``loss_terms_max_samples``, ``history_save_stride``,
``xi_batch_size``, ``si_batch_size``, ``reg_anneal_*`` and ``periodic_input_gain_mode``.
The model-initialisation seed is the ``seed`` keyword.
"""

import copy
import math

import numpy

KB_KJMOL_K = 0.00831446261815324  # Boltzmann constant in kJ/(mol K), SI 2019 values
EPOCHS = 3
STEPS_PER_EPOCH = 25
PI = math.pi


def _kT(temperature):
    return KB_KJMOL_K * temperature


def _ladder_alphas(n, gamma_min, gamma_max):
    # Same formula as the production driver: alpha = 1 / geomspace(gamma_min, gamma_max, n).
    if n == 1:
        return [1.0 / float(gamma_min)]
    gammas = numpy.geomspace(float(gamma_min), float(gamma_max), int(n)).astype(float).tolist()
    return [1.0 / g for g in gammas]


# ---------------------------------------------------------------------------
# ADP (single replica)
#
# Production values: model SIRENS, topology (32,), omega_0 16, periodic embedding, ADAMW,
#   cautious mask, soft clip, SNIS thresholds 5 / 8 and ESS 0.2, optimizer and gradient clip
#   disabled, alpha 0.01, kT at 298.15 K, gamma_si 10, dt_si 0.002, hist_periods_xi 1,
#   mean-grad / ISM / Sobolev / force weights 0, force_smooth_window 30, seed 42, grid
#   [-pi, pi]^2 periodic, no restraints, CVs: dihedrals (4, 6, 8, 14) and (6, 8, 14, 16).
# Checkpoint-0 values applied by the production driver (smooth schedule enabled, plateau
#   controller "and_gate_v35" with a fresh state):
#   max_iters = round(cosine(K_INIT=80, K_FINAL=5, t=0) / 5) * 5 = 80
#   learning rate = SMOOTH_LR_INIT = 3e-4, gamma_theta = 1 / 3e-4
#   optimizer_damp_lambda = cosine(1.0, 1.0, 0) = 1.0, ema_decay = 0, averaging_mode "ema"
#   (the schedule forces "ema" with decay 0, which is a no-op average).
# SCALED for test size: n_walkers_si 10000 -> 64, steps_per_epoch 1000 -> 25,
#   hist_periods_si 1000 -> 25 (one auxiliary snapshot per epoch, as in production),
#   si_training_samples stays 1.0 (production keeps all walkers), epochs 50 -> 3,
#   grid shape kept at (100, 100).
# ---------------------------------------------------------------------------
_ADP_KWARGS = dict(
    alphas=[0.01],
    re=False,
    kT=_kT(298.15),
    topology=(32,),
    params=None,
    epochs=EPOCHS,
    model="SIRENS",
    optimizer_type="ADAMW",
    l2_reg=0.0,
    steps_per_epoch=STEPS_PER_EPOCH,
    ema_decay=0.0,
    max_iters=80,
    n_walkers_si=64,
    gamma_si=10.0,
    gamma_xi=100.0,
    dt_xi=0.002,
    dt_si=0.002,
    output_freq=10,
    gamma_theta=1.0 / 3e-4,
    hist_periods_xi=1,
    hist_periods_si=STEPS_PER_EPOCH,
    hist_offsets=0,
    re_exclude_replicas=(),
    re_interval=1,
    optimizer_damp_lambda=1.0,
    replica_loss_weights=None,
    lr_schedule=None,
    batch_fraction=0.0,
    snis_delta_x=5.0,
    snis_delta_s=5.0,
    snis_delta_x_hard=8.0,
    snis_delta_s_hard=8.0,
    snis_logw_quantile_x=None,
    snis_logw_quantile_s=None,
    snis_percentage_size_x=None,
    snis_percentage_size_s=None,
    snis_ess_threshold_x=0.2,
    snis_ess_threshold_s=0.2,
    trust_rho=0.0,
    extragradient_enabled=False,
    lr_floor_scalar=0.05,
    cos_ema_beta=0.1,
    log_lr_kappa=0.5,
    cos_target=0.05,
    polyak_enabled=True,
    polyak_decay=0.99,
    lr_plateau_driver="and_gate_v35",
    bema_decay=0.99,
    readout_bema_enabled=False,
    target_network_enabled=False,
    adaptive_anneal_enabled=True,
    soft_clip_enabled=True,
    cautious_mask=True,
    antithetic_si=False,
    snis_ref_enabled=False,
    snis_ref_tau=1.0,
    natgrad_enabled=False,
    natgrad_lambda=1.0,
    natgrad_subsample=1000,
    force_anneal_enabled=False,
    grad_residual_enabled=False,
    grad_residual_ema_decay=0.9,
    grad_residual_hill_exp=2.0,
    k_cool_enabled=False,
    k_cool_min=5,
    k_cool_hill_exp=8.0,
    sf_beta=0.9,
    sf_warmup_steps=0,
    grad_ema_decay=0.0,
    periodic_axes=(True, True),
    xi_warmup_steps=0,
    si_warmup_steps=0,
    re_warmup_steps=0,
    mean_grad_weights=0.0,
    ism_weights=[0.0, 0.0],
    force_weights=0.0,
    force_smooth_window=30,
    force_sobolev=False,
    force_sobolev_frozen_ref=False,
    sobolev_weights=0.0,
    energy_unit="kbT",
    ev_per_energy_unit=1.0 / _kT(298.15),
    ema_epoch=0,
    averaging_mode="ema",
    averaging_start_epoch=0,
    si_training_samples=1.0,
    seed=42,
    use_periodic_embedding=True,
    siren_omega_0=16.0,
    gradient_clip_kT=None,
    optimizer_grad_clip_norm=None,
)

_MD_SINGLE = dict(seed=1234, mobility=1.0e-3, kT=0.25, k_restoring=20.0, init_jitter=0.0)


def _grid(dims, shape):
    return dict(lower=[-PI] * dims, upper=[PI] * dims, shape=list(shape), periodic=True)


ADP = dict(
    name="adp",
    kind="single",
    epochs=EPOCHS,
    steps_per_epoch=STEPS_PER_EPOCH,
    system=dict(
        n_atoms=24,
        structure_seed=11,
        structure_scale=0.25,
        dihedrals=[[4, 6, 8, 14], [6, 8, 14, 16]],
        grid=_grid(2, (100, 100)),
        restraints=None,
    ),
    md=dict(_MD_SINGLE),
    kwargs=copy.deepcopy(_ADP_KWARGS),
)

# adp_nosnis: identical to adp with every SNIS threshold disabled (-1.0), which freezes the
# non-SNIS minibatch fitting path.
ADP_NOSNIS = copy.deepcopy(ADP)
ADP_NOSNIS["name"] = "adp_nosnis"
for _k in (
    "snis_delta_x",
    "snis_delta_s",
    "snis_delta_x_hard",
    "snis_delta_s_hard",
    "snis_ess_threshold_x",
    "snis_ess_threshold_s",
):
    ADP_NOSNIS["kwargs"][_k] = -1.0


# ---------------------------------------------------------------------------
# ATP (single replica, 3 and 6 dihedral CVs)
#
# Production values (ATP environments): same switches as ADP, topology (14, 4), omega_0 16,
#   gamma_si 100, dt_si 0.002, gradient_clip_kT 50, seed 42, grid [-pi, pi]^D periodic
#   (6-CV grid shape 8^6, 3-CV grid shape 32^3), no restraints, optimizer clip disabled,
#   max_iters 80 and learning rate 3e-4 at checkpoint 0 (same derivation as ADP; the
#   ATP drivers carry the same schedule code), damp lambda 1.0.
#   CVs 6-CV: (4,6,8,14) (16,14,8,6) (14,16,18,24) (26,24,18,16) (24,26,28,34) (36,34,28,26).
#   CVs 3-CV: (4,6,8,14) (14,16,18,24) (24,26,28,34).
# SCALED for test size: n_walkers_si 20000 -> 64, steps_per_epoch 1000 -> 25,
#   hist_periods_si 1000 -> 25, epochs 100 -> 3.
#   Warm-up: production xi/si/re warm-up is 10000 steps (10 epochs). Scaled to 25 steps
#   (1 epoch) so that epoch 1 runs in the warm-up regime (no bias, auxiliary walkers feel no
#   force) and epochs 2 and 3 run in the training regime.
# ---------------------------------------------------------------------------
def _atp_kwargs(dims):
    kw = copy.deepcopy(_ADP_KWARGS)
    kw.update(
        topology=(14, 4),
        gamma_si=100.0,
        n_walkers_si=64,
        gradient_clip_kT=50.0,
        periodic_axes=(True,) * dims,
        ism_weights=[0.0] * dims,
        force_smooth_window=0,
        xi_warmup_steps=STEPS_PER_EPOCH,
        si_warmup_steps=STEPS_PER_EPOCH,
        re_warmup_steps=STEPS_PER_EPOCH,
        optimizer_damp_lambda=1.0,
    )
    return kw


ATP6 = dict(
    name="atp6",
    kind="single",
    epochs=EPOCHS,
    steps_per_epoch=STEPS_PER_EPOCH,
    system=dict(
        n_atoms=40,
        structure_seed=21,
        structure_scale=0.25,
        dihedrals=[
            [4, 6, 8, 14],
            [16, 14, 8, 6],
            [14, 16, 18, 24],
            [26, 24, 18, 16],
            [24, 26, 28, 34],
            [36, 34, 28, 26],
        ],
        grid=_grid(6, (8,) * 6),
        restraints=None,
    ),
    md=dict(_MD_SINGLE, seed=2234),
    kwargs=_atp_kwargs(6),
)

ATP3 = dict(
    name="atp3",
    kind="single",
    epochs=EPOCHS,
    steps_per_epoch=STEPS_PER_EPOCH,
    system=dict(
        n_atoms=40,
        structure_seed=31,
        structure_scale=0.25,
        dihedrals=[[4, 6, 8, 14], [14, 16, 18, 24], [24, 26, 28, 34]],
        grid=_grid(3, (32,) * 3),
        restraints=None,
    ),
    md=dict(_MD_SINGLE, seed=3234),
    kwargs=_atp_kwargs(3),
)


# ---------------------------------------------------------------------------
# Chignolin ladder (local multi-replica, replica exchange on)
#
# Production values (production ladder launcher and driver): topology (48, 24), omega_0 1.0,
#   periodic embedding, ADAMW, T = 340 K, gamma_si 100, gamma_xi 10, dt_si = dt_xi = 2.0
#   (used as given, no unit conversion), gamma_theta 10000 (learning rate 1e-4), max_iters 100,
#   optimizer gradient clip norm 1.0, gradient_clip_kT 10, soft clip and cautious mask on,
#   SNIS thresholds off (-1), warm-ups 0, mean-grad / ISM / Sobolev / force weights 0,
#   averaging "ema" with decay 0.99, restraints on both xi and si (box +-(pi + 0.1), k = 100),
#   grid shape (2,)*D, periodic axes, replica exchange every epoch, block auxiliary swaps
#   (perwalker in `ladder_perwalker`), concurrent_local_replicas False, ladder
#   alpha = 1 / geomspace(gamma 1 .. 18, K), seed 42.
# SCALED for test size: K 12 -> 4 (3 for the per-walker variant), 17 dihedral CVs -> 4 (indices
#   are arbitrary atoms of a 24-atom fake system), n_walkers_si 100000 -> 32,
#   si_training_samples 5000/100000 = 0.05 -> 0.25 (8 of 32 walkers kept, so the subsample
#   path runs), steps_per_epoch 5000 -> 25, hist_periods_si 5000 -> 25, epochs 3,
#   output_freq 1 (epoch statistics recorded every epoch), ema_epoch / averaging_start_epoch
#   400 -> 1 so the averaging branch is exercised in epochs 2 and 3.
# ---------------------------------------------------------------------------
def _chig_kwargs(n_rep, si_swap_mode):
    kw = copy.deepcopy(_ADP_KWARGS)
    dims = 4
    kw.update(
        alphas=_ladder_alphas(n_rep, 1.0, 18.0),
        re=True,
        kT=_kT(340.0),
        topology=(48, 24),
        siren_omega_0=1.0,
        max_iters=100,
        n_walkers_si=32,
        gamma_si=100.0,
        gamma_xi=10.0,
        dt_xi=2.0,
        dt_si=2.0,
        output_freq=1,
        gamma_theta=10000.0,
        optimizer_damp_lambda=0.0,
        snis_delta_x=-1.0,
        snis_delta_s=-1.0,
        snis_delta_x_hard=-1.0,
        snis_delta_s_hard=-1.0,
        snis_ess_threshold_x=-1.0,
        snis_ess_threshold_s=-1.0,
        lr_plateau_driver="nn_delta",
        adaptive_anneal_enabled=True,
        gradient_clip_kT=10.0,
        optimizer_grad_clip_norm=1.0,
        periodic_axes=(True,) * dims,
        ism_weights=0.0,
        force_smooth_window=0,
        ema_decay=0.99,
        ema_epoch=1,
        averaging_mode="ema",
        averaging_start_epoch=1,
        si_training_samples=0.25,
        si_swap_mode=si_swap_mode,
        concurrent_local_replicas=False,
        local_replica_workers=1,
        snis_ref_tau=1.0,
        ev_per_energy_unit=1.0 / _kT(340.0),
    )
    return kw


def _chig_system():
    pi1 = PI + 0.1
    return dict(
        n_atoms=24,
        structure_seed=41,
        structure_scale=0.25,
        dihedrals=[[0, 4, 21, 23], [1, 3, 5, 7], [2, 6, 10, 14], [8, 12, 16, 20]],
        grid=_grid(4, (2,) * 4),
        restraints=dict(lower=[-pi1] * 4, upper=[pi1] * 4, kl=[100.0] * 4, ku=[100.0] * 4),
    )


_MD_MULTI = dict(seed=4234, mobility=1.0e-3, kT=0.25, k_restoring=20.0, init_jitter=0.05)

CHIGNOLIN_LRE = dict(
    name="chignolin_lre",
    kind="multi",
    epochs=EPOCHS,
    steps_per_epoch=STEPS_PER_EPOCH,
    system=_chig_system(),
    md=dict(_MD_MULTI),
    kwargs=_chig_kwargs(4, "block"),
)

LADDER_PERWALKER = dict(
    name="ladder_perwalker",
    kind="multi",
    epochs=EPOCHS,
    steps_per_epoch=STEPS_PER_EPOCH,
    system=_chig_system(),
    md=dict(_MD_MULTI, seed=5234),
    kwargs=_chig_kwargs(3, "perwalker"),
)

# ---------------------------------------------------------------------------
# TEST-ONLY clip variants.  NOT paper or production values: gradient_clip_kT is lowered far
# below production (50 for ATP, 10 for the ladder) so that the force-clip branch engages for a
# sizable fraction of walker evaluations; with production values it never engages at test size.
# Everything else equals the parent configuration.
# ---------------------------------------------------------------------------
ATP6_CLIP_KT = 2.0
CHIGNOLIN_CLIP_KT = 0.1

ATP6_CLIP = copy.deepcopy(ATP6)
ATP6_CLIP["name"] = "atp6_clip"
ATP6_CLIP["kwargs"]["gradient_clip_kT"] = ATP6_CLIP_KT

CHIGNOLIN_LRE_CLIP = copy.deepcopy(CHIGNOLIN_LRE)
CHIGNOLIN_LRE_CLIP["name"] = "chignolin_lre_clip"
CHIGNOLIN_LRE_CLIP["kwargs"]["gradient_clip_kT"] = CHIGNOLIN_CLIP_KT

CONFIGS = {
    c["name"]: c
    for c in (
        ADP,
        ADP_NOSNIS,
        ATP6,
        ATP3,
        CHIGNOLIN_LRE,
        LADDER_PERWALKER,
        ATP6_CLIP,
        CHIGNOLIN_LRE_CLIP,
    )
}
