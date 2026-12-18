#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
160: T, Vp (and Vs), density vs depth for a few accepted models of a run, coloured by BML state.

Models are accepted steps after burn-in (profiles are written only at accepted steps:
profile_sNNNNN.npz). For each state, N_PER_STATE models are picked at random (PICK=random)
or the lowest-misfit ones (PICK=best).

  python 160.profiles_by_state.py                                  a75 (Fe-S-C), whole planet
  RUNS=chain_a75_YM20,chain_a79_YM20 python 160.profiles_by_state.py   one figure per run
  ZOOM=1 python 160.profiles_by_state.py                           depth 1300-2100 km (BML, CMB)
  DEPTH=1000,2400 python 160.profiles_by_state.py                  any depth window (km)
  PICK=best N=10 python 160.profiles_by_state.py
  SAVE_FIG=1 ...                                                   save to FIG_DIR

States from the profile's h_solid_km / h_liquid_km (same rule as 68, 75, 113):
none = BML < 1 km, solid = no liquid, molten = no solid, layered = both.
"""
import os, glob, json, re
import numpy as np
import matplotlib.pyplot as plt
import mars_config as cfg

RUNS        = os.environ.get('RUNS', 'chain_a75_YM20').split(',')
CHAIN_DIR   = os.environ.get('MCMC_DIR', cfg.MCMC_DIR)
N_PER_STATE = int(os.environ.get('N', '15'))
PICK        = os.environ.get('PICK', 'random')          # 'random' or 'best'
BURN_FRAC   = 1/3
MIN_STEPS   = 400
SEED        = 160
SHOW_VS     = os.environ.get('SHOW_VS', '1') == '1'    # Vs as dashed lines in the Vp panel
SAVE_FIG    = os.environ.get('SAVE_FIG') == '1'
R_MARS      = 3389.5
FS          = 15
if os.environ.get('DEPTH'):
    DEPTH = tuple(float(v) for v in os.environ['DEPTH'].split(','))
elif os.environ.get('ZOOM') == '1':
    DEPTH = (1300.0, 2100.0)
else:
    DEPTH = (0.0, R_MARS)

STATES      = ['none', 'solid', 'layered', 'molten']
STATE_COLOR = {'none': '#999999', 'solid': '#4E6E8E',
               'layered': '#7B9E87', 'molten': '#CD5C5C'}
LABEL       = {'chain_a75_YM20': 'a75 Fe-S-C', 'chain_a79_YM20': 'a79 Fe-S-H',
               'chain_a64_YM20': 'a64 Fe-S (no SKS)', 'chain_a85_YM20': 'a85 Fe-S-C, Wieczorek crust'}
plt.rcParams['font.family'] = 'DejaVu Sans'


def load_jsonl(path):
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return out


def state_of(hs, hl, H):
    if H < 1.0:
        return 'none'
    if hl < 1.0:
        return 'solid'
    if hs < 1.0:
        return 'molten'
    return 'layered'


def candidates(prefix):
    """(npz path, misfit, state) for every accepted step after burn-in."""
    out = []
    for d in sorted(glob.glob(os.path.join(CHAIN_DIR, f'{prefix}_[0-9][0-9]'))):
        fp = os.path.join(d, 'chain.jsonl')
        if not os.path.exists(fp):
            continue
        R = load_jsonl(fp)
        if len(R) < MIN_STEPS:
            continue
        misfit = {r['step']: r['misfit'] for r in R}
        bml = {r['step']: r['params']['BML_thickness'] for r in R}
        s0 = R[int(len(R)*BURN_FRAC)]['step']
        for f in glob.glob(os.path.join(d, 'profile_s*.npz')):
            s = int(re.search(r'profile_s(\d+)\.npz', f).group(1))
            if s < s0 or s not in misfit:
                continue
            out.append((f, misfit[s], s, bml[s]))
    return out


def pick(prefix):
    cand = candidates(prefix)
    if not cand:
        raise SystemExit(f'no profiles for {prefix} in {CHAIN_DIR}')
    rng = np.random.default_rng(SEED)
    # the state needs the profile (h_solid, h_liquid): go through the candidates in order
    # (random or by misfit) and fill each state up to N_PER_STATE; rare states may get fewer
    order = (np.argsort([c[1] for c in cand]) if PICK == 'best'
             else rng.permutation(len(cand)))
    chosen = {s: [] for s in STATES}
    for i in order:
        f, mis, step, H = cand[i]
        if all(len(v) >= N_PER_STATE for v in chosen.values()):
            break
        try:
            z = np.load(f, allow_pickle=True)
            st = state_of(float(z['h_solid_km'][0]), float(z['h_liquid_km'][0]), H)
        except Exception:
            continue
        if len(chosen[st]) < N_PER_STATE:
            chosen[st].append((f, mis))
    print(f'{prefix}: {len(cand)} accepted profiles after burn-in; picked ' +
          ', '.join(f'{s} {len(v)}' for s, v in chosen.items()))
    return chosen


def draw(prefix):
    chosen = pick(prefix)
    ncol = 3
    fig, axes = plt.subplots(1, ncol, figsize=(16, 9), sharey=True)
    xr = [[np.inf, -np.inf] for _ in range(ncol)]        # x range inside the depth window

    def upd(i, x, dep):
        m = (dep >= DEPTH[0]) & (dep <= DEPTH[1]) & np.isfinite(x)
        if m.any():
            xr[i][0] = min(xr[i][0], np.min(x[m])); xr[i][1] = max(xr[i][1], np.max(x[m]))

    for st in STATES:
        for f, mis in chosen[st]:
            z = np.load(f, allow_pickle=True)
            dep = z['z_km']
            kw = dict(color=STATE_COLOR[st], lw=0.9, alpha=0.7)
            vs = np.where(z['Vs'] > 0.01, z['Vs'], np.nan)   # liquid (BML, core): no Vs line at 0
            axes[0].plot(z['T_K'], dep, **kw); upd(0, z['T_K'], dep)
            axes[1].plot(z['Vp'], dep, **kw); upd(1, z['Vp'], dep)
            if SHOW_VS:
                axes[1].plot(vs, dep, ls='--', **dict(kw, lw=0.7)); upd(1, vs, dep)
            axes[2].plot(z['rho'], dep, **kw); upd(2, z['rho'], dep)
    # legend: one entry per state that has models
    for st in STATES:
        if chosen[st]:
            axes[0].plot([], [], color=STATE_COLOR[st], lw=2.5, label=f'{st} (n={len(chosen[st])})')
    axes[0].legend(fontsize=12, loc='lower left' if DEPTH[1] > 2500 else 'best')

    labels = ['T (K)', r'$V_P$ (solid), $V_S$ (dashed) (km/s)' if SHOW_VS else r'$V_P$ (km/s)',
              r'$\rho$ (g/cm$^3$)']
    for i, (ax, lab) in enumerate(zip(axes, labels)):
        if np.isfinite(xr[i][0]):
            pad = 0.04*(xr[i][1] - xr[i][0])
            ax.set_xlim(xr[i][0] - pad, xr[i][1] + pad)
        ax.set_xlabel(lab, fontsize=FS)
        ax.set_ylim(DEPTH[1], DEPTH[0])
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=14)
    axes[0].set_ylabel('Depth (km)', fontsize=FS)
    title = LABEL.get(prefix, prefix)
    fig.suptitle(f'{title}: {PICK} {N_PER_STATE} accepted models per BML state', fontsize=FS + 1)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if SAVE_FIG:
        os.makedirs(cfg.FIG_DIR, exist_ok=True)
        tag = 'zoom' if DEPTH != (0.0, R_MARS) else 'full'
        out = os.path.join(cfg.FIG_DIR, f'160_{prefix}_{PICK}_{tag}.png')
        fig.savefig(out, dpi=200)
        print(f'saved {out}')
    plt.show()


for prefix in RUNS:
    draw(prefix)
