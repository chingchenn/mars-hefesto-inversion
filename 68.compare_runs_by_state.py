#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 68: parameter distributions of several runs, one figure per BML state
#      (was 157; renumbered 11/23 to fill a gap)
#      12/7 v2: default is the C vs H comparison a75 (Fe-S-C) vs a79 (Fe-S-H), with a64 (Fe-S, no SKS)
#      as a grey reference; added panels for the misfit terms, SKS residual and total light element.
#
#   python 68.compare_runs_by_state.py               C vs H (a64, a75, a79; default)
#   RUN_SET=COMP python 68.compare_runs_by_state.py  C runs: a75 YM20, a77 TA, a78 EH45
#   SKS_SIGMA=10 python 68.compare_runs_by_state.py  reweight the --sks_sigma 30 runs to sigma 10
#                                                    (same weight as 158: exp(-(y10 - y30)/2))
#   SAVE_FIG=1 to save to FIG_DIR
#
# misfit_tt of a run with --sks includes the SKS-PP datum (S1000a event = mean of SS-PP and SKS-PP),
# so a64's misfit_tt is not directly comparable with a75/a79; a75 vs a79 is (same likelihood).
# Comparing posterior misfits is NOT a model comparison (no evidence / Bayes factor): C and H have
# different priors on the 9th parameter.
#
# Panels: step histograms (density), one colour per run, dashed line = run median.
# A run without a parameter (a64 has no w_C) is simply absent from that panel.
# States from h_solid_km / h_liquid_km (same as 153/63v3); 'all' = every state pooled.
# Burn-in 0.4 per chain (same as 63v2/81). Stage-1 runs (a70/a71, 1500 steps) are not converged:
# compare shapes, not small shifts.
# The terminal table prints median [5, 95] per run and state for every panel.
import os, glob, json
import numpy as np
import matplotlib.pyplot as plt
from mars_config import MCMC_DIR, FIG_DIR

RUN_SET = os.environ.get('RUN_SET', 'CH')
RUN_SETS = {
    'CH':   {'a64': ('chain_a64_YM20', '#999999'),       # Fe-S, no SKS (reference)
             'a75': ('chain_a75_YM20', '#CD5C5C'),       # Fe-S-C, C <= 6.7 %, hard SKS, sigma 30
             'a79': ('chain_a79_YM20', '#1F5FA8')},      # Fe-S-H, H <= 1.8 %, hard SKS, sigma 30
    'COMP': {'a75': ('chain_a75_YM20', '#CD5C5C'),       # YM20
             'a77': ('chain_a77_TA',   '#2CA02C'),       # TA
             'a78': ('chain_a78_EH45', '#7B3294')},      # EH45
    # old stage-1 / truncated runs (not converged, kept only for the record)
    'OLD_C': {'a64': ('chain_a64_YM20', 'g'), 'a70': ('chain_a70_YM20', '#CD5C5C'),
              'a72': ('chain_a72_YM20', '#8B0000'), 'a74': ('chain_a74_YM20', '#FF8C00')},
    'OLD_H': {'a64': ('chain_a64_YM20', 'g'), 'a71': ('chain_a71_YM20', '#4E6E8E'),
              'a73': ('chain_a73_YM20', '#00008B')},
}
RUNS = RUN_SETS[RUN_SET]
CHAIN_DIR   = os.environ.get('MCMC_DIR', MCMC_DIR)
SKS_SIGMA   = float(os.environ.get('SKS_SIGMA', '30'))   # 30 = as run; 10 = reweight
SKS_OBS, SKS_SIG_RUN, RES_CAP, N_PH_S1000A = 339.3, 30.0, 10.0, 2
STATES_SHOW = ['solid', 'layered', 'molten', 'all']
BURN_FRAC   = 1/3           # same as the 12/1 tables
MIN_STEPS   = 400
EXCLUDE     = ['chain_a71_YM20_10', 'chain_a71_YM20_12']   # stuck without SKS (155)
MIN_N       = 50          # fewer samples than this in a state -> run not drawn in that figure
NBINS       = 40
SAVE_FIG    = os.environ.get('SAVE_FIG') == '1'
FS          = 14
plt.rcParams['font.family'] = 'DejaVu Sans'

# panel: (key, label, range)   key in params or in the record; R_scs, R_bml_top derived
PANELS = [('T_lit', 'T_lit [K]', (1000, 2600)), ('P_lit', 'P_lit [GPa]', (1.4, 9.0)),
          ('Mg#', 'Mg#', (0.5, 0.9)), ('T_core', 'T_core [K]', (1550, 3600)),
          ('Mg#_bulk_bml', 'Mg#_bulk_bml', (0.2, 0.9)), ('BML_thickness', 'BML_thickness [km]', (0, 400)),
          ('w_S', 'w_S', (0.0, 0.365)), ('R_cmb', 'R_cmb [km]', (1400, 1900)),
          ('w_C', 'w_C', (0.0, 0.067)), ('w_H', 'w_H', (0.0, 0.018)),
          ('R_bml_top', 'R_bml_top [km]', (1550, 2200)), ('R_scs', 'R_scs [km]', (1550, 2000)),
          ('rho_core_mean', r'core $\rho$ mean [g/cm$^3$]', (5.8, 8.2)),
          ('Vp_core_cmb', 'core Vp at CMB [km/s]', (4.3, 6.0)), ('misfit_tt', 'misfit_tt', (15, 30)),
          ('w_LE', 'w_S + w_X (total light element)', (0.0, 0.30)),
          ('sks_res', 'SKS-PP residual [s] (pred - obs)', (-80, 80)),
          ('mass_sigma', '|mass residual| [sigma]', (0, 4)), ('moi_sigma', '|MoI residual| [sigma]', (0, 4)),
          ('misfit', 'total misfit', (15, 35))]


def load_jsonl(path):
    recs = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return recs


def state(r):
    if r['params']['BML_thickness'] < 1.0:
        return 'none'
    hs, hl = r.get('h_solid_km'), r.get('h_liquid_km')
    if hs is None or hl is None:
        return 'fail'
    if hl < 1:
        return 'solid'
    if hs < 1:
        return 'molten'
    return 'layered'


# ── load ────────────────────────────────────────────────────────────────────
data = {}
for run, (prefix, col) in RUNS.items():
    recs = []
    for d in sorted(glob.glob(os.path.join(CHAIN_DIR, prefix + '_[0-9][0-9]'))):
        name, fp = os.path.basename(d), os.path.join(d, 'chain.jsonl')
        if name in EXCLUDE or not os.path.exists(fp):
            continue
        R = load_jsonl(fp)
        if len(R) < MIN_STEPS:
            continue
        recs += R[int(len(R)*BURN_FRAC):]
    if not recs:
        print(f'{run}: no chains in {CHAIN_DIR}')
        continue
    v = {}
    for key, _, _ in PANELS:
        if key == 'R_scs':
            v[key] = np.array([r['params']['R_cmb'] + (r.get('h_liquid_km') or 0.0) for r in recs])
        elif key == 'R_bml_top':
            v[key] = np.array([r['params']['R_cmb'] + r['params']['BML_thickness'] for r in recs])
        elif key == 'w_LE':
            v[key] = np.array([r['params']['w_S'] + r['params'].get('w_C', 0.0) + r['params'].get('w_H', 0.0)
                               for r in recs])
        elif key == 'sks_res':
            v[key] = np.array([r['sks_pp_pred'] - SKS_OBS if r.get('sks_pp_pred') is not None else np.nan
                               for r in recs])
        else:
            v[key] = np.array([float(r['params'][key]) if key in r['params']
                               else (float(r[key]) if r.get(key) is not None else np.nan) for r in recs])
    v['state'] = np.array([state(r) for r in recs])
    # weights: 1, or SKS sigma 30 -> SKS_SIGMA for runs that have the SKS term
    w = np.ones(len(recs))
    r_ = v['sks_res']
    if SKS_SIGMA != SKS_SIG_RUN and np.isfinite(r_).any():
        y_new = np.minimum(np.abs(r_)/SKS_SIGMA, RES_CAP)
        y_old = np.minimum(np.abs(r_)/SKS_SIG_RUN, RES_CAP)
        lw = -(y_new - y_old)/N_PH_S1000A
        lw[~np.isfinite(lw)] = -np.inf
        w = np.exp(lw - np.nanmax(lw[np.isfinite(lw)]))
        # misfits as they would be with SKS_SIGMA (the stored ones used sigma 30)
        dm = np.where(np.isfinite(r_), (y_new - y_old)/N_PH_S1000A, 0.0)
        v['misfit_tt'] = v['misfit_tt'] + dm
        v['misfit'] = v['misfit'] + dm
    v['w'] = w/w.sum()*len(w)                    # mean weight 1
    ess = w.sum()**2/np.sum(w**2)
    data[run] = v
    print(f'{run}: {len(recs)} samples (ESS {ess:.0f})  ' +
          '  '.join(f'{s} {np.sum(v["w"]*(v["state"] == s))/len(w):.3f}'
                    for s in ('none', 'solid', 'layered', 'molten')) +
          f'  P(liquid) {np.sum(v["w"]*(np.nan_to_num(v["R_scs"]-v["R_cmb"]) >= 1))/len(w):.3f}'
          f'  P(|SKS res|<30 s) {np.sum(v["w"]*(np.abs(np.nan_to_num(r_, nan=1e9)) < 30))/len(w):.3f}')


def wpct(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]); c /= c[-1]
    return np.interp(np.asarray(q)/100.0, c, x[o])

# ── table ───────────────────────────────────────────────────────────────────
for st in STATES_SHOW:
    print(f'\n== {st}: median [5, 95] ' + '=' * 60)
    print(f"{'':>15s}" + ''.join(f'{run:>26s}' for run in data))
    for key, _, _ in PANELS:
        row = f'{key:>15s}'
        for run, v in data.items():
            m = np.ones(len(v['state']), bool) if st == 'all' else v['state'] == st
            x, ww = v[key][m], v['w'][m]
            ok = np.isfinite(x)
            x, ww = x[ok], ww[ok]
            if len(x) < MIN_N:
                row += f'{"":>26s}'
                continue
            a = wpct(x, ww, [5, 50, 95])
            row += f'{a[1]:10.4g} [{a[0]:.4g}, {a[2]:.4g}]'.rjust(26)
        print(row)

# ── figures: one per state ──────────────────────────────────────────────────
for st in STATES_SHOW:
    fig, axes = plt.subplots(5, 4, figsize=(17, 17))
    for ax, (key, lab, rng) in zip(axes.ravel(), PANELS):
        bins = np.linspace(*rng, NBINS + 1)
        drawn = False
        for run, v in data.items():
            m = np.ones(len(v['state']), bool) if st == 'all' else v['state'] == st
            x, ww = v[key][m], v['w'][m]
            ok = np.isfinite(x)
            x, ww = x[ok], ww[ok]
            if len(x) < MIN_N:
                continue
            ax.hist(x, bins=bins, weights=ww, density=True, histtype='step', lw=1.8, color=RUNS[run][1],
                    label=f'{run} (n={len(x)})')
            ax.axvline(wpct(x, ww, 50), color=RUNS[run][1], ls='--', lw=1.3)
            drawn = True
        if not drawn:
            ax.set_visible(False)
            continue
        ax.set_xlim(*rng)
        ax.set_xlabel(lab, fontsize=FS)
        if key == 'sks_res':
            ax.axvspan(-SKS_SIGMA, SKS_SIGMA, color='0.9', zorder=0)
        ax.tick_params(labelsize=14)
    h, l = axes[0, 0].get_legend_handles_labels()
    empty = [ax for ax in axes.ravel() if not ax.get_visible()]
    if empty:                      # put the legend in an unused panel (e.g. w_H for the C series)
        empty[0].set_visible(True)
        empty[0].axis('off')
        empty[0].legend(h, l, loc='lower right', fontsize=FS, frameon=False)
    else:
        fig.legend(h, l, loc='lower right', fontsize=FS, frameon=False)
    fig.suptitle(f'BML state: {st}   (' + ' vs '.join(data) + f')   SKS sigma {SKS_SIGMA:g} s',
                 fontsize=FS + 2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    if SAVE_FIG:
        fig.savefig(os.path.join(FIG_DIR, f'68_{"_".join(data)}_sks{SKS_SIGMA:g}_{st}.png'), dpi=200)
    plt.show()
