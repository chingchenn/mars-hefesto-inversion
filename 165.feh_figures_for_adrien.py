#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
165: Fe-H figures for the 12/17 meeting with Adrien Saurety (Paul's introduction, 12/14).
     Liquid Fe-H EoS at Mars core conditions: Tagawa et al. 2022 (JGR-SE Table 2, liquid; the one
     core_fes_x.py uses) vs Stoutenburg et al. 2024 (JGR Planets, AIMD; Zenodo 11173781).

  python 165.feh_figures_for_adrien.py               # show
  SAVE_FIG=1 python 165.feh_figures_for_adrien.py    # save figures/165_fig{1,2,3}_*.png
  STOUT_DIR=...                                      # default DATA_BASE/Stoutenburg2024 (ds02.xlsx)

Fig 1  P-T coverage: Stoutenburg AIMD points, Tagawa 2022 melting runs, and the Mars core window
       (P 19-40 GPa; T 5-95 % of the a75 (Fe-S-C) and a79 (Fe-S-H) posteriors at the core top).
Fig 2  Pressure residual (data - model) at the AIMD volume, temperature and composition.
       Top row, Stoutenburg's own EoS (Table 1):
         (a) vs P_magcor115 (their fit target)   (b) vs raw non-spin-polarised P
         (c) as (a) but with g = +4.00 instead of -4.00 (the minus sign is easy to lose from the PDF)
       Bottom row, Tagawa 2022 liquid model (V = V_Fe + x V_H per mol Fe, x = H/Fe = X/(1-X);
       only X <= 0.5, i.e. x <= 1, the range of the model):
         (d) vs P_magcor115                      (e) vs raw P
Fig 3  Stoutenburg's magnetism correction dP = P_SP - P_NSP: pure Fe at 3000 K (6 volumes) and the
       hydrides at ~1 GPa only, with their assumption (linear in P_NSP, zero at 115 GPa).
The dV_H comparison itself is 164.feh_dvh_stoutenburg_vs_tagawa.py.

Checked 12/15 (VM): with g = -4.00 the EoS reproduces their res_BM_magcor115 column (corr 0.993,
max diff 0.5 GPa) and fits all three temperatures (rms 1.1 GPa); with g = +4.00 it fits only at
Tref = 4000 K (mean -4.9 GPa at 3000 K, +3.7 GPa at 5000 K). Against raw P the same EoS is off by
-4.0 GPa at 3000 K and -2.0 GPa at 4000-5000 K (the magnetism correction is largest at 3000 K).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mars_config as cfg
from core_fes_x import V_tagawa          # the function core_fes_x uses for the H table

STOUT_DIR = os.environ.get('STOUT_DIR', os.path.join(cfg.DATA_BASE, 'Stoutenburg2024'))
SAVE_FIG  = os.environ.get('SAVE_FIG') == '1'
FIG_DIR   = cfg.FIG_DIR
FS        = 14
plt.rcParams['font.family'] = 'DejaVu Sans'

TCOL   = {3000: '#1f77b4', 4000: '#d62728', 5000: '#2ca02c'}
XMARK  = {0.0: 'X', 0.1: 'o', 0.333: 's', 0.5: 'D', 0.6: '^'}
MARS_P = (19.0, 40.0)                     # GPa, CMB to centre
MARS_T = (1663.0, 3513.0)                 # K, 5-95 % of T_core in a75 and a79 (12/7)
R_GAS  = 8.314462618

# Stoutenburg 2024 Table 1 (per mol of atoms, Fe(1-X)H(X); BM3 + Mie-Grueneisen, Tref 4000 K, q = 1)
ST = dict(V0=8.69, V1=-4.83, K0=55.9, K1=-55.0, Kp=5.54, g0=1.44, g1=-1.39, g=-4.00,
          e0=0.314e-4, Tref=4000.0)

# Tagawa et al. 2022 JGR-SE Table 1 (P GPa, Tmax K)
TAG_MELT    = [(69, 2740), (152, 4630), (121, 3860), (142, 4210), (45, 2110), (47, 2170)]
TAG_NOMELT  = [(67, 2480), (149, 3900), (113, 3560), (135, 3610), (43, 1830)]


def xkey(x):
    return min(XMARK, key=lambda k: abs(k - x))


def P_stout(V, T, X, g=ST['g']):
    V0 = ST['V0'] + ST['V1']*X
    K0 = ST['K0'] + ST['K1']*X
    g0 = ST['g0'] + ST['g1']*X
    f = 0.5*((V0/V)**(2/3) - 1)
    Pref = 3*K0*f*(1 + 2*f)**2.5*(1 + 1.5*(ST['Kp'] - 4)*f)
    E = lambda TT: 3*R_GAS*(TT + ST['e0']*(V/V0)**g*TT**2)
    return Pref + g0*(V/V0)/V*(E(T) - E(ST['Tref']))/1000.0      # J/cm3 = MPa -> GPa


def P_tagawa(V_fe, T, x, Pgrid=np.linspace(1, 200, 200)):
    """Invert core_fes_x.V_tagawa (cm3 per mol Fe of FeH_x) for pressure."""
    Vs = []
    for p in Pgrid:
        try:
            Vs.append(V_tagawa(p, T, x))
        except Exception:
            Vs.append(np.nan)
    Vs = np.array(Vs)
    m = np.isfinite(Vs)
    if not m.any() or V_fe > Vs[m].max() or V_fe < Vs[m].min():
        return np.nan
    return float(np.interp(V_fe, Vs[m][::-1], Pgrid[m][::-1]))


# ── data ───────────────────────────────────────────────────────────────────
f = os.path.join(STOUT_DIR, 'ds02.xlsx')
d = pd.read_excel(f, sheet_name=0)                        # ds02_1: all AIMD EoS points
d['T'] = d['T_nom']
d['P_st']   = P_stout(d['V_ccmolat'], d['Temp'], d['xH'])
d['P_st_p'] = P_stout(d['V_ccmolat'], d['Temp'], d['xH'], g=+4.0)
sp_feh = pd.read_excel(f, sheet_name='ds02_FeH_SPvsNSP')
sp_fe  = pd.read_excel(f, sheet_name='ds02_Fe_SPvsNSP')

t = d[d['xH'] <= 0.5].copy()
t['x']    = t['xH']/(1 - t['xH'])
t['V_fe'] = t['V_ccmolat']/(1 - t['xH'])
t['P_tag'] = [P_tagawa(r.V_fe, r.Temp, r.x) for r in t.itertuples()]

print('Stoutenburg EoS, data - fit (GPa), mean [min, max] by T')
for lab, col, mod in (('g=-4 vs P_magcor115', 'P_magcor115', 'P_st'),
                      ('g=-4 vs raw P', 'P', 'P_st'),
                      ('g=+4 vs P_magcor115', 'P_magcor115', 'P_st_p')):
    r = d[col] - d[mod]
    s = '  '.join(f'{T} K {r[d["T"] == T].mean():+.1f} [{r[d["T"] == T].min():+.1f}, {r[d["T"] == T].max():+.1f}]'
                  for T in (3000, 4000, 5000))
    print(f'  {lab:22s} rms {np.sqrt(np.nanmean(r**2)):.2f}   {s}')
print('Tagawa 2022 liquid, data - model (GPa), X <= 0.5')
for col in ('P_magcor115', 'P'):
    r = t[col] - t['P_tag']
    s = '  '.join(f'{T} K {r[t["T"] == T].mean():+.1f} [{r[t["T"] == T].min():+.1f}, {r[t["T"] == T].max():+.1f}]'
                  for T in (3000, 4000, 5000))
    print(f'  vs {col:18s} {s}')


def scatter(ax, df, x, y):
    for T, c in TCOL.items():
        for X, mk in XMARK.items():
            g = df[(df['T'] == T) & (np.abs(df['xH'] - X) < 0.02)]
            if len(g):
                ax.scatter(g[x], g[y], color=c, marker=mk, s=45, edgecolor='k', lw=0.4, zorder=3)


def legend_handles():
    h = [plt.Line2D([], [], color=c, marker='o', ls='', ms=8, label=f'{T} K') for T, c in TCOL.items()]
    h += [plt.Line2D([], [], color='0.4', marker=mk, ls='', ms=8, label=f'X = {X:g}') for X, mk in XMARK.items()]
    return h


def save(fig, name):
    if SAVE_FIG:
        os.makedirs(FIG_DIR, exist_ok=True)
        out = os.path.join(FIG_DIR, name)
        fig.savefig(out, dpi=200)
        print('saved', out)


# ── Fig 1: P-T coverage ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6.5))
ax.add_patch(plt.Rectangle((MARS_P[0], MARS_T[0]), MARS_P[1] - MARS_P[0], MARS_T[1] - MARS_T[0],
                           color='#f2c14e', alpha=0.35, zorder=0, label='Mars core (this study)'))
ax.axvspan(0, 41, color='0.92', zorder=-1)
ax.text(2, 1250, 'FeH magnetic (< ~41 GPa):\nnot used in Tagawa fits', fontsize=11, color='0.35')
for X, mk in XMARK.items():
    g = d[np.abs(d['xH'] - X) < 0.02]
    ax.scatter(g['P_magcor115'], g['Temp'], marker=mk, s=55, color='#444444', edgecolor='k', lw=0.4,
               zorder=3, label=f'Stoutenburg AIMD, X = {X:g}')
ax.scatter(*zip(*TAG_MELT), marker='*', s=160, color='#d62728', edgecolor='k', zorder=4,
           label='Tagawa 2022, melted')
ax.scatter(*zip(*TAG_NOMELT), marker='*', s=160, color='white', edgecolor='#d62728', lw=1.5, zorder=4,
           label='Tagawa 2022, not melted')
ax.set_xlim(0, 160)
ax.set_ylim(1000, 5400)
ax.set_xlabel('Pressure (GPa)', fontsize=FS)
ax.set_ylabel('Temperature (K)', fontsize=FS)
ax.set_title('Liquid Fe-H data coverage vs the Mars core', fontsize=FS)
ax.legend(fontsize=9.5, loc='lower right')
ax.tick_params(labelsize=14)
fig.tight_layout()
save(fig, '165_fig1_feh_PT_coverage.png')

# ── Fig 2: residuals ───────────────────────────────────────────────────────
fig, axs = plt.subplots(2, 3, figsize=(17, 10), sharex=True)
panels = [(axs[0, 0], d, 'P_magcor115', 'P_st', '(a) Stoutenburg EoS (g = -4) vs magnetism-corrected P'),
          (axs[0, 1], d, 'P',           'P_st', '(b) Stoutenburg EoS (g = -4) vs raw non-spin-polarised P'),
          (axs[0, 2], d, 'P_magcor115', 'P_st_p', '(c) as (a) with g = +4'),
          (axs[1, 0], t, 'P_magcor115', 'P_tag', '(d) Tagawa 2022 liquid vs corrected P (X <= 0.5)'),
          (axs[1, 1], t, 'P',           'P_tag', '(e) Tagawa 2022 liquid vs raw P (X <= 0.5)')]
for ax, df, col, mod, title in panels:
    df = df.copy()
    df['res'] = df[col] - df[mod]
    scatter(ax, df, col, 'res')
    ax.axhline(0, color='k', lw=0.8)
    ax.axvspan(*MARS_P, color='#f2c14e', alpha=0.3, zorder=0)
    ax.set_title(title, fontsize=12)
    ax.set_ylabel('data - model (GPa)', fontsize=FS)
    ax.tick_params(labelsize=14)
    rms = {T: np.sqrt(np.nanmean(df.loc[df['T'] == T, 'res']**2)) for T in TCOL}
    ax.text(0.02, 0.97, '\n'.join(f'{T} K: rms {v:.1f}' for T, v in rms.items()),
            transform=ax.transAxes, va='top', fontsize=10.5,
            bbox=dict(fc='white', ec='0.7', alpha=0.9))
for ax in axs[1]:
    ax.set_xlabel('Pressure of the AIMD point (GPa)', fontsize=FS)
axs[0, 2].set_xlabel('Pressure of the AIMD point (GPa)', fontsize=FS)
axs[1, 2].axis('off')
axs[1, 2].legend(handles=legend_handles(), loc='center', fontsize=12, frameon=False,
                 title='Shaded: Mars core pressures', title_fontsize=12)
fig.suptitle('Pressure misfit of the two liquid Fe-H EoS to the Stoutenburg et al. (2024) AIMD points',
             fontsize=FS + 1)
fig.tight_layout(rect=(0, 0, 1, 0.96))
save(fig, '165_fig2_feh_eos_residuals.png')

# ── Fig 3: magnetism correction ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6))
pp = np.linspace(-10, 120, 50)
ax.scatter(sp_fe['P_NSP'], sp_fe['P_diff'], marker='X', s=90, color=TCOL[3000], edgecolor='k',
           zorder=4, label='pure Fe, 3000 K (SP and NSP runs)')
for r in sp_feh.itertuples():
    c, mk = TCOL[int(r.T_nom)], XMARK[xkey(r.xH)]
    ax.scatter(r.P_NSP, r.P_diff, marker=mk, s=60, color=c, edgecolor='k', lw=0.4, zorder=4)
    slope = -r.P_diff/(115.0 - r.P_NSP)                          # their assumption: zero at 115 GPa
    ax.plot(pp, np.clip(r.P_diff + slope*(pp - r.P_NSP), 0, None), color=c, lw=0.8, alpha=0.6)
ax.axvspan(*MARS_P, color='#f2c14e', alpha=0.3, zorder=0)
ax.set_xlabel(r'$P_{NSP}$ (GPa)', fontsize=FS)
ax.set_ylabel(r'$\Delta P = P_{SP} - P_{NSP}$ (GPa)', fontsize=FS)
ax.set_title('Stoutenburg et al. (2024) magnetism correction\n'
             'symbols: spin-polarised runs; lines: assumed linear decay to 0 at 115 GPa', fontsize=12)
ax.legend(handles=[plt.Line2D([], [], color=TCOL[3000], marker='X', ls='', ms=9,
                              label='pure Fe, 3000 K')] + legend_handles(), fontsize=10, ncol=2)
ax.set_xlim(-10, 120)
ax.set_ylim(0, 12)
ax.tick_params(labelsize=14)
fig.tight_layout()
save(fig, '165_fig3_feh_magnetism_correction.png')

if not SAVE_FIG:
    plt.show()
