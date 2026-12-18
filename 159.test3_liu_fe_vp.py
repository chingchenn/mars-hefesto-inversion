#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
159: Test 3 (follows Tests 1-2 in 73.mars_eos.py)
     Liquid Fe Vp: Liu & Asimow 2025 (route B, as used in the MCMC) vs Kuwayama et al. 2020 PRL.

Why: Test 1 showed the Liu Fe DENSITY is within +0.1-0.6 % of Kuwayama at 20-55 GPa.
     The core Vp is what is too low in our runs, and Weiyi Liu's concern (spin crossover
     below her ~90 GPa calibration) would affect K_S as well as rho. This tests Vp.

Liu Fe:  core_fes.core_properties(P, T, w_S=0) with route B, i.e. exactly the thermodynamic
         chain the MCMC uses (K_T, alpha by finite differences on the V table, Cv constant,
         gamma = alpha K_T V / Cv, K_S = K_T (1 + alpha gamma T), Vp = sqrt(K_S/rho)).
Route L: same chain with our implementation of the Kuwayama Mie-Grueneisen EoS
         (FE_KUW in core_fes.py). If route L reproduces Table SII, the chain is fine and any
         Liu-Kuwayama difference is the EoS itself, not our numerics.
Kuwayama data:
  Table SII  isothermal P-rho-Vp from their EoS (2000, 3000, 4000 K)
  Table 1    IXS Vp measurements, runs 12-14 (the only direct Vp data, 16-45 GPa)

Run:  python 159.test3_liu_fe_vp.py          (SAVE_FIG=1 to save to FIG_DIR)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import mars_config as cfg
import core_fes as CF

SAVE_FIG = os.environ.get('SAVE_FIG') == '1'
P_MARS   = (19.0, 56.0)
TS       = (2000, 3000, 4000)
COLS     = {2000: 'tab:blue', 3000: 'tab:orange', 4000: 'tab:green'}
FS       = 15

# Kuwayama 2020 SM Table SII (P GPa; rho g/cm3 and Vp km/s at 2000, 3000, 4000 K)
KUW_P = np.array([20, 25, 30, 35, 40, 45, 50, 55], float)
KUW_RHO = {2000: [8.15, 8.37, 8.57, 8.75, 8.93, 9.09, 9.25, 9.39],
           3000: [7.69, 7.95, 8.18, 8.39, 8.58, 8.76, 8.93, 9.09],
           4000: [7.08, 7.41, 7.69, 7.94, 8.16, 8.36, 8.55, 8.73]}
KUW_VP  = {2000: [5.07, 5.27, 5.45, 5.62, 5.78, 5.92, 6.06, 6.19],
           3000: [5.02, 5.23, 5.42, 5.60, 5.76, 5.91, 6.06, 6.19],
           4000: [5.00, 5.23, 5.43, 5.61, 5.78, 5.93, 6.08, 6.21]}
KUW_RHO = {T: np.array(v) for T, v in KUW_RHO.items()}
KUW_VP  = {T: np.array(v) for T, v in KUW_VP.items()}

# Kuwayama 2020 Table 1, IXS: run, P, sig_P, T (10 % unc.), Vp, sig_Vp
IXS = np.array([[12, 16.0, 1.6, 2200, 5.03, 0.12],
                [13, 32.7, 1.1, 2700, 5.40, 0.32],
                [14, 44.9, 2.0, 2700, 5.82, 0.20]])


def props(route, P, T):
    CF.configure(route=route, verbose=False)
    out = CF.core_properties(np.asarray(P, float), np.full(np.shape(P), float(T)), 0.0)
    return out['rho'], out['Vp']


# ── isotherms ──────────────────────────────────────────────────────────────
print('Test 3: liquid Fe Vp, Liu (route B, w_S = 0) vs Kuwayama 2020 Table SII')
print(f'{"T":>6s}{"P":>6s}{"Vp_Kuw":>9s}{"Vp_Liu":>9s}{"dVp%":>8s}{"Vp_L":>8s}{"dL%":>7s}'
      f'{"drho_Liu%":>11s}')
res = {}
for T in TS:
    rB, vB = props('B', KUW_P, T)
    rL, vL = props('L', KUW_P, T)
    dv  = 100*(vB - KUW_VP[T])/KUW_VP[T]
    dvL = 100*(vL - KUW_VP[T])/KUW_VP[T]
    dr  = 100*(rB - KUW_RHO[T])/KUW_RHO[T]
    res[T] = dict(vB=vB, vL=vL, dv=dv, dvL=dvL, dr=dr)
    for i, P in enumerate(KUW_P):
        print(f'{T:6d}{P:6.0f}{KUW_VP[T][i]:9.2f}{vB[i]:9.3f}{dv[i]:+8.2f}'
              f'{vL[i]:8.3f}{dvL[i]:+7.2f}{dr[i]:+11.2f}')

# ── IXS points ─────────────────────────────────────────────────────────────
print('\nIXS measurements (Kuwayama Table 1)')
ixs = []
for run, P, sP, T, vp, svp in IXS:
    _, vB = props('B', [P], T)
    _, vBp = props('B', [P + sP], T)            # model sensitivity to P uncertainty
    _, vBt = props('B', [P], 1.1*T)             # and to the 10 % T uncertainty
    s_eff = np.sqrt(svp**2 + (vBp[0]-vB[0])**2 + (vBt[0]-vB[0])**2)
    ixs.append((P, T, vp, svp, vB[0], s_eff))
    print(f'  #{int(run)}  P={P:5.1f}  T={T:4.0f}  Vp_obs={vp:.2f}+-{svp:.2f}  '
          f'Vp_Liu={vB[0]:.3f}  ({100*(vB[0]-vp)/vp:+5.1f} %, {(vB[0]-vp)/s_eff:+.1f} sigma_eff)')
ixs = np.array(ixs)

# ── figure ─────────────────────────────────────────────────────────────────
Pf = np.linspace(*P_MARS, 75)
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
for T in TS:
    _, vB = props('B', Pf, T)
    ax[0].plot(Pf, vB, '-', color=COLS[T], lw=2, label=f'Liu, {T} K')
    ax[0].plot(KUW_P, KUW_VP[T], 'o', mfc='none', color=COLS[T], ms=7,
               label=f'Kuwayama EoS, {T} K')
ax[0].errorbar(ixs[:, 0], ixs[:, 2], yerr=ixs[:, 3], xerr=IXS[:, 2], fmt='ks', ms=7,
               capsize=3, label='Kuwayama IXS data')
ax[0].set_xlabel('P (GPa)', fontsize=FS)
ax[0].set_ylabel(r'$V_P$ (km/s)', fontsize=FS)
ax[0].set_title('Test 3a: liquid Fe $V_P$', fontsize=FS)
ax[0].legend(fontsize=10, ncol=2)

for T in TS:
    ax[1].plot(KUW_P, res[T]['dv'], 'o-', color=COLS[T], label=f'Liu, {T} K')
    ax[1].plot(KUW_P, res[T]['dvL'], 'x:', color=COLS[T], ms=6,
               label=f'our Kuwayama (route L), {T} K')
# IXS residuals (Liu - obs) with the measurement + P,T sigma
ax[1].errorbar(ixs[:, 0], 100*(ixs[:, 4]-ixs[:, 2])/ixs[:, 2],
               yerr=100*ixs[:, 5]/ixs[:, 2], fmt='ks', ms=7, capsize=3,
               label='Liu vs IXS data')
ax[1].axhline(0, color='k', lw=0.8)
ax[1].set_xlabel('P (GPa)', fontsize=FS)
ax[1].set_ylabel(r'$(V_{P,\rm Liu}-V_{P,\rm Kuw})/V_{P,\rm Kuw}$ (%)', fontsize=FS)
ax[1].set_title('Test 3b: $V_P$ difference', fontsize=FS)
ax[1].legend(fontsize=9, ncol=2)

for a in ax:
    a.tick_params(labelsize=14)
fig.tight_layout()
if SAVE_FIG:
    os.makedirs(cfg.FIG_DIR, exist_ok=True)
    out = os.path.join(cfg.FIG_DIR, '159_test3_liu_fe_vp.png')
    fig.savefig(out, dpi=200)
    print(f'saved {out}')
plt.show()
