#!/usr/bin/env python
"""
164. Liquid FeH: partial molar volume of H, Stoutenburg et al. 2024 vs Tagawa et al. 2022 (F, 12/13).

core_fes_x.py ('H') builds V_FeH(P,T) = V_Fe,Liu(P,T) + dV_H(P,T), with
dV_H = V_Tagawa(x=1) - V_Tagawa(x=0) from Tagawa, Helffrich, Hirose & Ohishi 2022 JGR-SE Table 2
(liquid; a melting-curve fit, non-magnetic, data >= 43 GPa). This script compares that dV_H with
Stoutenburg et al. 2024 JGR Planets (non-spin-polarised AIMD of liquid Fe(1-X)H(X), X = 0.1-0.6,
3000-5000 K, ~1-100 GPa; Zenodo record 11173781, 2024-05-10 version).

Stoutenburg, two ways:
  1. AIMD points (ds02.xlsx, sheet 1). Volume per mol Fe, V_Fe-unit = V_atom (n_Fe + n_H)/n_Fe;
     for each composition and temperature, interpolate in pressure (PCHIP, points >= 10 GPa);
     dV_H = slope of V_Fe-unit against y = H/Fe. Default slope: y 0.11 -> 0.5 (our w_H <= 1.8%,
     median ~1% = y ~0.55). Pressure column: P_magcor115 (their magnetism correction: dP = P_SP - P_NSP
     assumed linear in P and zero at 115 GPa; spin-polarised runs exist only for pure Fe at 3000 K
     and for the hydrides at ~1 GPa) or P (raw non-spin-polarised), set by PCOL.
  2. Their PVT-X EoS (Table 1: BM3 + Mie-Grueneisen, Tref 4000 K, V0, K0, gamma0 linear in X;
     per mol of atoms). dV_H = secant of V_Fe-unit from y = 0 to 0.5. The fit residuals in V are
     up to ~9% at low pressure, so 1 and 2 differ.
Panel (b): relative change of core density when only dV_H is swapped (Stoutenburg minus Tagawa),
for w_H = 1 wt% in pure Fe-H (y = 0.56), with V_Fe from Stoutenburg's EoS at X = 0 for both.
Vp is not compared here (needs K of the mixture; the 12/13 rough estimate was within ~1%).

Run on the Mac (needs core_fes_x.py and the Stoutenburg files):
  python 164.feh_dvh_stoutenburg_vs_tagawa.py            # show
  SAVE_FIG=1 python 164.feh_dvh_stoutenburg_vs_tagawa.py # save figures/164_feh_dvh_compare.png
Options: PCOL (P_magcor115 | P), STOUT_DIR (default DATA_BASE/Stoutenburg2024)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_BASE = os.environ.get('DATA_BASE_OVERRIDE') or __import__('mars_config').DATA_BASE
STOUT_DIR = os.environ.get('STOUT_DIR', os.path.join(DATA_BASE, 'Stoutenburg2024'))
PCOL = os.environ.get('PCOL', 'P_magcor115')
SAVE_FIG = os.environ.get('SAVE_FIG', '0') == '1'
FIG_DIR = os.path.join(HERE, 'figures')

from core_fes_x import V_tagawa          # same function core_fes_x uses to build its H table

TEMPS = [3000, 4000, 5000]
COLORS = {3000: '#1f77b4', 4000: '#d62728', 5000: '#2ca02c'}
P_LINE = np.linspace(12, 60, 49)
W_H = 0.01                                # panel (b)
Y_WH = (W_H/1.008)/((1 - W_H)/55.845)     # H per Fe for 1 wt% H, no S

# ---- Stoutenburg 2024 Table 1 EoS (per mol of atoms, Fe(1-X)H(X)) ----
ST = dict(V0=8.69, K0=55.9, Kp=5.54, g0=1.44, g=-4.00, V1=-4.83, K1=-55.0, g1=-1.39,
          e0=0.314e-4, Tref=4000.0)
R_GAS = 8.314462618


def P_stout(V, T, X):
    V0 = ST['V0'] + ST['V1']*X
    K0 = ST['K0'] + ST['K1']*X
    g0 = ST['g0'] + ST['g1']*X
    f = 0.5*((V0/V)**(2/3) - 1)
    P_ref = 3*K0*f*(1 + 2*f)**2.5*(1 + 1.5*(ST['Kp'] - 4)*f)
    gam = g0*(V/V0)                                          # q = 1
    Eth = lambda TT: 3*R_GAS*(TT + ST['e0']*(V/V0)**ST['g']*TT**2)
    return P_ref + gam/V*(Eth(T) - Eth(ST['Tref']))/1000.0   # J/cm3 = MPa -> GPa


def V_stout_fe(P, T, y):
    """cm3 per mol Fe of FeH_y from the Table 1 EoS."""
    X = y/(1 + y)
    V0 = ST['V0'] + ST['V1']*X
    return brentq(lambda V: P_stout(V, T, X) - P, 0.3*V0, 1.6*V0)*(1 + y)


def dvh_tagawa(P, T):
    return V_tagawa(P, T, 1.0) - V_tagawa(P, T, 0.0)


def dvh_stout_eos(P, T):
    return (V_stout_fe(P, T, 0.5) - V_stout_fe(P, T, 0.0))/0.5


def load_aimd():
    d = pd.read_excel(os.path.join(STOUT_DIR, 'ds02.xlsx'), sheet_name=0)
    d = d[(d['n_H'] > 0) & (d['P_nom'] >= 10)].copy()
    d['y'] = d['n_H']/d['n_Fe']
    d['V_fe'] = d['V_ccmolat']*(d['n_Fe'] + d['n_H'])/d['n_Fe']
    itp = {}
    for (T, y), g in d.groupby(['T_nom', 'y']):
        g = g.sort_values(PCOL)
        itp[(T, y)] = PchipInterpolator(g[PCOL].values, g['V_fe'].values, extrapolate=False)
    return itp


def dvh_aimd(itp, P, T, y_lo, y_hi):
    a, b = itp[(T, y_lo)](P), itp[(T, y_hi)](P)
    return (b - a)/(y_hi - y_lo)


def main():
    itp = load_aimd()
    ys = sorted({k[1] for k in itp})
    y_lo, y_hi = ys[0], ys[1]                       # 0.111 -> 0.5

    print(f'pressure column: {PCOL};  AIMD slope y {y_lo:.3f} -> {y_hi:.3f}')
    print(f"{'T':>5} {'P':>4} | {'Tagawa':>7} {'AIMD':>7} {'EoS':>7} | {'AIMD/Tag':>8} {'EoS/Tag':>8}")
    for T in [3000, 4000]:
        for P in [20, 30, 40, 50]:
            t = dvh_tagawa(P, T); a = float(dvh_aimd(itp, P, T, y_lo, y_hi)); e = dvh_stout_eos(P, T)
            print(f'{T:5d} {P:4d} | {t:7.3f} {a:7.3f} {e:7.3f} | {a/t - 1:+8.1%} {e/t - 1:+8.1%}')

    plt.rcParams['font.family'] = 'DejaVu Sans'
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for T in TEMPS:
        c = COLORS[T]
        tag = np.array([dvh_tagawa(P, T) for P in P_LINE])
        eos = np.array([dvh_stout_eos(P, T) for P in P_LINE])
        aim = np.array([dvh_aimd(itp, P, T, y_lo, y_hi) for P in P_LINE], dtype=float)
        ax[0].plot(P_LINE, tag, '-', color=c, lw=2, label=f'Tagawa 2022, {T} K')
        ax[0].plot(P_LINE, eos, '--', color=c, lw=2, label=f'Stoutenburg EoS, {T} K')
        ax[0].plot(P_LINE[::4], aim[::4], 'o', color=c, ms=7, mfc='none', mew=1.8,
                   label=f'Stoutenburg AIMD (y {y_lo:.2f}-{y_hi:.1f}), {T} K')
        if T == 5000:
            continue
        vfe = np.array([V_stout_fe(P, T, 0.0) for P in P_LINE])
        for arr, ls, name in ((eos, '--', 'EoS'), (aim, 'o', 'AIMD')):
            drho = -(arr - tag)*Y_WH/(vfe + Y_WH*tag)*100
            if ls == 'o':
                ax[1].plot(P_LINE[::4], drho[::4], 'o', color=c, ms=7, mfc='none', mew=1.8,
                           label=f'{name}, {T} K')
            else:
                ax[1].plot(P_LINE, drho, ls, color=c, lw=2, label=f'{name}, {T} K')

    ax[0].axvspan(19, 45, color='0.9', zorder=0)
    ax[0].set_xlabel('Pressure (GPa)', fontsize=14)
    ax[0].set_ylabel(r'$\Delta V_H$ (cm$^3$ per mol H)', fontsize=14)
    ax[0].set_title('(a) Partial molar volume of H in liquid Fe', fontsize=14)
    ax[0].legend(loc='upper right', fontsize=9, ncol=1)
    ax[1].axvspan(19, 45, color='0.9', zorder=0)
    ax[1].axhline(0, color='k', lw=0.8)
    ax[1].set_xlabel('Pressure (GPa)', fontsize=14)
    ax[1].set_ylabel(r'$\Delta\rho/\rho$ (%), Stoutenburg $-$ Tagawa', fontsize=14)
    ax[1].set_title(f'(b) Core density change, {W_H*100:.0f} wt% H (H/Fe {Y_WH:.2f})', fontsize=14)
    ax[1].legend(loc='lower right', fontsize=10)
    for a in ax:
        a.tick_params(labelsize=14)
    fig.tight_layout()
    if SAVE_FIG:
        os.makedirs(FIG_DIR, exist_ok=True)
        out = os.path.join(FIG_DIR, '164_feh_dvh_compare.png')
        fig.savefig(out, dpi=200)
        print('saved', out)
    else:
        plt.show()


if __name__ == '__main__':
    main()
