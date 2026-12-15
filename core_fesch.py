#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# core_fesch.py : Fe-S-C-H liquid core (two extra light elements), for 26fall_main_mcmc_a87.py
#
# core_fes.py and core_fes_x.py are NOT modified (a63-a86 import them).
# The two extra end-members and their tables come from core_fes_x unchanged:
#   'C'  liquid Fe3C, Samuel et al. 2023 SM Table 4 (core_fes_x.FE3C)
#   'H'  liquid FeH:  V_FeH(P,T) = V_Fe(P,T) + dV_H(P,T), dV_H from Tagawa et al. 2022 JGR-SE Table 2
#        (core_fes_x.V_tagawa). V_Fe is the Fe end-member of the active route, so with route L the
#        FeH volume is Kuwayama Fe + Tagawa dV_H (12/13: Stoutenburg 2024 dV_H differs by 0-10%).
#
# Mixing (Samuel 2023 SM eq 12; Margules only between Fe and FeS, ideal for the rest):
#   per 100 g of alloy:  n_FeS  = 100 w_S/M_S
#                        n_Fe3C = 100 w_C/M_C        (one Fe3C per C)
#                        n_FeH  = 100 w_H/M_H        (one FeH per H)
#                        n_Fe   = 100 (1 - w_S - w_C - w_H)/M_Fe - n_FeS - 3 n_Fe3C - n_FeH
#   n_Fe < 0 -> NaN (not enough Fe for the stoichiometric end-members) -> sc_core rejects.
#   This is the joint stoichiometric limit on (w_S, w_C, w_H).
# Cv: Fe from the active route (LIU: constant; MG: 3nR(1 + 2 e0 x^g T), as core_fes._Cv_mix),
#     FeS and Fe3C from Cp - alpha0^2 K_T0 V0 T0 at their reference states, FeH = Cv_Fe + 3R.
# Limits: w_C = w_H = 0 -> core_fes.core_properties (identical to the Fe-S core);
#         one of them 0  -> same numbers as core_fes_x with LIGHT = 'C' or 'H' (route B checked).
import numpy as np
import core_fes as CF
import core_fes_x as CX

M_FE, M_S, M_C, M_H = CF.M_FE, CF.M_S, CX.M_C, CX.M_H
R_GAS = CF.R_GAS
FE3C, TAG = CX.FE3C, CX.TAG
_ITP_C = _ITP_H = None


def configure(verbose=True):
    """Build or load the Fe3C and FeH volume tables for the active core_fes route.
    Call after CF.configure(route=...)."""
    global _ITP_C, _ITP_H
    CX.configure('C', verbose=verbose); _ITP_C = CX._ITP_X
    CX.configure('H', verbose=verbose); _ITP_H = CX._ITP_X
    CX.configure('none', verbose=False)          # CX is not used after this
    if verbose:
        print(f'core_fesch: Fe-S-C-H ready on route {CF.ROUTE} ({CF.ROUTES[CF.ROUTE]["tag"]})', flush=True)


def _moles(w_S, w_C, w_H):
    nFeS = 100*w_S/M_S
    nC   = 100*w_C/M_C
    nH   = 100*w_H/M_H
    nFe  = 100*(1 - w_S - w_C - w_H)/M_FE - nFeS - 3*nC - nH
    return nFe, nFeS, nC, nH


def _V100(P, T, w_S, w_C, w_H):
    """volume of 100 g of alloy [cm3]; P, T same-shape arrays"""
    shp = np.shape(P)
    nFe, nFeS, nC, nH = _moles(w_S, w_C, w_H)
    if nFe < 0:
        return np.full(shp, np.nan)
    pts = np.stack([np.ravel(P), np.ravel(T)], axis=-1)
    vFe, vFeS = CF._ITP_FE(pts).reshape(shp), CF._ITP_FES(pts).reshape(shp)
    vC = _ITP_C(pts).reshape(shp) if nC > 0 else 0.0
    vH = _ITP_H(pts).reshape(shp) if nH > 0 else 0.0
    N = nFe + nFeS + nC + nH
    xFe, xFeS = nFe/N, nFeS/N
    V = xFe*vFe + xFeS*vFeS + (nC/N)*vC + (nH/N)*vH
    if not CF.IDEAL_MIXING:
        Pa = np.asarray(P, float)
        V = V + xFe*xFeS*(xFeS*CF.W_of_P(CF.W_FE_FES, Pa) + xFe*CF.W_of_P(CF.W_FES_FE, Pa))
    return N*V


def _cv_fe(P, T):
    fe = CF.FE()
    if fe['form'] == 'LIU':
        return np.full(np.shape(P), fe['Cv'])
    pts = np.stack([np.ravel(P), np.ravel(T)], axis=-1)
    x = CF._ITP_FE(pts).reshape(np.shape(P))/fe['V0']
    return 3*fe['n']*R_GAS*(1.0 + 2.0*fe['e0']*x**fe['g']*np.asarray(T))


def core_properties(P, T, w_S, w_C=0.0, w_H=0.0, dP=0.1, dT=10.0):
    if w_C == 0.0 and w_H == 0.0:
        return CF.core_properties(P, T, w_S, dP=dP, dT=dT)
    if _ITP_C is None:
        raise RuntimeError('core_fesch.configure() has not been called')
    P = np.asarray(P, float); T = np.asarray(T, float)
    V   = _V100(P,    T,    w_S, w_C, w_H)
    Vpp = _V100(P+dP, T,    w_S, w_C, w_H); Vpm = _V100(P-dP, T, w_S, w_C, w_H)
    Vtp = _V100(P,    T+dT, w_S, w_C, w_H); Vtm = _V100(P, T-dT, w_S, w_C, w_H)
    rho   = 100.0/V                                        # g/cm3
    K_T   = -V*(2*dP)/(Vpp - Vpm)                          # GPa
    alpha = (Vtp - Vtm)/(2*dT)/V
    fes = CF.FES()
    cv_fe  = _cv_fe(P, T)
    cv_fes = fes['Cp'] - fes['a0']**2*(fes['K_T0']*1e9)*(fes['V0']*1e-6)*fes['T0']
    cv_c   = FE3C['Cp'] - FE3C['a0']**2*(FE3C['K_T0']*1e9)*(FE3C['V0']*1e-6)*FE3C['T0']
    cv_h   = cv_fe + 3*R_GAS
    nFe, nFeS, nC, nH = _moles(w_S, w_C, w_H)
    cv    = nFe*cv_fe + nFeS*cv_fes + nC*cv_c + nH*cv_h    # J/K per 100 g
    gamma = alpha*(K_T*1e9)*(V*1e-6)/cv
    K_S   = K_T*(1.0 + alpha*gamma*T)
    Vp    = np.sqrt(np.clip(K_S, 0, None)*1e9/(rho*1e3))/1000.0
    return dict(rho=rho, Vp=Vp, K_T=K_T, K_S=K_S, alpha=alpha,
                gamma=gamma, dTdP=gamma*T/K_S, V=V)


def selftest():
    """Limits against core_fes / core_fes_x on the active route (run: python core_fesch.py [route])."""
    P = np.array([22.0, 30.0, 40.0]); T = np.array([2400.0, 2600.0, 2800.0])
    ok = True
    for (w_S, w_C, w_H) in [(0.09, 0.0, 0.0), (0.09, 0.03, 0.0), (0.09, 0.0, 0.01)]:
        a = core_properties(P, T, w_S, w_C, w_H)
        if w_C == 0 and w_H == 0:
            b = CF.core_properties(P, T, w_S)
        elif CF.FE()['form'] != 'LIU':          # core_fes_x needs a constant-Cv Fe (route B)
            print(f'  w_S {w_S} w_C {w_C} w_H {w_H}: no core_fes_x reference on route {CF.ROUTE}, '
                  f'rho {np.round(a["rho"], 3)}  Vp {np.round(a["Vp"], 3)}')
            continue
        else:
            CX.configure('C' if w_C > 0 else 'H', verbose=False)
            b = CX.core_properties(P, T, w_S, w_C if w_C > 0 else w_H)
            CX.configure('none', verbose=False)
        d = max(np.max(np.abs(a['rho']/b['rho'] - 1)), np.max(np.abs(a['Vp']/b['Vp'] - 1)))
        print(f'  w_S {w_S} w_C {w_C} w_H {w_H}: max rel diff rho/Vp vs reference {d:.2e}')
        ok &= d < 1e-6
    a = core_properties(P, T, 0.09, 0.02, 0.005)
    print(f'  Fe-S-C-H w_S 0.09 w_C 0.02 w_H 0.005: rho {np.round(a["rho"], 3)}  Vp {np.round(a["Vp"], 3)}')
    print(f'  stoichiometric limit, w_S 0.30 w_C 0.06 w_H 0.015 -> rho {core_properties(P, T, 0.30, 0.06, 0.015)["rho"]}')
    print('core_fesch selftest', 'PASS' if ok else 'FAIL')
    return ok


if __name__ == '__main__':
    import sys
    CF.configure(route=sys.argv[1] if len(sys.argv) > 1 else 'B', verbose=True)
    configure()
    selftest()
