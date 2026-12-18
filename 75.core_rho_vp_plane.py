#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
75: core density vs core-top Vp, posterior coloured by BML state
    (replaces the old 113_rho_vp_plane.png, which was drawn from a52B)

Panel (a)  density at the top of the metal core vs Vp at the top of the core
           - posterior samples (rho_top recomputed with core_fes at P_cmb, T_core, w_S;
             the chain stores Vp_core_cmb but not rho_core_top)
           - Fe-FeS reference curves (w_S = 0 ... 0.365) at fixed P, T
           - Khan 2023 ensemble and Samuel 2023 core-top values from their profiles
           - grey lines: constant K_S = rho Vp^2
Panel (b)  mean core density vs Vp at the top of the core
           - both quantities are stored in the chain, no recomputation
           - literature boxes from Khan et al. RoG (submitted) Table 11

Notes
  * Irving 2023 reports a mean core density and Vp at the top of the core, not the
    core-top density, so Irving appears only in panel (b).
  * For molten/layered states the metal core lies BELOW the reflector Irving used.
    Compare molten/layered samples with Khan/Samuel, not with Irving.
"""

import json, glob, os
import numpy as np
import matplotlib.pyplot as plt

import mars_config as cfg
import core_fes as CF
import core_fes_x as CFX           # v2: Fe-S + C or H (a70+)
from mars_config import KHAN_MODEL_DIR, SAMUEL_DIR

# ══════════════════════════════════════════════════════════════════════════
# settings
# ══════════════════════════════════════════════════════════════════════════
CHAIN_DIR   = cfg.MCMC_DIR
PREFIX      = 'chain_a85_YM20'      # main result (Fe-S-C); a79 = chain_a79_YM20 (Fe-S-H)
COMPARE     = 'chain_a64_YM20'      # grey background: Fe-S core, no SKS (None = off)
EXCLUDE     = []
BURNIN_FRAC = 0.4
DROP_LAST   = 1
MIN_STEPS   = 400
H_MIN_BML   = 1.0                   # km, below this the state is 'none'
N_PLOT      = 4000                  # posterior points per panel (subsampled)
SEED        = 0
SAVE_FIG    = os.environ.get('SAVE_FIG') == '1'   # off by default; run with SAVE_FIG=1 to save to FIG_DIR
OUT_DIR     = cfg.FIG_DIR
TAG         = '75_' + PREFIX

# figure 2 (from EXAM/python_code/19_coreradius_density_vp.py): marginals of core radius,
# mean core density and core-top Vp against the literature
MARGINALS   = True
OVERLAY     = ['chain_a79_YM20']   # extra runs as step outlines in the bottom row ([] = off)
OVERLAY_LS  = ['--', ':', '-.']
OVERLAY_COL = ['#1F5FA8', '#7B3294', '#2CA02C']   # figure 1: one colour per overlay run

# literature profiles (same paths as 71.core_EoS_results.py)
SAMUEL_BASE    = f'{SAMUEL_DIR}/METADATA_BML/DATA_FIG1'

# Fe-FeS reference curves in panel (a)
REF_P   = None                      # GPa; None = posterior median P_cmb
REF_T   = (2000.0, 2400.0, 2800.0)  # K
WS_GRID = np.linspace(0.0, 0.36, 37)

# literature (mean core density g/cm3, Vp at top of core km/s); RoG Table 11
LIT_BOX = {
    'Irving 2023': dict(rho=(6.20, 6.30), vp=(4.90, 5.00), color='k'),
    'Samuel 2023': dict(rho=(6.40, 6.60), vp=(5.00, 5.20), color='#708090'),
    'Khan 2023':   dict(rho=(6.55, 6.75), vp=(5.20, 5.40), color='#4198B9'),
}

STATES      = ['none', 'solid', 'layered', 'molten']
STATE_COLOR = {'none': '#999999', 'solid': '#4E6E8E',
               'layered': '#7B9E87', 'molten': '#CD5C5C'}

FS = 14
plt.rcParams['font.family'] = 'DejaVu Sans'
R_MARS = 3389.5


# ══════════════════════════════════════════════════════════════════════════
# loading
# ══════════════════════════════════════════════════════════════════════════
def load_jsonl(path):
    recs = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return recs


def load_run(prefix):
    chains, route = [], None
    for d in sorted(glob.glob(os.path.join(CHAIN_DIR, f'{prefix}_*'))):
        name = os.path.basename(d)
        path = os.path.join(d, 'chain.jsonl')
        if name in EXCLUDE or not os.path.exists(path):
            continue
        recs = load_jsonl(path)[:-DROP_LAST or None]
        if len(recs) < MIN_STEPS:
            print(f'  {name:<24s} skipped ({len(recs)} steps)')
            continue
        chains.append(recs)
        cfile = os.path.join(d, 'config.json')
        if route is None and os.path.exists(cfile):
            with open(cfile) as fh:
                route = json.load(fh).get('route')
    if not chains:
        raise SystemExit(f'no usable chains for {prefix} in {CHAIN_DIR}')
    print(f'  {prefix}: {len(chains)} chains, core EoS route = {route}')
    return chains, route


def get(rec, key):
    v = rec.get('params', {}).get(key, rec.get(key))
    return np.nan if v is None else float(v)


KEYS = ['w_S', 'w_C', 'w_H', 'T_core', 'rho_liquid_bml', 'R_cmb', 'BML_thickness',
        'P_cmb', 'Vp_core_cmb', 'rho_core_mean', 'h_solid_km', 'h_liquid_km']


def to_post(chains):
    recs = []
    for ch in chains:
        recs += ch[int(len(ch) * BURNIN_FRAC):]
    post = {k: np.array([get(r, k) for r in recs]) for k in KEYS}
    hs, hl, H = post['h_solid_km'], post['h_liquid_km'], post['BML_thickness']
    st = np.full(len(H), 'fail', dtype='<U8')
    st[(hs >= 1) & (hl >= 1)] = 'layered'
    st[(hs < 1) & (hl >= 1)] = 'molten'
    st[(hs >= 1) & (hl < 1)] = 'solid'
    st[H < H_MIN_BML] = 'none'
    post['state'] = st
    # v2: extra light element (a70+): w_X = w_C or w_H, 0 for Fe-S runs
    post['light'] = 'C' if np.isfinite(post['w_C']).any() else ('H' if np.isfinite(post['w_H']).any() else 'none')
    post['w_X'] = np.nan_to_num(post['w_C'] if post['light'] == 'C' else post['w_H'] if post['light'] == 'H' else np.zeros(len(H)))
    return post


print('loading chains')
chains, route = load_run(PREFIX)
post = to_post(chains)
CF.configure(route=route or 'B', verbose=False)
LIGHT = post['light']
CFX.configure(LIGHT, verbose=False)
print(f'  light element: {LIGHT}')
for s in STATES:
    print(f'  {s:<8s} {np.sum(post["state"] == s):7d}')

rng = np.random.default_rng(SEED)
ok = np.isfinite(post['P_cmb']) & np.isfinite(post['Vp_core_cmb']) & (post['state'] != 'fail')
idx = rng.choice(np.flatnonzero(ok), size=min(N_PLOT, ok.sum()), replace=False)

# core-top density and Vp recomputed from the EoS (sanity check against the chain)
rho_top = np.full(len(idx), np.nan)
vp_top = np.full(len(idx), np.nan)
for j, i in enumerate(idx):
    pr = CFX.core_properties(post['P_cmb'][i], post['T_core'][i], post['w_S'][i], post['w_X'][i])
    rho_top[j], vp_top[j] = float(pr['rho']), float(pr['Vp'])
dvp = vp_top - post['Vp_core_cmb'][idx]
print(f'  Vp check (EoS - chain): median {np.nanmedian(dvp):+.4f}, '
      f'max |d| {np.nanmax(np.abs(dvp)):.4f} km/s')


# ══════════════════════════════════════════════════════════════════════════
# literature core-top values from profiles (panel a)
# ══════════════════════════════════════════════════════════════════════════
def core_top(depth, rho, vp, zmin=1200.0, jump=1.0):
    """first density jump > `jump` g/cm3 below zmin = top of the metal core"""
    o = np.argsort(depth)
    depth, rho, vp = depth[o], rho[o], vp[o]
    m = depth > zmin
    d, r, v = depth[m], rho[m], vp[m]
    k = np.flatnonzero(np.diff(r) > jump)
    if k.size == 0:
        return np.nan, np.nan
    return r[k[0] + 1], v[k[0] + 1]


khan_top = []
for f in sorted(glob.glob(os.path.join(KHAN_MODEL_DIR, 'Model_*.txt'))):
    try:
        d = np.loadtxt(f, comments='#')
    except Exception:
        continue
    rho_k, vp_k = d[:, 3], d[:, 1]
    if np.nanmax(rho_k) > 100: rho_k = rho_k / 1e3
    if np.nanmax(vp_k) > 100:  vp_k = vp_k / 1e3
    khan_top.append(core_top(d[:, 0], rho_k, vp_k))
khan_top = np.array(khan_top) if khan_top else np.empty((0, 2))
print(f'  Khan 2023 ensemble: {len(khan_top)} models')

sam_top = (np.nan, np.nan)
try:
    s_rho, s_r1 = np.loadtxt(os.path.join(SAMUEL_BASE, 'PANEL_J', 'rho_profile.dat')).T
    s_vp, s_r2 = np.loadtxt(os.path.join(SAMUEL_BASE, 'PANEL_K', 'vp_profile.dat')).T
    # core top from the density jump; Vp read on the Vp file's own grid, 10 km below
    # the jump (interpolating Vp onto the density grid picked the BML side, ~5.6 km/s)
    d_rho = R_MARS - s_r1
    rho_top_s, _ = core_top(d_rho, s_rho / 1e3, np.zeros_like(s_rho))
    o = np.argsort(d_rho)
    jump = np.flatnonzero((np.diff(s_rho[o] / 1e3) > 1.0) & (d_rho[o][1:] > 1200))
    z_top = d_rho[o][jump[0] + 1]
    d_vp = R_MARS - s_r2
    ov = np.argsort(d_vp)
    vp_top_s = np.interp(z_top + 10.0, d_vp[ov], s_vp[ov] / 1e3)
    sam_top = (rho_top_s, vp_top_s)
    print(f'  Samuel 2023 core top: rho {sam_top[0]:.2f}, Vp {sam_top[1]:.2f}')
except Exception as e:
    print(f'  Samuel 2023 not loaded ({e})')


# ══════════════════════════════════════════════════════════════════════════
# comparison run (grey background): stored quantities only, core-top rho from core_fes (Fe-S)
# ══════════════════════════════════════════════════════════════════════════
cmp = None
if COMPARE:
    try:
        cpost = to_post(load_run(COMPARE)[0])
        cok = np.isfinite(cpost['P_cmb']) & np.isfinite(cpost['Vp_core_cmb']) & (cpost['state'] != 'fail')
        cidx = rng.choice(np.flatnonzero(cok), size=min(N_PLOT, cok.sum()), replace=False)
        crho = np.array([float(CF.core_properties(cpost['P_cmb'][i], cpost['T_core'][i], cpost['w_S'][i])['rho'])
                         for i in cidx])
        crm = cpost['rho_core_mean'][cidx]
        crm = crm / 1e3 if np.nanmedian(crm) > 100 else crm
        cmp = dict(rho_top=crho, vp=cpost['Vp_core_cmb'][cidx], rho_mean=crm,
                   R=cpost['R_cmb'][cidx], wtot=cpost['w_S'][cidx] + cpost['w_X'][cidx])
    except SystemExit as e:
        print(f'  compare run not loaded ({e})')
# overlay runs in figure 1 (e.g. a79, Fe-S-H): one colour per run, core-top values from core_fes_x
ovl1 = []
for k, pref in enumerate(OVERLAY):
    try:
        po = to_post(load_run(pref)[0])
    except SystemExit as e:
        print(f'  overlay {pref} not loaded ({e})'); continue
    CFX.configure(po['light'], verbose=False)
    ook = np.isfinite(po['P_cmb']) & np.isfinite(po['Vp_core_cmb']) & (po['state'] != 'fail')
    oi = rng.choice(np.flatnonzero(ook), size=min(N_PLOT, ook.sum()), replace=False)
    orho = np.array([float(CFX.core_properties(po['P_cmb'][i], po['T_core'][i], po['w_S'][i], po['w_X'][i])['rho'])
                     for i in oi])
    orm = po['rho_core_mean'][oi]
    orm = orm / 1e3 if np.nanmedian(orm) > 100 else orm
    ovl1.append(dict(lab=f"{pref.replace('chain_', '')} (Fe-S-{po['light']})", col=OVERLAY_COL[k % 3],
                     rho_top=orho, vp=po['Vp_core_cmb'][oi], rho_mean=orm, R=po['R_cmb'][oi],
                     wtot=po['w_S'][oi] + po['w_X'][oi]))
CFX.configure(LIGHT, verbose=False)
OVL_KW = dict(s=5, alpha=0.30, rasterized=True, zorder=1)

CMP_KW = dict(s=5, color='0.75', alpha=0.35, rasterized=True, zorder=0)
CMP_LABEL = f'{COMPARE.replace("chain_", "")} (Fe-S, no SKS)' if COMPARE else ''


# ══════════════════════════════════════════════════════════════════════════
# figure
# ══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(1, 3, figsize=(21, 6.2))
st = post['state'][idx]

# (a) core-top density vs core-top Vp
a = ax[0]
if cmp is not None:
    a.scatter(cmp['rho_top'], cmp['vp'], label=CMP_LABEL, **CMP_KW)
for o in ovl1:
    a.scatter(o['rho_top'], o['vp'], color=o['col'], label=o['lab'], **OVL_KW)
for s in STATES:
    m = st == s
    if m.any():
        a.scatter(rho_top[m], vp_top[m], s=6, alpha=0.4, color=STATE_COLOR[s],
                  label=f'{s} ({m.sum()})', rasterized=True)

P_ref = REF_P if REF_P is not None else float(np.nanmedian(post['P_cmb']))
for k, T in enumerate(REF_T):
    r_ = np.array([float(CF.core_properties(P_ref, T, w)['rho']) for w in WS_GRID])
    v_ = np.array([float(CF.core_properties(P_ref, T, w)['Vp']) for w in WS_GRID])
    a.plot(r_, v_, color='k', lw=1.2, ls=['-', '--', ':'][k % 3],
           label=f'Fe–FeS, {P_ref:.0f} GPa, {T:.0f} K')
    a.plot(r_[0], v_[0], 'k*', ms=12)          # pure Fe end of the curve
    for w in (0.1, 0.2, 0.3):
        i = np.argmin(np.abs(WS_GRID - w))
        if k == 0:
            a.annotate(f'$w_S$={w:.1f}', (r_[i], v_[i]), textcoords='offset points',
                       xytext=(4, -12), fontsize=10)

if LIGHT != 'none':
    wx_ref = float(np.nanmedian(post['w_X']))
    T_mid = REF_T[len(REF_T) // 2]
    rr, vv = [], []
    for w in WS_GRID:
        pr = CFX.core_properties(P_ref, T_mid, w, wx_ref)
        rr.append(float(pr['rho'])); vv.append(float(pr['Vp']))
    a.plot(rr, vv, color='#D2691E', lw=1.6,
           label=f'Fe–S–{LIGHT}, $w_{LIGHT}$={100*wx_ref:.1f}%, {P_ref:.0f} GPa, {T_mid:.0f} K')

if len(khan_top):
    a.scatter(khan_top[:, 0], khan_top[:, 1], s=14, marker='s', facecolor='none',
              edgecolor=LIT_BOX['Khan 2023']['color'], lw=0.8, label='Khan 2023 ensemble')
if np.isfinite(sam_top[0]):
    a.plot(*sam_top, 'D', ms=9, color=LIT_BOX['Samuel 2023']['color'], label='Samuel 2023')

a.set_xlabel(r'density at top of metal core (g/cm$^3$)', fontsize=FS)
a.set_ylabel('Vp at top of metal core (km/s)', fontsize=FS)
a.set_title('(a) core top', fontsize=FS)

# (b) mean core density vs core-top Vp
b = ax[1]
if cmp is not None:
    b.scatter(cmp['rho_mean'], cmp['vp'], **CMP_KW)
for o in ovl1:
    b.scatter(o['rho_mean'], o['vp'], color=o['col'], **OVL_KW)
rm = post['rho_core_mean'][idx]
if np.nanmedian(rm) > 100:
    rm = rm / 1e3
for s in STATES:
    m = st == s
    if m.any():
        b.scatter(rm[m], post['Vp_core_cmb'][idx][m], s=6, alpha=0.4,
                  color=STATE_COLOR[s], rasterized=True)
for name, box in LIT_BOX.items():
    (r0, r1), (v0, v1) = box['rho'], box['vp']
    b.add_patch(plt.Rectangle((r0, v0), r1 - r0, v1 - v0, fill=False,
                              ec=box['color'], lw=2))
    b.annotate(name, (r1, v1), textcoords='offset points', xytext=(3, 3),
               fontsize=11, color=box['color'])
b.set_xlabel(r'mean core density (g/cm$^3$)', fontsize=FS)
b.set_title('(b) whole core', fontsize=FS)

# constant K_S = rho Vp^2 guide lines (GPa) on both panels
for p in ax[:2]:
    xl, yl = p.get_xlim(), p.get_ylim()
    xx = np.linspace(*xl, 50)
    for K in range(100, 260, 20):
        yy = np.sqrt(K / xx)
        p.plot(xx, yy, color='0.8', lw=0.8, zorder=0)
        if yl[0] < yy[-1] < yl[1]:
            p.text(xl[1], yy[-1], f' {K}', color='0.6', fontsize=10, va='center')
    p.set_xlim(xl); p.set_ylim(yl)
    p.tick_params(labelsize=14)
    p.grid(alpha=0.3)


# (c) w_S vs R_cmb: does the molten state hit the pure-Fe limit (w_S = 0)?
c = ax[2]
wtot = post['w_S'][idx] + post['w_X'][idx]
if cmp is not None:
    c.scatter(cmp['R'], cmp['wtot'], **CMP_KW)
for o in ovl1:
    c.scatter(o['R'], o['wtot'], color=o['col'], **OVL_KW)
for s_ in STATES:
    m = st == s_
    if m.any():
        c.scatter(post['R_cmb'][idx][m], wtot[m], s=6, alpha=0.4,
                  color=STATE_COLOR[s_], rasterized=True)
c.axhline(0.0, color='k', lw=1.2, ls='--')
c.text(c.get_xlim()[0], 0.005, '  pure Fe (no Ni)', fontsize=11, va='bottom')
c.set_xlabel(r'$R_{CMB}$ (km)', fontsize=FS)
c.set_ylabel(r'$w_S$' if LIGHT == 'none' else r'$w_S + w_X$ (total light element)', fontsize=FS)
c.set_title(r'(c) light-element content vs core radius', fontsize=FS)
c.tick_params(labelsize=14)
c.grid(alpha=0.3)

print('  fraction with w_S < 0.02, by state (full posterior, not subsample):')
for s_ in STATES:
    m = post['state'] == s_
    if m.any():
        low = post['w_S'][m] < 0.02
        rlow = post['R_cmb'][m][low]
        extra = f', R_cmb of those: {np.median(rlow):.0f} [{rlow.min():.0f}, {rlow.max():.0f}] km' if low.any() else ''
        print(f'    {s_:<8s} {low.mean():6.3f}  (n={m.sum()}){extra}')

print('  prior-wall check, by state (fraction of samples):')
for s_ in STATES:
    m = post['state'] == s_
    if m.any():
        r, w = post['R_cmb'][m], post['w_S'][m]
        print(f'    {s_:<8s} R_cmb<1420: {np.mean(r < 1420):6.3f}   w_S<0.02: {np.mean(w < 0.02):6.3f}   '
              f'both: {np.mean((r < 1420) & (w < 0.02)):6.3f}')

ax[0].legend(fontsize=10, loc='upper left', markerscale=2)
ax[1].set_xlim(left=min(ax[1].get_xlim()[0], 6.1))
fig.suptitle(f'{PREFIX}   (core EoS route {route};  grey: constant $K_S=\\rho V_P^2$, GPa)',
             fontsize=FS)
fig.tight_layout()
if SAVE_FIG:
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, TAG + '_rho_vp_plane.png')
    fig.savefig(out, dpi=200)
    print('saved', out)


# ══════════════════════════════════════════════════════════════════════════
# figure 2: core radius / mean core density / core-top Vp marginals vs literature
#   radius   fluid family (ScS, spin) measures R_ScS; Samuel / Khan report the metal core R_cmb
#   density  fluid family has no BML: their mean core density is the volume average inside R_ScS
#            rho_bulk = [rho_core R_cmb^3 + rho_liq (R_ScS^3 - R_cmb^3)] / R_ScS^3
#            (a solid BML sublayer sits above R_ScS and is not included)
#   Vp       everyone reports the metal; differences are core-top pressure, not material
# ══════════════════════════════════════════════════════════════════════════
C_METAL, C_FLUID = '#3E7C8C', '#CD5C5C'
LIT_R = [
    ('Stahler 2021 (ScS)',      1790.0, 1870.0, 'fluid'),
    ('Duran 2022 (ScS)',        1830.0, 1870.0, 'fluid'),
    ('Drilleau 2022 (ScS)',     1730.0, 1875.0, 'fluid'),
    ('Le Maistre 2023 (spin)',  1780.0, 1890.0, 'fluid'),
    ('Irving 2023 (ScS, SKS)',  1780.0, 1810.0, 'fluid'),
    ('Samuel 2023 (BML)',       1630.0, 1670.0, 'metal'),
    ('Khan 2023 (BML)',         1645.0, 1705.0, 'metal'),
    ('Khan 2026 P-PMM',         1700.0, 1816.0, 'metal'),
]
# density and Vp ranges were read from a review figure, NOT yet checked against Khan 2026 Table 11
LIT_RHO = [
    ('Stahler 2021 (ScS)',      5.70, 6.30, 'fluid'),
    ('Duran 2022 (ScS)',        6.00, 6.20, 'fluid'),
    ('Le Maistre 2023 (spin)',  6.00, 6.30, 'fluid'),
    ('Irving 2023 (ScS, SKS)',  6.20, 6.30, 'fluid'),
    ('Samuel 2023 (BML)',       6.40, 6.60, 'metal'),
    ('Khan 2023 (BML)',         6.55, 6.75, 'metal'),
    ('Drilleau 2026',           6.40, 6.60, 'metal'),
]
LIT_VP = [
    ('Irving 2023 (ScS, SKS)',  4.90, 5.00, 'fluid'),
    ('Samuel 2023 (BML)',       5.00, 5.20, 'metal'),
    ('Khan 2023 (BML)',         5.20, 5.40, 'metal'),
    ('Drilleau 2026',           5.00, 5.20, 'metal'),
]


def marginals(p):
    ok = np.isfinite(p['R_cmb']) & np.isfinite(p['Vp_core_cmb']) & (p['state'] != 'fail')
    rc = p['R_cmb'][ok]
    hl = np.where(p['state'][ok] == 'none', 0.0, np.nan_to_num(p['h_liquid_km'][ok]))
    rs = rc + hl                                   # ScS reflects from the top of the liquid
    rho = p['rho_core_mean'][ok]
    rho = rho / 1e3 if np.nanmedian(rho) > 100 else rho
    rl = p['rho_liquid_bml'][ok]
    rl = rl / 1e3 if np.nanmedian(rl[np.isfinite(rl) & (rl > 0)]) > 100 else rl
    vc, vt = rc ** 3, rs ** 3
    bulk = np.where(vt > vc, (rho * vc + np.where(np.isfinite(rl), rl, np.nan) * (vt - vc)) / vt, rho)
    return dict(rc=rc, rs=rs, rho=rho, bulk=bulk, vp=p['Vp_core_cmb'][ok], wx=p['w_X'][ok])


if MARGINALS:
    M = marginals(post)
    ovl = []
    for k, pref in enumerate(OVERLAY):
        try:
            po = to_post(load_run(pref)[0])
            ovl.append((pref.replace('chain_', ''), po['light'], marginals(po), OVERLAY_LS[k % 3]))
        except SystemExit as e:
            print(f'  overlay {pref} not loaded ({e})')
    run_lab = f"{PREFIX.replace('chain_', '')} (Fe-S{'-' + LIGHT if LIGHT != 'none' else ''})"

    print('\nfigure 2 numbers (5/50/95)')
    for nm, x in [('R_cmb', M['rc']), ('R_ScS', M['rs']), ('rho_core', M['rho']),
                  ('rho inside R_ScS', M['bulk']), ('Vp core top', M['vp'])]:
        x = x[np.isfinite(x)]
        print(f'  {nm:<17s} {np.percentile(x, [5, 50, 95]).round(3)}   sd {x.std(ddof=1):.3g}')
    for lab, lt, m, _ in ovl:
        print(f'  overlay {lab} (Fe-S-{lt}): R_cmb {np.median(m["rc"]):.0f}, R_ScS {np.median(m["rs"]):.0f}, '
              f'rho {np.median(m["rho"]):.3f}, bulk {np.nanmedian(m["bulk"]):.3f}, Vp {np.median(m["vp"]):.3f}')

    PANELS = [
        ('core radius (km)', LIT_R, (1380.0, 2260.0),
         [(M['rc'], C_METAL, '$R_{cmb}$ (metal core)', 'rc'),
          (M['rs'], C_FLUID, '$R_{ScS} = R_{cmb} + h_{liq}$', 'rs')]),
        (r'mean core density (g cm$^{-3}$)', LIT_RHO, (5.40, 8.40),
         [(M['rho'], C_METAL, 'metal core', 'rho'),
          (M['bulk'], C_FLUID, 'mean inside $R_{ScS}$', 'bulk')]),
        ('$V_P$ at core top (km s$^{-1}$)', LIT_VP, (4.30, 6.60),
         [(M['vp'], C_METAL, 'metal core top', 'vp')]),
    ]
    n_row = max(len(t[1]) for t in PANELS) + 3
    h_top = 0.34 * n_row + 0.5
    fig2, axes = plt.subplots(2, 3, figsize=(21.0, h_top + 5.0),
                              gridspec_kw=dict(height_ratios=[h_top, 5.0], hspace=0.06, wspace=0.13))
    for icol, (xlabel, table, xlim, curves) in enumerate(PANELS):
        axt, axb = axes[0, icol], axes[1, icol]
        span = xlim[1] - xlim[0]
        label_x = xlim[1] - 0.01 * span
        rows = [(nm, lo, 0.5 * (lo + hi), hi, fam, False) for nm, lo, hi, fam in table]
        for data, c_, lab, key in curves:
            fam = 'fluid' if c_ == C_FLUID else 'metal'
            x = data[np.isfinite(data)]
            a_, b_, c2 = np.percentile(x, [16, 50, 84])
            rows.append((f'This study {LIGHT}, {lab}', a_, b_, c2, fam, True))
            for olab, olt, m, ls in ovl:
                xo = m[key][np.isfinite(m[key])]
                a_, b_, c2 = np.percentile(xo, [16, 50, 84])
                rows.append((f'This study {olt}, {lab}', a_, b_, c2, fam, 'ovl'))
        order = (sorted([t for t in rows if t[4] == 'metal'], key=lambda t: t[2])
                 + sorted([t for t in rows if t[4] == 'fluid'], key=lambda t: t[2]))
        for i, (nm, lo, mid, hi, fam, own) in enumerate(order):
            y, c_ = i + 1, (C_FLUID if fam == 'fluid' else C_METAL)
            if own == 'ovl':      # overlay run: hatched bar, square marker
                axt.plot([lo, hi], [y, y], lw=9, color='w', solid_capstyle='butt', zorder=5)
                axt.fill_between([lo, hi], y - 0.17, y + 0.17, facecolor='w', edgecolor=c_,
                                 hatch='////', lw=1.5, zorder=5)
                axt.plot([mid], [y], 's', ms=7, color='w', mec='k', mew=1.2, zorder=6)
            elif own:
                axt.plot([lo, hi], [y, y], lw=9, color=c_, solid_capstyle='butt', zorder=5)
                axt.plot([mid], [y], 'o', ms=7, color='w', mec='k', mew=1.2, zorder=6)
            else:
                axt.plot([lo, hi], [y, y], lw=7, color=c_, alpha=0.45, solid_capstyle='butt', zorder=3)
                axt.plot([mid], [y], 'o', ms=6, color=c_, zorder=4)
            axt.plot([hi + 0.01 * span, label_x - 0.006 * span], [y, y], ls=':', lw=0.8, color='0.65')
            axt.text(label_x, y, nm, fontsize=FS - 4, va='center', ha='right', color=c_,
                     fontweight='bold' if own else 'normal')
        axt.set_xlim(*xlim); axt.set_ylim(0.3, len(order) + 0.7); axt.set_yticks([])
        axt.tick_params(labelsize=14, labelbottom=False)
        for sp in ['left', 'right', 'top']:
            axt.spines[sp].set_visible(False)

        bins = np.linspace(xlim[0], xlim[1], 71)
        for data, c_, lab, key in curves:
            x = data[np.isfinite(data)]
            axb.hist(x, bins=bins, density=True, color=c_, alpha=0.55, lw=0, zorder=2)
            axb.hist(x, bins=bins, density=True, histtype='step', color=c_, lw=2.0, zorder=3)
            axb.axvline(np.median(x), color=c_, ls='--', lw=1.6, zorder=4)
            axb.plot([], [], lw=7, color=c_, alpha=0.55, label=f'{lab}   sd {x.std(ddof=1):.3g}')
            for olab, olt, m, ls in ovl:
                xo = m[key][np.isfinite(m[key])]
                axb.hist(xo, bins=bins, density=True, histtype='step', color=c_, lw=1.6, ls=ls, zorder=4)
                if key in ('rc', 'rho', 'vp'):
                    axb.plot([], [], color='k', lw=1.6, ls=ls, label=f'{olab} (Fe-S-{olt})')
        axb.set_xlim(*xlim)
        axb.set_xlabel(xlabel, fontsize=FS)
        if icol == 0:
            axb.set_ylabel('posterior density', fontsize=FS)
        axb.tick_params(labelsize=14)
        axb.legend(loc='lower right', fontsize=FS - 4, framealpha=0.92)
    axes[0, 0].plot([], [], lw=7, color=C_FLUID, alpha=0.55, label='applies inside the fluid outer edge  ($R_{ScS}$)')
    axes[0, 0].plot([], [], lw=7, color=C_METAL, alpha=0.55, label='applies to the metal core  ($R_{cmb}$)')
    fig2.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper left', ncol=2, fontsize=FS - 2,
                frameon=False, bbox_to_anchor=(0.06, 0.985))
    fig2.suptitle(f'filled = {run_lab}; hatched bars and dashed outlines = {", ".join(f"{o[0]} (Fe-S-{o[1]})" for o in ovl) or "none"}; '
                  'density and Vp literature ranges not yet checked', fontsize=FS - 2, y=0.94)
    fig2.subplots_adjust(left=0.045, right=0.995, top=0.90, bottom=0.075)
    if SAVE_FIG:
        out2 = os.path.join(OUT_DIR, TAG + '_core_marginals.png')
        fig2.savefig(out2, dpi=200)
        print('saved', out2)
plt.show()
