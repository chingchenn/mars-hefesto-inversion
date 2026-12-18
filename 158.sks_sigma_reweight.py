#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 158: what changes if the SKS-PP sigma at S1000a is 10 s (Irving 2023, Samuel 2023) instead of 30 s?
#      Answered without a new MCMC: reweight a run that used --sks_sigma 30.
#
#   python 158.sks_sigma_reweight.py                       # PREFIX below (a75)
#   PREFIX=chain_a85_YM20 python 158.sks_sigma_reweight.py # a85 once it has enough steps
#   MODE=nomoi python 158.sks_sigma_reweight.py            # drop the MoI term instead (Weiyi Liu,
#                                                          # 12/2026: mass only, no MoI)
#
# MODE=nomoi: total misfit = ... + mass_sigma + moi_sigma, moi_sigma = |MoI res|/MOI_SIGMA (no cap),
# so removing the MoI term is w = exp(+moi_sigma). Caveat: this only reweights what the run already
# sampled; regions that the MoI term excluded are not explored, so shifts are a LOWER bound.
#
# Weight. In 26fall_main_mcmc_a72/_a84 the S1000a event has two phases (SS-PP, SKS-PP) and the
# event misfit is their MEAN, y = min(|r|/sigma, RES_CAP) for SKS-PP. Changing sigma 30 -> 10 only
# changes y, so
#       w = exp(-(y10 - y30)/2),   y_s = min(|r|/s, RES_CAP)
# (not exp(-|r|/10 + |r|/30): that ignores the event averaging and the cap).
# Every record has SKS (--sks_exist), so sks_pp_pred is never None after burn-in.
# Records are chain states (rejected steps repeat), so all records after burn-in are used.
import os, json, glob
import numpy as np
import matplotlib.pyplot as plt
import mars_config as cfg

PREFIX      = os.environ.get('PREFIX', 'chain_a75_YM20')
MODE        = os.environ.get('MODE', 'sks')          # 'sks' (sigma 30 -> 10) or 'nomoi'
CHAIN_DIR   = os.environ.get('MCMC_DIR', cfg.MCMC_DIR)
SIG_OLD     = 30.0
SIG_NEW     = 10.0
SKS_OBS     = 339.3
N_PH_EVENT  = 2              # SS-PP + SKS-PP in S1000a
RES_CAP     = 10.0
BURNIN_FRAC = 1/3            # same as the 12/1 tables
DROP_LAST   = 1
MIN_STEPS   = 400
H_MIN_BML   = 1.0
SAVE_FIG    = os.environ.get('SAVE_FIG') == '1'
STATES      = ['none', 'solid', 'layered', 'molten']
FS = 14

KEYS = ['R_cmb', 'BML_thickness', 'h_liquid_km', 'h_solid_km', 'w_S', 'w_C', 'w_H', 'T_core',
        'Mg#', 'Mg#_bulk_bml', 'Vp_core_cmb', 'rho_core_mean', 'sks_pp_pred', 'misfit_tt',
        'mass_sigma', 'moi_sigma', 'moi_pred', 'M_pred']
SHOW = [('R_cmb', 'R_cmb (km)'), ('BML_thickness', 'BML thickness (km)'),
        ('h_liquid_km', 'h_liquid (km)'), ('Vp_core_cmb', 'core-top Vp (km/s)'),
        ('w_S', 'w_S'), ('wX', 'w_C or w_H'), ('T_core', 'T_core (K)'),
        ('sks_pp_pred', 'SKS-PP (s)'), ('Mg#', 'Mg# (mantle)'), ('mass_sigma', 'mass res (sigma)'),
        ('moi_sigma', 'MoI res (sigma)'), ('moi_pred', 'MoI pred')]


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


def get(rec, k):
    v = rec.get('params', {}).get(k, rec.get(k))
    return np.nan if v is None else float(v)


chains = []
for d in sorted(glob.glob(os.path.join(CHAIN_DIR, f'{PREFIX}_*'))):
    p = os.path.join(d, 'chain.jsonl')
    if not os.path.exists(p):
        continue
    R = load_jsonl(p)[:-DROP_LAST or None]
    if len(R) < MIN_STEPS:
        print(f'  {os.path.basename(d)} skipped ({len(R)} steps)')
        continue
    chains.append(R[int(len(R)*BURNIN_FRAC):])
if not chains:
    raise SystemExit(f'no usable chains for {PREFIX}')

post = {k: [] for k in KEYS}
cid = []
for i, ch in enumerate(chains):
    for r in ch:
        for k in KEYS:
            post[k].append(get(r, k))
        cid.append(i)
post = {k: np.array(v) for k, v in post.items()}
cid = np.array(cid)
post['wX'] = np.where(np.isfinite(post['w_C']), post['w_C'], post['w_H'])

hs, hl, H = post['h_solid_km'], post['h_liquid_km'], post['BML_thickness']
state = np.full(len(H), 'fail', dtype='<U8')
state[(hs >= 1) & (hl >= 1)] = 'layered'
state[(hs < 1) & (hl >= 1)] = 'molten'
state[(hs >= 1) & (hl < 1)] = 'solid'
state[H < H_MIN_BML] = 'none'

r = post['sks_pp_pred'] - SKS_OBS
ok = np.isfinite(r)
if (~ok).any():
    print(f'  {(~ok).sum()} records without SKS-PP dropped')
y_old = np.minimum(np.abs(r)/SIG_OLD, RES_CAP)
y_new = np.minimum(np.abs(r)/SIG_NEW, RES_CAP)
if MODE == 'nomoi':
    logw = post['moi_sigma'].copy()
    ok = ok & np.isfinite(logw)
    LAB_OLD, LAB_NEW = 'with MoI (run)', 'mass only (reweighted)'
else:
    logw = -(y_new - y_old)/N_PH_EVENT
    LAB_OLD, LAB_NEW = 'sigma 30 (run)', 'sigma 10 (reweighted)'
logw[~ok] = -np.inf
w = np.exp(logw - logw[ok].max())
w /= w.sum()

n = ok.sum()
ess = 1.0/np.sum(w**2)
print(f'\n{PREFIX}: {len(chains)} chains, {n} records after burn-in')
print(f'  importance ESS = {ess:.0f}  ({ess/n:.1%} of records; chain autocorrelation not included)')
cw = np.array([w[cid == i].sum() for i in range(len(chains))])
print(f'  chain weight after reweighting: max {cw.max():.2f} (chain {cw.argmax()}), '
      f'equal share {1/len(chains):.2f}')


def wq(x, ww, q):
    m = np.isfinite(x) & (ww > 0)
    x, ww = x[m], ww[m]
    o = np.argsort(x)
    c = np.cumsum(ww[o]); c /= c[-1]
    return np.interp(q, c, x[o])


u = ok/ok.sum()
print(f'\n{"":<22s}{LAB_OLD:>26s}{LAB_NEW:>28s}')
for k, lab in SHOW:
    a = wq(post[k], u, [0.16, 0.5, 0.84])
    b = wq(post[k], w, [0.16, 0.5, 0.84])
    if not np.isfinite(a).all():
        continue
    f = ('{:.4f}' if k == 'moi_pred' else '{:.3f}' if np.nanmedian(np.abs(post[k])) < 1
         else '{:.2f}' if k in ('Vp_core_cmb', 'mass_sigma', 'moi_sigma') else '{:.0f}')
    s = lambda q: f'{f.format(q[1])} [{f.format(q[0])}, {f.format(q[2])}]'
    print(f'{lab:<22s}{s(a):>26s}{s(b):>28s}')

print(f'\n{"P(|r| < 20 s)":<22s}{np.sum(u*(np.abs(r) < 20)):>26.2f}{np.sum(w*(np.abs(r) < 20)):>28.2f}')
print(f'{"P(|r| < 30 s)":<22s}{np.sum(u*(np.abs(r) < 30)):>26.2f}{np.sum(w*(np.abs(r) < 30)):>28.2f}')
print(f'{"P(Vp_core > 5.5)":<22s}{np.sum(u*(post["Vp_core_cmb"] > 5.5)):>26.2f}'
      f'{np.sum(w*(post["Vp_core_cmb"] > 5.5)):>28.2f}')
print(f'{"P(liquid layer)":<22s}{np.sum(u*(hl >= 1)):>26.2f}{np.sum(w*(hl >= 1)):>28.2f}')
for s_ in STATES:
    print(f'{"  state " + s_:<22s}{np.sum(u*(state == s_)):>26.2f}{np.sum(w*(state == s_)):>28.2f}')

# hard cut |r| <= 20 s (Irving's 2 x 10 s screen) for comparison
if MODE == 'sks':
    cut = ok & (np.abs(r) <= 20)
    print(f'\nhard cut |r| <= 20 s: {cut.sum()} records ({cut.sum()/n:.1%})')
    for k, lab in SHOW[:4]:
        q = np.nanpercentile(post[k][cut], [16, 50, 84])
        f = '{:.2f}' if k == 'Vp_core_cmb' else '{:.0f}'
        print(f'  {lab:<20s}{f.format(q[1])} [{f.format(q[0])}, {f.format(q[2])}]')

# ── figure: marginals, run vs reweighted ───────────────────────────────────
fig, axs = plt.subplots(3, 4, figsize=(17, 11))
for ax, (k, lab) in zip(axs.flat, SHOW):
    x = post[k]
    m = np.isfinite(x) & ok
    if m.sum() == 0:
        ax.set_visible(False)
        continue
    bins = np.linspace(np.nanpercentile(x[m], 0.5), np.nanpercentile(x[m], 99.5), 40)
    ax.hist(x[m], bins=bins, weights=u[m], density=True, color='#BBBBBB', label=LAB_OLD)
    ax.hist(x[m], bins=bins, weights=w[m], density=True, histtype='step', lw=2,
            color='#CD5C5C', label=LAB_NEW)
    if k == 'sks_pp_pred':
        ax.axvline(SKS_OBS, color='k', ls='--', lw=1)
    if k == 'Vp_core_cmb':
        ax.axvspan(4.89, 5.05, color='k', alpha=0.1, lw=0)
    ax.set_xlabel(lab, fontsize=FS)
    ax.set_yticks([])
    ax.tick_params(labelsize=14)
axs.flat[0].legend(fontsize=11, frameon=False)
fig.suptitle(f'{PREFIX}: {LAB_OLD} vs {LAB_NEW} (ESS {ess:.0f} of {n})', fontsize=FS)
fig.tight_layout()
if SAVE_FIG:
    os.makedirs(cfg.FIG_DIR, exist_ok=True)
    out = os.path.join(cfg.FIG_DIR, f'158_{MODE}_{PREFIX}.png')
    fig.savefig(out, dpi=200)
    print(f'saved {out}')
plt.show()
