#!/usr/bin/env python
"""
161. Crustal velocity: stretched Samuel 2023 crust (_a84.py) vs Khan 2023 ensemble (M, 12/7).

95/96 showed that the travel times want a slower shallow structure: thicker crust or a
lower mantle Mg#. In _a84.py the crust velocities are the Samuel 2023 crust (Fig. 1k,
three layers, Moho 66.6 km) stretched to 0-h. This compares that crust with the 1000
Khan et al. (2023) models, whose crust is constrained by InSight receiver functions.

Metrics: Vp, Vs profiles 0-100 km; vertical one-way P and S times from the surface
to 50 and 80 km; Khan Moho depth distribution.
Run on the Mac (needs mars_config DATA_BASE): python 161.crust_velocity_compare.py
SAVE_FIG=1 saves figures/161_crust_velocity_compare.png
"""
import os, glob
import numpy as np
import matplotlib
if os.environ.get('SAVE_FIG'):
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'DejaVu Sans'
DATA_BASE = os.environ.get('DATA_BASE_OVERRIDE') or __import__('mars_config').DATA_BASE

R_MARS = 3389.5
SAMUEL_K = f"{DATA_BASE}/Mars_Samuel_2023/Nature_Samuel/METADATA_BML/DATA_FIG1/PANEL_K"
KHAN_DIR = f"{DATA_BASE}/Mars_Khan_2023/LSL_Models"
H_SAM = 66.6
H_LIST = [48.0, 56.0]
Z = np.arange(0.0, 100.01, 0.25)

def samuel():
    vp = np.loadtxt(os.path.join(SAMUEL_K, 'vp_profile.dat'))
    vs = np.loadtxt(os.path.join(SAMUEL_K, 'vs_profile.dat'))
    z = R_MARS - vp[:, 1]; o = np.argsort(z, kind='stable')
    return z[o], vp[o, 0]/1e3, vs[o, 0]/1e3

def step_interp(zq, z, v):
    """piecewise-constant/linear profile with repeated depths at discontinuities:
    value just below each query depth"""
    out = np.empty_like(zq)
    for i, q in enumerate(zq):
        k = np.searchsorted(z, q, side='right') - 1
        k = min(max(k, 0), len(z) - 2)
        if z[k+1] == z[k]:
            out[i] = v[k+1]
        else:
            out[i] = v[k] + (v[k+1] - v[k])*(q - z[k])/(z[k+1] - z[k])
    return out

zs, vps, vss = samuel()
sam = {'orig': (step_interp(Z, zs, vps), step_interp(Z, zs, vss))}
for h in H_LIST:
    # _a84.py: crust 0-h is the Samuel crust 0-66.6 stretched; below h the mantle
    # (here the Samuel mantle just below its Moho, as a placeholder)
    zz = np.where(Z < h, Z*H_SAM/h, H_SAM + (Z - h))
    sam[h] = (step_interp(zz, zs, vps), step_interp(zz, zs, vss))

kp, ks, kmoho = [], [], []
for f in sorted(glob.glob(os.path.join(KHAN_DIR, 'Model_*.txt'))):
    d = np.loadtxt(f, comments='#')
    z, vp, vs = d[:, 0], d[:, 1], d[:, 2]
    kp.append(step_interp(Z, z, vp)); ks.append(step_interp(Z, z, vs))
    jumps = np.where((np.diff(z) == 0) & (np.diff(vs) > 0.3))[0]
    kmoho.append(z[jumps[-1]] if len(jumps) else np.nan)
kp, ks, kmoho = np.array(kp), np.array(ks), np.array(kmoho)

def vtime(v, zmax):
    m = Z <= zmax
    return np.trapz(1.0/v[m], Z[m])

print(f'Khan Moho depth: median {np.nanmedian(kmoho):.1f} km [16-84%: {np.nanpercentile(kmoho,16):.1f}, {np.nanpercentile(kmoho,84):.1f}]  (n={len(kmoho)})')
print(f"{'model':>22} {'tP(0-50)':>9} {'tS(0-50)':>9} {'tP(0-80)':>9} {'tS(0-80)':>9} {'<Vs>0-45':>9}")
rows = [('Samuel orig (66.6 km)', *sam['orig'])] + [(f'Samuel stretched {h:.0f} km', *sam[h]) for h in H_LIST]
for name, vp, vs in rows:
    print(f"{name:>22} {vtime(vp,50):9.2f} {vtime(vs,50):9.2f} {vtime(vp,80):9.2f} {vtime(vs,80):9.2f} {np.mean(vs[Z<=45]):9.3f}")
for q in (16, 50, 84):
    tp50 = np.percentile([vtime(v, 50) for v in kp], q); ts50 = np.percentile([vtime(v, 50) for v in ks], q)
    tp80 = np.percentile([vtime(v, 80) for v in kp], q); ts80 = np.percentile([vtime(v, 80) for v in ks], q)
    vs45 = np.percentile(ks[:, Z <= 45].mean(1), q)
    print(f"{'Khan 2023 p'+str(q):>22} {tp50:9.2f} {ts50:9.2f} {tp80:9.2f} {ts80:9.2f} {vs45:9.3f}")

fig, axs = plt.subplots(1, 2, figsize=(11, 7), sharey=True)
for ax, K, key, lab in ((axs[0], ks, 1, 'Vs (km/s)'), (axs[1], kp, 0, 'Vp (km/s)')):
    lo, md, hi = np.percentile(K, [16, 50, 84], axis=0)
    ax.fill_betweenx(Z, lo, hi, color='0.75', label='Khan 2023, 16-84%')
    ax.plot(md, Z, color='0.3', lw=2, label='Khan 2023, median')
    ax.plot(sam['orig'][key], Z, 'k--', lw=2, label='Samuel 2023 (Moho 66.6 km)')
    for h, c in zip(H_LIST, ('tab:red', 'tab:blue')):
        ax.plot(sam[h][key], Z, color=c, lw=2, label=f'Samuel stretched to {h:.0f} km (_a84)')
    ax.set_xlabel(lab, fontsize=14); ax.tick_params(labelsize=14); ax.grid(alpha=0.3)
axs[0].set_ylabel('Depth (km)', fontsize=14); axs[0].set_ylim(100, 0)
axs[1].legend(loc='lower right', fontsize=10)
fig.suptitle('Crust: stretched Samuel 2023 vs Khan 2023 (receiver-function constrained)', fontsize=14)
fig.tight_layout()
if os.environ.get('SAVE_FIG'):
    os.makedirs('figures', exist_ok=True)
    fig.savefig('figures/161_crust_velocity_compare.png', dpi=150)
    print('saved figures/161_crust_velocity_compare.png')
else:
    plt.show()
