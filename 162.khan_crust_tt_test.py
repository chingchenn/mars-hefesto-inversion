#!/usr/bin/env python
"""
162. Quick test: Khan 2023 crustal velocities instead of the stretched Samuel crust (M, 12/10).

161 showed that the Samuel 2023 crust stretched to 0-h (_a84.py) is much faster than the
receiver-function-constrained Khan et al. (2023) crust (vertical S time 0-50 km: 14.2 s vs
16.8 s). Hypothesis: the travel times then pull the mantle Mg# down (slower, heavier mantle),
which makes the planet too heavy.

Test: same a86 samples as 99 (heavy/low-Mg# H0-H3 and light/high-Mg# L0-L1, dws = 0).
Only the crustal VELOCITIES change: Vp, Vs over 0-h are the pointwise median of the 1000
Khan 2023 models at the absolute depth (khan2023_crust_median.txt; Khan Moho ~45 km, so for
h > 45 the 45-h segment gets Khan's mantle velocities). Density and the Wieczorek crust
search are unchanged, so mass and MoI are as in a86. Source depths unchanged.
Expectation if the hypothesis holds: the heavy (low-Mg#) samples lose their travel-time
advantage over the light (high-Mg#) ones.

Run on beno3 (repo root; needs 99_out/ only for the baseline column):
  for i in 0 1 2 3 4 5; do CASE_SEL=$i NPROC=6 nohup python 162.khan_crust_tt_test.py > 162_$i.log 2>&1 & done
  MERGE=1 python 162.khan_crust_tt_test.py
"""
import os, sys, json, glob, importlib.util
import numpy as np

HERE   = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, '162_out')
_k     = np.loadtxt(os.path.join(HERE, 'khan2023_crust_median.txt'))
KHAN   = {'z_km': _k[:, 0], 'vp': _k[:, 1], 'vs': _k[:, 2]}

def _load99():
    spec = importlib.util.spec_from_file_location('t99', os.path.join(HERE, '99.core_compensation_test.py'))
    t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
    return t

def build_cases():
    cases = [c for c in _load99().build_cases() if c['dws'] == 0.0]
    for k, c in enumerate(cases):
        c['id'] = k
    return cases

def khan_crust(z_km, crust, samuel_cache):
    z = np.asarray(z_km, float)
    vp = np.interp(z, KHAN['z_km'], KHAN['vp'])
    vs = np.interp(z, KHAN['z_km'], KHAN['vs'])
    return np.full(len(z), crust['rho_c']/1e3), vp, vs

def run(cases, sel, nproc):
    os.makedirs(OUTDIR, exist_ok=True)
    todo = [c for c in cases if c['id'] % nproc == sel
            and not os.path.exists(os.path.join(OUTDIR, f"case_{c['id']:03d}.json"))]
    print(f'CASE_SEL {sel}/{nproc}: {len(todo)} to run', flush=True)
    if not todo:
        return
    m = _load99().load_model()
    m.sc_crust = khan_crust
    for c in todo:
        rd = os.path.join(m.MCMC_DIR, 't162', f"case_{c['id']:03d}")
        os.makedirs(rd, exist_ok=True)
        print(f"\n== case {c['id']} {c['sample']} chain {c['chain']}", flush=True)
        tot, _, comp, _, _ = m.forward(c['params'], rd, f"t162_{c['id']:03d}", m._samuel_cache)
        out = {k: c[k] for k in ('id', 'sample', 'group', 'chain')}
        out['Mg#'] = c['params']['Mg#']; out['total'] = tot
        if comp is not None:
            for k in ('misfit_tt', 'tt_n_miss', 'mass_sigma', 'moi_sigma', 'sks_pp_pred',
                      'h_crust', 'rho_crust', 'tt_miss_by_event'):
                v = comp.get(k)
                out[k] = float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v
        with open(os.path.join(OUTDIR, f"case_{c['id']:03d}.json"), 'w') as f:
            json.dump(out, f, default=str)
        print('  ->', {k: out.get(k) for k in ('misfit_tt', 'tt_n_miss', 'h_crust')}, flush=True)

def merge():
    R = sorted([json.load(open(f)) for f in glob.glob(os.path.join(OUTDIR, 'case_*.json'))],
               key=lambda r: r['sample'])
    base = {}
    for f in glob.glob(os.path.join(HERE, '99_out', 'case_*.json')):
        r = json.load(open(f))
        if r['dws'] == 0.0:
            base[r['sample']] = r
    f = lambda v, fmt: (fmt % v) if isinstance(v, (int, float)) else '--'
    print(f"{'smp':>4} {'ch':>3} {'Mg#':>6} | {'tt Samuel':>9} {'tt Khan':>8} {'diff':>6} | "
          f"{'miss S':>6} {'miss K':>6} | {'mass_s':>6} {'moi_s':>5} {'h':>5} | {'SKS S':>6} {'SKS K':>6}")
    for r in R:
        b = base.get(r['sample'], {})
        d = (r['misfit_tt'] - b['misfit_tt']) if isinstance(r.get('misfit_tt'), float) and isinstance(b.get('misfit_tt'), float) else None
        print(f"{r['sample']:>4} {r['chain']:3d} {r['Mg#']:6.3f} | {f(b.get('misfit_tt'),'%9.2f'):>9} "
              f"{f(r.get('misfit_tt'),'%8.2f'):>8} {f(d,'%+6.2f'):>6} | {f(b.get('tt_n_miss'),'%6.0f'):>6} "
              f"{f(r.get('tt_n_miss'),'%6.0f'):>6} | {f(r.get('mass_sigma'),'%6.2f'):>6} "
              f"{f(r.get('moi_sigma'),'%5.2f'):>5} {f(r.get('h_crust'),'%5.1f'):>5} | "
              f"{f(b.get('sks_pp_pred'),'%6.1f'):>6} {f(r.get('sks_pp_pred'),'%6.1f'):>6}")
    H = [r['misfit_tt'] for r in R if r['group'] == 'heavy' and isinstance(r.get('misfit_tt'), float)]
    L = [r['misfit_tt'] for r in R if r['group'] == 'light' and isinstance(r.get('misfit_tt'), float)]
    HB = [base[s]['misfit_tt'] for s in base if s.startswith('H')]
    LB = [base[s]['misfit_tt'] for s in base if s.startswith('L')]
    if H and L and HB and LB:
        print(f"\nlight - heavy travel-time gap: Samuel crust {np.mean(LB)-np.mean(HB):+.2f}, Khan crust {np.mean(L)-np.mean(H):+.2f}")

if __name__ == '__main__':
    if os.environ.get('MERGE'):
        merge()
    else:
        cases = build_cases()
        sel, nproc = int(os.environ.get('CASE_SEL', 0)), int(os.environ.get('NPROC', 1))
        if sel == 0:
            for c in cases:
                print(c['id'], c['sample'], c['chain'], round(c['params']['Mg#'], 3))
        run(cases, sel, nproc)
