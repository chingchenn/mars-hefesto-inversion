#!/usr/bin/env python
"""
162. Quick test: Khan 2023 crustal velocities instead of the stretched Samuel crust (M, 12/10).

161 showed that the Samuel 2023 crust stretched to 0-h (_a84.py) is much faster than the
receiver-function-constrained Khan et al. (2023) crust (vertical S time 0-50 km: 14.2 s vs
16.8 s). Hypothesis: the travel times then pull the mantle Mg# down (slower, heavier mantle),
which makes the planet too heavy.

Test: same a86 samples as 99 (heavy/low-Mg# H0-H3 and light/high-Mg# L0-L1, dws = 0).
Each sample is run twice with the same parameters: crust S = _a84.py (Samuel 2023 crust
stretched to 0-h), crust K = Khan 2023 three-layer median crust stretched to 0-h the same way.
Only the crustal VELOCITIES differ. Density and the Wieczorek crust
search are unchanged, so mass and MoI are as in a86. Source depths unchanged.
Expectation if the hypothesis holds: the heavy (low-Mg#) samples lose their travel-time
advantage over the light (high-Mg#) ones.

Run on beno3 (repo root):
  for i in 0 1 2 3 4 5; do CASE_SEL=$i NPROC=6 nohup python 162.khan_crust_tt_test.py > 162_$i.log 2>&1 & done
  MERGE=1 python 162.khan_crust_tt_test.py
"""
import os, sys, json, glob, importlib.util
import numpy as np

HERE   = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, '162_out')
# Khan 2023 three-layer crust: medians over the 1000 LSL models of each interface depth and
# each layer's Vp, Vs (12/10). The pointwise median (khan2023_crust_median.txt) is NOT used:
# with absolute depths it put Khan's fast mantle (Vs 4.5) over 45-h and an LVZ below h, and
# most regional phases went missing (first 162 run).
KHAN_TOPS = np.array([0.0, 11.15, 28.21])          # km, layer tops; Moho 45.19
KHAN_MOHO = 45.19
KHAN_VP   = np.array([3.599, 4.735, 6.202])
KHAN_VS   = np.array([2.156, 2.840, 3.705])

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
    # same scheme as _a84.py's sc_crust (crust stretched to 0-h, Moho at h), Khan velocities
    zs = np.clip(np.asarray(z_km, float)*KHAN_MOHO/crust['h'], 0.0, KHAN_MOHO - 0.01)
    k = np.searchsorted(KHAN_TOPS, zs, side='right') - 1
    return np.full(len(zs), crust['rho_c']/1e3), KHAN_VP[k], KHAN_VS[k]

def run(cases, sel, nproc):
    os.makedirs(OUTDIR, exist_ok=True)
    todo = [c for c in cases if c['id'] % nproc == sel
            and not os.path.exists(os.path.join(OUTDIR, f"case_{c['id']:03d}.json"))]
    print(f'CASE_SEL {sel}/{nproc}: {len(todo)} to run', flush=True)
    if not todo:
        return
    m = _load99().load_model()
    samuel_crust = m.sc_crust
    for c in todo:
        out = {k: c[k] for k in ('id', 'sample', 'group', 'chain')}
        out['Mg#'] = c['params']['Mg#']
        for tag, fn in (('S', samuel_crust), ('K', khan_crust)):
            m.sc_crust = fn
            rd = os.path.join(m.MCMC_DIR, 't162', f"case_{c['id']:03d}_{tag}")
            os.makedirs(rd, exist_ok=True)
            print(f"\n== case {c['id']} {c['sample']} chain {c['chain']} crust {tag}", flush=True)
            tot, _, comp, _, _ = m.forward(c['params'], rd, f"t162_{c['id']:03d}_{tag}", m._samuel_cache)
            out[f'total_{tag}'] = tot
            if comp is not None:
                for k in ('misfit_tt', 'tt_n_miss', 'mass_sigma', 'moi_sigma', 'sks_pp_pred',
                          'h_crust', 'rho_crust', 'tt_miss_by_event'):
                    v = comp.get(k)
                    out[f'{k}_{tag}'] = float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v
        with open(os.path.join(OUTDIR, f"case_{c['id']:03d}.json"), 'w') as f:
            json.dump(out, f, default=str)
        print('  ->', {k: out.get(k) for k in ('misfit_tt_S', 'misfit_tt_K', 'tt_n_miss_S', 'tt_n_miss_K')}, flush=True)

def merge():
    R = sorted([json.load(open(f)) for f in glob.glob(os.path.join(OUTDIR, 'case_*.json'))],
               key=lambda r: r['sample'])
    f = lambda v, fmt: (fmt % v) if isinstance(v, (int, float)) else '--'
    print(f"{'smp':>4} {'ch':>3} {'Mg#':>6} | {'tt S':>7} {'tt K':>7} {'diff':>7} | {'miss S':>6} {'miss K':>6} | "
          f"{'mass_s':>6} {'moi_s':>5} {'h':>5} | {'SKS S':>6} {'SKS K':>6}")
    for r in R:
        a, b = r.get('misfit_tt_S'), r.get('misfit_tt_K')
        d = b - a if isinstance(a, float) and isinstance(b, float) else None
        print(f"{r['sample']:>4} {r['chain']:3d} {r['Mg#']:6.3f} | {f(a,'%7.2f'):>7} {f(b,'%7.2f'):>7} {f(d,'%+7.2f'):>7} | "
              f"{f(r.get('tt_n_miss_S'),'%6.0f'):>6} {f(r.get('tt_n_miss_K'),'%6.0f'):>6} | "
              f"{f(r.get('mass_sigma_K'),'%6.2f'):>6} {f(r.get('moi_sigma_K'),'%5.2f'):>5} {f(r.get('h_crust_K'),'%5.1f'):>5} | "
              f"{f(r.get('sks_pp_pred_S'),'%6.1f'):>6} {f(r.get('sks_pp_pred_K'),'%6.1f'):>6}")
    for tag, name in (('S', 'stretched Samuel crust'), ('K', 'stretched Khan 3-layer crust')):
        H = [r[f'misfit_tt_{tag}'] for r in R if r['group'] == 'heavy' and isinstance(r.get(f'misfit_tt_{tag}'), float)]
        L = [r[f'misfit_tt_{tag}'] for r in R if r['group'] == 'light' and isinstance(r.get(f'misfit_tt_{tag}'), float)]
        if H and L:
            print(f"light - heavy travel-time gap, {name}: {np.mean(L) - np.mean(H):+.2f}")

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
