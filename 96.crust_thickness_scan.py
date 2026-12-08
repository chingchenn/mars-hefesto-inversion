#!/usr/bin/env python
"""
96. Crust thickness scan (M, 12/7).

99 showed that the travel-time misfit jumps by 5-10 when the crust search moves
the crust from ~53-59 km to the 48 km lower bound, and barely moves when only
the core changes. Question: how sensitive are the travel times to the crustal
thickness alone, and which thickness do they prefer?

Method: the same a86 samples as 99 (heavy H0-H3 at dws = 0, light L0-L1).
The Wieczorek crust search is replaced by a fixed crust: thickness H_KM (scan)
and the sample's own rho_c from its unmodified forward (rho_c fixed, so mass
and MoI change with h; read them as side information only). Crust velocities
are the same stretched Samuel profile as in _a84.py. Everything else as a86.

Run on beno3 (repo root):
  for i in $(seq 0 11); do CASE_SEL=$i NPROC=12 nohup python 96.crust_thickness_scan.py > 96_$i.log 2>&1 & done
  MERGE=1 python 96.crust_thickness_scan.py
Env: H_LIST (km, comma list), RHO_C (fixed crust density for all; default: from 99_out)
Needs 99_out/ (rho_c of each sample at dws = 0).
"""
import os, sys, json, glob, importlib.util
import numpy as np

HERE   = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, '96_out')
H_LIST = [float(x) for x in os.environ.get('H_LIST', '36,40,44,48,52,56,60,64').split(',')]
M_OBS  = 6.4171e23

def _load99():
    spec = importlib.util.spec_from_file_location('t99', os.path.join(HERE, '99.core_compensation_test.py'))
    t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
    return t

def build_cases():
    t99 = _load99()
    base = [c for c in t99.build_cases() if c['dws'] == 0.0]
    rho99 = {}
    for f in glob.glob(os.path.join(HERE, '99_out', 'case_*.json')):
        r = json.load(open(f))
        if r['dws'] == 0.0 and isinstance(r.get('rho_crust'), float):
            rho99[r['sample']] = r['rho_crust']
    cases = []
    for b in base:
        rc = float(os.environ['RHO_C']) if 'RHO_C' in os.environ else rho99.get(b['sample'], 2900.0)
        for h in H_LIST:
            cases.append(dict(sample=b['sample'], group=b['group'], chain=b['chain'],
                              step=b['step'], h=h, rho_c=rc, params=b['params']))
    for k, c in enumerate(cases):
        c['id'] = k
    return cases

def run(cases, sel, nproc):
    os.makedirs(OUTDIR, exist_ok=True)
    todo = [c for c in cases if c['id'] % nproc == sel
            and not os.path.exists(os.path.join(OUTDIR, f"case_{c['id']:03d}.json"))]
    print(f'CASE_SEL {sel}/{nproc}: {len(todo)} to run', flush=True)
    if not todo:
        return
    m = _load99().load_model()
    for c in todo:
        fixed = dict(rho_c=c['rho_c'], h=c['h'])
        # replace the Wieczorek search by a fixed crust (thickness and density)
        m.crust_search = (lambda z_man, rho_man, crust, M_cur, I_cur, _f=fixed:
                          dict(rho_c=_f['rho_c'], h=_f['h'], rho_m=float(rho_man[0]), bound=0))
        rd = os.path.join(m.MCMC_DIR, 't96', f"case_{c['id']:03d}")
        os.makedirs(rd, exist_ok=True)
        print(f"\n== case {c['id']} {c['sample']} h={c['h']:.0f} rho_c={c['rho_c']:.0f}", flush=True)
        tot, _, comp, _, _ = m.forward(c['params'], rd, f"t96_{c['id']:03d}", m._samuel_cache)
        out = {k: c[k] for k in ('id', 'sample', 'group', 'chain', 'h', 'rho_c')}
        out['Mg#'] = c['params']['Mg#']; out['total'] = tot
        if comp is not None:
            for k in ('misfit_tt', 'tt_n_miss', 'mass_sigma', 'moi_sigma', 'M_pred',
                      'sks_pp_pred', 'h_crust', 'rho_crust', 'tt_miss_by_event'):
                v = comp.get(k)
                out[k] = float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v
        with open(os.path.join(OUTDIR, f"case_{c['id']:03d}.json"), 'w') as f:
            json.dump(out, f, default=str)
        print('  ->', {k: out.get(k) for k in ('misfit_tt', 'tt_n_miss', 'h_crust')}, flush=True)

def merge():
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUTDIR, 'case_*.json')))]
    if not R:
        raise SystemExit('no results in 96_out/')
    samples = sorted({r['sample'] for r in R})
    hs = sorted({r['h'] for r in R})
    for key, fmt in (('misfit_tt', '%6.2f'), ('tt_n_miss', '%6.0f'),
                     ('mass_sigma', '%6.2f'), ('moi_sigma', '%6.2f'), ('sks_pp_pred', '%6.1f')):
        print(f"\n{key}  (rows: sample [Mg#, rho_c]; columns: crust thickness km)")
        print(f"{'':>18}" + ''.join(f'{h:7.0f}' for h in hs))
        for s in samples:
            rs = {r['h']: r for r in R if r['sample'] == s}
            any_r = next(iter(rs.values()))
            row = f"{s:>4} [{any_r['Mg#']:.3f},{any_r['rho_c']:5.0f}]"
            for h in hs:
                v = rs.get(h, {}).get(key)
                row += ('%7s' % (fmt.strip() % v)) if isinstance(v, (int, float)) else f"{'--':>7}"
            print(row)
    print('\nh_crust check (should equal the column):',
          sorted({round(r['h_crust'], 1) for r in R if isinstance(r.get('h_crust'), float)}))

if __name__ == '__main__':
    if os.environ.get('MERGE'):
        merge()
    else:
        cases = build_cases()
        sel, nproc = int(os.environ.get('CASE_SEL', 0)), int(os.environ.get('NPROC', 1))
        if sel == 0:
            for c in cases:
                print(c['id'], c['sample'], c['chain'], c['h'], round(c['rho_c']))
        run(cases, sel, nproc)
