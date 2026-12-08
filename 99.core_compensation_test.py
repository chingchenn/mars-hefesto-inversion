#!/usr/bin/env python
"""
99. Core compensation test (M, 12/7).

Question: in a86 the planet is ~0.5% too heavy, and the mass misfit tracks the
mantle (Mg#), not the core. Can the core absorb the excess mass without hurting
the travel times and SKS?

Method: pick a86 posterior samples
  heavy : mass too heavy, best travel-time fit (the "travel-time" group)
  light : high Mg#, good mass fit (the "mass" group, reference only)
For each heavy sample, raise w_S by DWS (core gets lighter) and rerun the same
forward model as a86 (_a84.py, wieczorek crust, T_freeze 900, Hd, Fe-S-C,
SKS hard + sigma 30). Every other parameter is unchanged.

Run on beno3 (repo root), in parallel:
  for i in $(seq 0 11); do CASE_SEL=$i NPROC=12 nohup python 99.core_compensation_test.py > 99_$i.log 2>&1 & done
  MERGE=1 python 99.core_compensation_test.py
Env: RUN (a86), N_HEAVY (4), N_LIGHT (2), DWS (comma list), BURN (0.5)
Output: 99_out/case_XXX.json (one per forward), MERGE prints a table.
"""
import os, sys, json, glob, importlib.util
import numpy as np

RUN     = os.environ.get('RUN', 'a86')
COMP    = 'YM20'
PREFIX  = f'chain_{RUN}_{COMP}'
N_HEAVY = int(os.environ.get('N_HEAVY', 4))
N_LIGHT = int(os.environ.get('N_LIGHT', 2))
DWS     = [float(x) for x in os.environ.get('DWS', '0,0.02,0.04,0.06,0.08,0.10').split(',')]
BURN    = float(os.environ.get('BURN', 0.5))
OUTDIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), '99_out')
M_OBS   = 6.4171e23
HERE    = os.path.dirname(os.path.abspath(__file__))

def mcmc_dir():
    sys.path.insert(0, HERE)
    import mars_config as mc
    return mc.MCMC_DIR

def build_cases():
    """Deterministic list of (case dict); same on every process."""
    rows = []
    for f in sorted(glob.glob(os.path.join(mcmc_dir(), PREFIX + '_*', 'chain.jsonl'))):
        ch = int(f.split(os.sep)[-2][-2:])
        recs = [json.loads(l) for l in open(f) if l.strip()]
        for r in recs[int(len(recs)*BURN):]:
            rows.append((ch, r))
    if not rows:
        raise SystemExit(f'no chains for {PREFIX} in {mcmc_dir()}')
    def pick(cand, key, n):
        out, used = [], set()
        for ch, r in sorted(cand, key=key):
            if ch in used:
                continue
            out.append((ch, r)); used.add(ch)
            if len(out) == n:
                break
        return out
    heavy = pick([(c, r) for c, r in rows if r['M_pred'] > M_OBS and r['mass_sigma'] > 2],
                 lambda x: x[1]['misfit_tt'], N_HEAVY)
    light = pick([(c, r) for c, r in rows if r['params']['Mg#'] > 0.81],
                 lambda x: x[1]['mass_sigma'], N_LIGHT)
    cases = []
    for j, (ch, r) in enumerate(heavy):
        for d in DWS:
            p = dict(r['params']); p['w_S'] = min(p['w_S'] + d, 0.36)
            cases.append(dict(group='heavy', sample=f'H{j}', chain=ch, step=r.get('step'),
                              dws=d, params=p))
    for j, (ch, r) in enumerate(light):
        cases.append(dict(group='light', sample=f'L{j}', chain=ch, step=r.get('step'),
                          dws=0.0, params=dict(r['params'])))
    for k, c in enumerate(cases):
        c['id'] = k
    return cases

def load_model():
    # the main program parses --comp/--light/--wc_max from sys.argv at import
    sys.argv = [sys.argv[0], '--comp', COMP, '--light', 'C', '--wc_max', '0.067']
    sys.path.insert(0, HERE)
    spec = importlib.util.spec_from_file_location('m84', os.path.join(HERE, '26fall_main_mcmc_a84.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    # same settings as run_a86.sh (mirrors the __main__ block of _a84.py)
    m.NO_GRAV, m.LIQ_EOS, m.PRIOR_ONLY = False, 'hd', False
    m.CRUST_MODE, m.W_ANCHOR, m.T_FREEZE = 'wieczorek', 39.0, 900.0
    m.MARS_MASS_SIGMA = m.MARS_MASS_OBS*2.7e-3
    m.MOI_SIGMA = 6.4e-4
    m.SKS_EXIST = True
    m.SAMUEL_DATA['S1000a']['SKS-PP'] = (339.3, 30.0)
    m.CORE_EOS_ROUTE = 'B'
    m.CF.configure(route='B', verbose=False)
    m.CX.configure(m._LIGHT)
    return m

def run(cases, sel, nproc):
    os.makedirs(OUTDIR, exist_ok=True)
    mine = [c for c in cases if c['id'] % nproc == sel]
    todo = [c for c in mine if not os.path.exists(os.path.join(OUTDIR, f"case_{c['id']:03d}.json"))]
    print(f'CASE_SEL {sel}/{nproc}: {len(mine)} cases, {len(todo)} to run', flush=True)
    if not todo:
        return
    m = load_model()
    for c in todo:
        rd = os.path.join(m.MCMC_DIR, 't99', f"case_{c['id']:03d}")
        os.makedirs(rd, exist_ok=True)
        print(f"\n== case {c['id']} {c['sample']} chain {c['chain']} dws={c['dws']:.2f} "
              f"w_S={c['params']['w_S']:.4f}", flush=True)
        tot, _, comp, _, _ = m.forward(c['params'], rd, f"t99_{c['id']:03d}", m._samuel_cache)
        out = {k: c[k] for k in ('id', 'group', 'sample', 'chain', 'step', 'dws')}
        out['w_S'] = c['params']['w_S']; out['Mg#'] = c['params']['Mg#']
        out['R_cmb'] = c['params']['R_cmb']; out['w_C'] = c['params']['w_C']
        out['total'] = tot
        if comp is not None:
            for k in ('misfit_tt', 'mass_sigma', 'moi_sigma', 'M_pred', 'sks_pp_pred',
                      'sks_present', 'tt_n_miss', 'rho_core_mean', 'Vp_core_cmb',
                      'h_liquid_km', 'rho_crust', 'h_crust', 'crust_bound', 'rho_m_moho'):
                v = comp.get(k)
                out[k] = float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v
        with open(os.path.join(OUTDIR, f"case_{c['id']:03d}.json"), 'w') as f:
            json.dump(out, f)
        print('  ->', {k: out.get(k) for k in ('total', 'misfit_tt', 'mass_sigma', 'sks_pp_pred')}, flush=True)

def merge():
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUTDIR, 'case_*.json')))]
    if not R:
        raise SystemExit('no results in 99_out/')
    f = lambda v, fmt: (fmt % v) if isinstance(v, (int, float)) else str(v)
    print(f"{'case':>4} {'smp':>4} {'ch':>3} {'dws':>5} {'w_S':>6} {'Mg#':>6} {'R_cmb':>6} "
          f"{'total':>7} {'tt':>6} {'miss':>4} {'mass_s':>6} {'dM%':>6} {'moi_s':>5} "
          f"{'SKS-PP':>6} {'rho_c':>5} {'Vp_c':>5} {'h_liq':>5} {'crust':>10}")
    for r in sorted(R, key=lambda r: (r['sample'], r['dws'])):
        dm = (r['M_pred']/M_OBS - 1)*100 if isinstance(r.get('M_pred'), float) else None
        print(f"{r['id']:4d} {r['sample']:>4} {r['chain']:3d} {r['dws']:5.2f} {r['w_S']:6.3f} "
              f"{r['Mg#']:6.3f} {r['R_cmb']:6.0f} {f(r.get('total'),'%7.2f'):>7} "
              f"{f(r.get('misfit_tt'),'%6.2f'):>6} {f(r.get('tt_n_miss'),'%4.0f'):>4} "
              f"{f(r.get('mass_sigma'),'%6.2f'):>6} {f(dm,'%6.2f'):>6} {f(r.get('moi_sigma'),'%5.2f'):>5} "
              f"{f(r.get('sks_pp_pred'),'%6.1f'):>6} {f(r.get('rho_core_mean'),'%5.2f'):>5} "
              f"{f(r.get('Vp_core_cmb'),'%5.2f'):>5} {f(r.get('h_liquid_km'),'%5.0f'):>5} "
              f"{f(r.get('rho_crust'),'%4.0f'):>4}/{f(r.get('h_crust'),'%4.1f'):>4}")

if __name__ == '__main__':
    if os.environ.get('MERGE'):
        merge()
    else:
        cases = build_cases()
        sel, nproc = int(os.environ.get('CASE_SEL', 0)), int(os.environ.get('NPROC', 1))
        if sel == 0:
            for c in cases:
                print(c['id'], c['sample'], c['chain'], c['step'], c['dws'], round(c['params']['w_S'], 4))
        run(cases, sel, nproc)
