#!/usr/bin/env python
"""
163. Per-model event relocation test (M, 12/13).

162 rejected the "crust too fast" hypothesis: with the Khan 2023 crust every sample fits
worse and the low-Mg# (heavy) samples keep their travel-time advantage. All other studies
(Khan 2023 SM Table S1; Samuel 2023 / Drilleau 2026 Table 1) invert the epicentral distance
and source depth of every marsquake together with the structure; only the impacts S1000a and
S1094b are fixed. We keep the Samuel 2023 locations fixed, so shallow-structure errors can
only be absorbed by the mantle (Mg#, T).

Test: reload the 12 TauP models that 162 left in TAUP_WORK_DIR (t162_XXX_S.npz, t162_XXX_K.npz:
6 a86 samples x Samuel/Khan crust) and, for each marsquake, find the location that minimises
its event term (same definition as compute_misfit in _a84.py: mean over its phases of
min(|obs - pred|/sigma, RES_CAP), missing phase = MISS_PENALTY). Each event is relocated
independently, so the relocated total is the sum of the per-event minima.
  coarse grid: delta0 +- DDELTA (step DSTEP), depth ZMIN-ZMAX (step ZSTEP)
  refinement : best +- DSTEP (step DSTEP/4), best +- ZSTEP (step 1 km)
Three totals per model: fixed (Samuel location), depth only (delta fixed), delta and depth.
If the light - heavy gap disappears after relocation, the low-Mg# preference comes from the
fixed locations; if it stays, look elsewhere (anelasticity).

Run on beno3 (repo root), after 162 (needs its TauP files and 162_out):
  for i in $(seq 0 11); do CASE_SEL=$i NPROC=12 nohup python 163.event_relocation_test.py > 163_$i.log 2>&1 & done
  MERGE=1 python 163.event_relocation_test.py
Options: PRIOR (0; 1 = penalise with Drilleau 2024 location sigmas, output 163_out_prior), DDELTA (10), DSTEP (1), ZMIN (5), ZMAX (100), ZSTEP (5), FIXED (S1000a,S1094b)
MERGE options: EXCLUDE=ev1,ev2 (drop events from the totals), GAIN=1 (per-event gain fixed - d+z)
"""
import os, sys, json, glob, time, importlib.util
import numpy as np

HERE   = os.path.dirname(os.path.abspath(__file__))
IN162  = os.path.join(HERE, '162_out')
# PRIOR=1: penalise the relocation with the location uncertainties of Drilleau et al. 2024 GRL SM
# Table S7.1 (1D column; the same sigma_delta, sigma_depth that went into sigma_loc of the data, 83/86):
#   objective = event term + |delta - delta0|/sigma_delta + |depth - depth0|/sigma_depth   (L1, like the misfit)
# The reported terms are the travel-time event terms at the penalised optimum (penalty stored apart).
PRIOR  = os.environ.get('PRIOR', '0') == '1'
OUTDIR = os.path.join(HERE, '163_out_prior' if PRIOR else '163_out')
LOC_SIG = {   # event: (sigma_delta [deg], sigma_depth [km]); Drilleau 2024 SM Table S7.1 (copied from 83)
 'S0154a': (2.2, 24.1), 'S0173a': (1.5, 13.0), 'S0185a': (1.6, 9.6), 'S0235b': (1.5, 9.9),
 'S0325a': (2.0, 9.2), 'S0407a': (1.6, 10.1), 'S0409d': (2.2, 7.2), 'S0474a': (2.5, 18.7),
 'S0484b': (1.4, 15.6), 'S0784a': (1.9, 8.4), 'S0802a': (2.3, 8.9), 'S0809a': (2.8, 10.0),
 'S0820a': (2.3, 8.1), 'S0861a': (3.0, 28.4), 'S0864a': (3.2, 15.5), 'S0916d': (1.4, 20.0),
 'S0918a': (2.2, 26.2), 'S0976a': (2.6, 29.5), 'S1012d': (1.9, 5.4), 'S1015f': (2.1, 8.8),
 'S1022a': (2.2, 6.0), 'S1039b': (2.8, 13.1), 'S1048d': (1.7, 12.1), 'S1102a': (2.9, 23.1),
 'S1133c': (2.1, 4.5), 'S1153a': (2.7, 42.4), 'S1157a': (2.1, 7.7), 'S1197a': (2.0, 10.3),
 'S1222a': (2.4, 25.0)}
DDELTA = float(os.environ.get('DDELTA', 10))
DSTEP  = float(os.environ.get('DSTEP', 1))
ZMIN   = float(os.environ.get('ZMIN', 5))
ZMAX   = float(os.environ.get('ZMAX', 100))
ZSTEP  = float(os.environ.get('ZSTEP', 5))
FIXED  = os.environ.get('FIXED', 'S1000a,S1094b').split(',')

STD = ['P', 'S', 'pP', 'sP', 'PP', 'PPP', 'SS', 'SSS', 'sS', 'ScS', 'SKS']
PAIRS = {'S-P': ('S', 'P'), 'pP-P': ('pP', 'P'), 'sP-P': ('sP', 'P'), 'PP-P': ('PP', 'P'),
         'PPP-P': ('PPP', 'P'), 'sS-S': ('sS', 'S'), 'SS-S': ('SS', 'S'), 'SSS-S': ('SSS', 'S'),
         'ScS-S': ('ScS', 'S'), 'SS-PP': ('SS', 'PP'), 'SKS-PP': ('SKS', 'PP'),
         'PP-PbdiffPcP': ('PP', 'Pdiff')}

def load_main():
    spec = importlib.util.spec_from_file_location('t99', os.path.join(HERE, '99.core_compensation_test.py'))
    t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
    return t.load_model()

def event_term(tm, m, ev, obs, delta, depth):
    """Event term exactly as compute_misfit; None if TauP fails."""
    try:
        arr = tm.get_travel_times(source_depth_in_km=depth, distance_in_degree=delta,
                                  phase_list=STD + (['Pdiff'] if ev == 'S1000a' else []))
    except Exception:
        return None
    t = {}
    for a in arr:
        t.setdefault(a.name, a.time)
    s, n = 0.0, 0
    for p, ov in obs.items():
        if p in ('delta', 'depth') or not isinstance(ov, tuple):
            continue
        a, b = PAIRS[p]
        if a not in t or b not in t:
            s += m.MISS_PENALTY; n += 1; continue
        obs_t, sig = ov
        if sig <= 0 or not np.isfinite(obs_t):
            continue
        r = abs(obs_t - (t[a] - t[b]))/sig
        s += min(r, m.RES_CAP) if np.isfinite(r) else m.MISS_PENALTY; n += 1
    return s/n if n else None

def relocate(tm, m, ev, obs):
    d0, z0 = obs['delta'], obs.get('depth', 10.0)
    res = {'delta0': d0, 'depth0': z0, 'term0': event_term(tm, m, ev, obs, d0, z0)}
    if ev in FIXED:
        res.update(term_z=res['term0'], z_best_z=z0, term_dz=res['term0'], d_best=d0, z_best=z0)
        return res
    sd, sz = LOC_SIG.get(ev, (np.inf, np.inf))
    def obj(v, d, z):        # what is minimised; equals v unless PRIOR
        return v + (abs(d - d0)/sd + abs(z - z0)/sz if PRIOR else 0.0)
    deltas = d0 + np.arange(-DDELTA, DDELTA + 1e-9, DSTEP)
    deltas = deltas[(deltas > 0.5) & (deltas < 179.5)]
    depths = np.arange(ZMIN, ZMAX + 1e-9, ZSTEP)
    best, best_z = (np.inf, np.inf, d0, z0), (np.inf, np.inf, z0)     # (objective, term, ...)
    for z in depths:                          # depth outer: TauP caches the depth-corrected model
        for d in deltas:
            v = event_term(tm, m, ev, obs, d, z)
            if v is None:
                continue
            o = obj(v, d, z)
            if o < best[0]:
                best = (o, v, d, z)
            if abs(d - d0) < 1e-6 and o < best_z[0]:
                best_z = (o, v, z)
    # refine both optima
    _, _, db, zb = best
    for z in np.arange(max(1.0, zb - ZSTEP), zb + ZSTEP + 1e-9, 1.0):
        for d in np.arange(db - DSTEP, db + DSTEP + 1e-9, DSTEP/4):
            v = event_term(tm, m, ev, obs, d, z)
            if v is not None and obj(v, d, z) < best[0]:
                best = (obj(v, d, z), v, d, z)
    for z in np.arange(max(1.0, best_z[2] - ZSTEP), best_z[2] + ZSTEP + 1e-9, 1.0):
        v = event_term(tm, m, ev, obs, d0, z)
        if v is not None and obj(v, d0, z) < best_z[0]:
            best_z = (obj(v, d0, z), v, z)
    # never worse than the original location (objective there = term0)
    if res['term0'] is not None:
        if res['term0'] < best[0]:
            best = (res['term0'], res['term0'], d0, z0)
        if res['term0'] < best_z[0]:
            best_z = (res['term0'], res['term0'], z0)
    res.update(term_z=float(best_z[1]), z_best_z=float(best_z[2]),
               term_dz=float(best[1]), d_best=float(best[2]), z_best=float(best[3]),
               pen_z=float(best_z[0] - best_z[1]), pen_dz=float(best[0] - best[1]))
    return res

def jobs():
    J = []
    for f in sorted(glob.glob(os.path.join(IN162, 'case_*.json'))):
        c = json.load(open(f))
        for tag in ('S', 'K'):
            J.append(dict(c, tag=tag, tt162=c.get(f'misfit_tt_{tag}')))
    return J

def run(sel, nproc):
    from obspy.taup import TauPyModel
    os.makedirs(OUTDIR, exist_ok=True)
    J = jobs()
    if not J:
        sys.exit(f'no 162 results in {IN162}')
    todo = [j for k, j in enumerate(J) if k % nproc == sel
            and not os.path.exists(os.path.join(OUTDIR, f"case_{j['id']:03d}_{j['tag']}.json"))]
    print(f'CASE_SEL {sel}/{nproc}: {len(todo)} to run', flush=True)
    if not todo:
        return
    m = load_main()
    for j in todo:
        npz = os.path.join(m.TAUP_WORK_DIR, f"t162_{j['id']:03d}_{j['tag']}.npz")
        if not os.path.exists(npz):
            print(f'  missing {npz}, skip', flush=True); continue
        tm = TauPyModel(model=npz)
        print(f"\n== case {j['id']} {j['sample']} ch{j['chain']} crust {j['tag']} (162 tt {j['tt162']})", flush=True)
        ev_out, t0 = {}, time.time()
        for ev, obs in m.SAMUEL_DATA.items():
            t1 = time.time()
            r = relocate(tm, m, ev, obs)
            ev_out[ev] = r
            print(f"  {ev}: {r['term0']} -> z only {r['term_z']:.3f} (z {r['z_best_z']:.0f}) | "
                  f"d,z {r['term_dz']:.3f} (d {r['d_best']:.2f} vs {r['delta0']:.1f}, z {r['z_best']:.0f} vs {r['depth0']:.1f})"
                  f"  [{time.time()-t1:.0f} s]", flush=True)
        out = {k: j[k] for k in ('id', 'sample', 'group', 'chain', 'Mg#', 'tag', 'tt162')}
        ok = [r for r in ev_out.values() if r['term0'] is not None]
        out['n_fail'] = len(ev_out) - len(ok)
        out['tt_fixed'] = sum(r['term0'] for r in ok)
        out['tt_z'] = sum(r['term_z'] for r in ok)
        out['tt_dz'] = sum(r['term_dz'] for r in ok)
        out['pen_dz'] = sum(r.get('pen_dz', 0.0) for r in ok)
        out['prior'] = PRIOR
        out['events'] = ev_out
        out['minutes'] = (time.time() - t0)/60
        with open(os.path.join(OUTDIR, f"case_{j['id']:03d}_{j['tag']}.json"), 'w') as f:
            json.dump(out, f, default=float)
        print(f"  -> fixed {out['tt_fixed']:.2f}  depth only {out['tt_z']:.2f}  delta+depth {out['tt_dz']:.2f}"
              f"  ({out['minutes']:.0f} min)", flush=True)

def merge():
    R = [json.load(open(f)) for f in glob.glob(os.path.join(OUTDIR, 'case_*.json'))]
    R.sort(key=lambda r: (r['tag'], r['sample']))
    # EXCLUDE=S0976a,S1102a,S1153a: drop these events from all three totals (from the saved per-event terms)
    excl = [e for e in os.environ.get('EXCLUDE', '').split(',') if e]
    if excl:
        print(f'excluding {excl} from all totals')
        for r in R:
            ok = {e: v for e, v in r['events'].items() if v['term0'] is not None and e not in excl}
            r['tt_fixed'] = sum(v['term0'] for v in ok.values())
            r['tt_z'] = sum(v['term_z'] for v in ok.values())
            r['tt_dz'] = sum(v['term_dz'] for v in ok.values())
            r['tt162'] = float('nan')
    # per-event change of the relocated term (fixed - d+z), group means, to see where the gain comes from
    if os.environ.get('GAIN'):
        evs = sorted({e for r in R for e in r['events']})
        print(f"{'event':>8} | " + ' '.join(f'{t}-{g[0]}'.rjust(7) for t in ('S', 'K') for g in ('heavy', 'light')))
        for ev in evs:
            cells = []
            for tag in ('S', 'K'):
                for g in ('heavy', 'light'):
                    E = [r['events'][ev] for r in R if r['tag'] == tag and r['group'] == g and ev in r['events']
                         and r['events'][ev]['term0'] is not None]
                    cells.append(f"{np.mean([e['term0'] - e['term_dz'] for e in E]):7.2f}" if E else ' ' * 7)
            print(f'{ev:>8} | ' + ' '.join(cells))
        print()
    print(f"{'crust':>5} {'smp':>4} {'ch':>3} {'Mg#':>6} | {'162':>6} {'fixed':>6} {'z only':>6} {'d+z':>6} | {'fail':>4}")
    for r in R:
        t162 = r['tt162'] if isinstance(r['tt162'], (int, float)) else float('nan')
        print(f"{r['tag']:>5} {r['sample']:>4} {r['chain']:3d} {r['Mg#']:6.3f} | {t162:6.2f} {r['tt_fixed']:6.2f} "
              f"{r['tt_z']:6.2f} {r['tt_dz']:6.2f} | {r['n_fail']:4d}")
    print('\nlight - heavy travel-time gap (mean):')
    for tag in ('S', 'K'):
        line = f'  crust {tag}:'
        for key, name in (('tt_fixed', 'fixed'), ('tt_z', 'depth only'), ('tt_dz', 'delta+depth')):
            H = [r[key] for r in R if r['tag'] == tag and r['group'] == 'heavy']
            L = [r[key] for r in R if r['tag'] == tag and r['group'] == 'light']
            if H and L:
                line += f'  {name} {np.mean(L) - np.mean(H):+6.2f}'
        print(line)
    print('\nrelocation per event (median over samples of the same group): best delta - delta0, best depth')
    evs = sorted({e for r in R for e in r['events']})
    print(f"{'event':>8} {'d0':>6} {'z0':>5} | " + ' | '.join(f'{t}-{g[0]} dd    z ' for t in ('S', 'K') for g in ('heavy', 'light')))
    for ev in evs:
        if ev in FIXED:
            continue
        cells = []
        for tag in ('S', 'K'):
            for g in ('heavy', 'light'):
                E = [r['events'][ev] for r in R if r['tag'] == tag and r['group'] == g and ev in r['events']]
                if E:
                    cells.append(f"{np.median([e['d_best'] - e['delta0'] for e in E]):+5.1f} {np.median([e['z_best'] for e in E]):4.0f}")
                else:
                    cells.append(' ' * 10)
        e0 = next(r['events'][ev] for r in R if ev in r['events'])
        print(f"{ev:>8} {e0['delta0']:6.1f} {e0['depth0']:5.1f} | " + ' | '.join(cells))

if __name__ == '__main__':
    if os.environ.get('MERGE'):
        merge()
    else:
        run(int(os.environ.get('CASE_SEL', 0)), int(os.environ.get('NPROC', 1)))
