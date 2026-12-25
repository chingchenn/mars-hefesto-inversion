"""
175: posterior predictive check of the S0976a SKS-PP (not in the a88 likelihood).

The a88 likelihood uses only S1000a (SKS-PP 339.3 s, Irving 2023 Table 1). S0976a has
SKS-PP 303.9 +- 7.1 s (Irving 2023 Table 1, mean +- SD of five methods, picks 297.4-311.0 s),
but its location is not fixed (Delta 145.0 +- 3.5 deg in Irving SM Table S1; 143.6 deg in the
data table of this inversion) and Khan 2023 SM chose not to pick it. So it is used here only as
an independent check.

For N_DRAW posterior samples this rebuilds the profile with the a87 forward model (same options
as run_a88.sh) and computes with TauP:
  S0976a SKS-PP and SS-PP at Delta = 143.6 and 143.6 -+ 3.5 deg (source depth from the data table)
  S1000a SKS-PP (should equal the stored sks_pp_pred: a check that the rebuild is the same model)

Runs on beno3 (needs nGibbs and the chains).
  compute, split in jobs:  JOB=0 NJOB=4 PREFIX=chain_a88_EH45 python 175.sks_s0976a_ppc.py
  plot after all jobs:     PLOT=1 PREFIX=chain_a88_EH45 python 175.sks_s0976a_ppc.py
Output: 175_sks_s0976a_<PREFIX>_job<J>.jsonl, figure 175_sks_s0976a_<PREFIX>.png
"""
import os, sys, glob, json
import numpy as np

PREFIX      = os.environ.get('PREFIX', 'chain_a88_EH45')
N_DRAW      = int(os.environ.get('N_DRAW', 200))
JOB         = int(os.environ.get('JOB', 0))
NJOB        = int(os.environ.get('NJOB', 1))
PLOT        = os.environ.get('PLOT', '0') == '1'
BURNIN_FRAC = float(os.environ.get('BURNIN_FRAC', 1/3))
SEED        = 175
HERE        = os.path.dirname(os.path.abspath(__file__))
OUT         = os.path.join(HERE, f'175_sks_s0976a_{PREFIX}')

OBS_976, SD_976 = 303.9, 7.1          # Irving 2023 Table 1, S0976a mean +- SD
PICKS_976 = [311.0, 298.3, 310.0, 309.0, 297.4]   # methods A-E (C marked not confident)
OBS_1000 = 339.3
DELTAS = {'lo': 143.6 - 3.5, 'mid': 143.6, 'hi': 143.6 + 3.5}


def state_of(x):
    H  = x['params']['BML_thickness']
    hs = x.get('h_solid_km') or 0.0
    hl = x.get('h_liquid_km') or 0.0
    if H < 1:               return 'none'
    if hs >= 1 and hl >= 1: return 'layered'
    if hl >= 1:             return 'molten'
    if hs >= 1:             return 'solid'
    return 'none'


def load_draws():
    import mars_config as cfg
    R = []
    for d in sorted(glob.glob(os.path.join(cfg.MCMC_DIR, f'{PREFIX}_[0-9][0-9]'))):
        with open(os.path.join(d, 'chain.jsonl')) as fh:
            r = [json.loads(l) for l in fh if l.strip()]
        for i, x in enumerate(r[int(len(r)*BURNIN_FRAC):]):
            if x.get('h_liquid_km') is not None:
                x['_id'] = f'{os.path.basename(d)}_{i}'
                R.append(x)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(R), size=min(N_DRAW, len(R)), replace=False)
    return [R[i] for i in sorted(idx)], len(R)


def compute():
    draws, n_all = load_draws()
    mine = draws[JOB::NJOB]
    print(f'{PREFIX}: {n_all} post-burn-in records, {len(draws)} drawn, job {JOB}/{NJOB}: {len(mine)}')

    # import the a87 forward model with the run_a88.sh options (some are read from argv at import)
    sys.argv = ['x', '--comp', 'EH45', '--light', 'CH', '--wc_max', '0.067', '--wh_max', '0.018']
    import importlib.util
    spec = importlib.util.spec_from_file_location('m87', os.path.join(HERE, '26fall_main_mcmc_a87.py'))
    M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    M.LIQ_EOS, M.CRUST_MODE, M.W_ANCHOR, M.T_FREEZE = 'hd', 'wieczorek', 39.0, 900.0
    M.DEPTH_SCALE, M.CORE_EOS_ROUTE = True, 'L'
    M.CF.configure(route='L', verbose=False)
    M.CH.configure()
    M.TAUP_WORK_DIR = os.path.join(M.TAUP_WORK_DIR, f'ppc175_job{JOB}')
    os.makedirs(M.TAUP_WORK_DIR, exist_ok=True)

    ev976, ev1000 = M.SAMUEL_DATA['S0976a'], M.SAMUEL_DATA['S1000a']
    out = f'{OUT}_job{JOB}.jsonl'
    done = set()
    if os.path.exists(out):
        with open(out) as fh:
            done = {json.loads(l)['id'] for l in fh if l.strip()}
    print(f'  {len(done)} already in {out}')

    def first(arr, name):
        t = [a.time for a in arr if a.name == name]
        return min(t) if t else None

    for k, x in enumerate(mine):
        if x['_id'] in done:
            continue
        rec = {'id': x['_id'], 'state': state_of(x), 'R_cmb': x['params']['R_cmb'],
               'h_liquid_km': x.get('h_liquid_km'), 'sks1000_stored': x.get('sks_pp_pred'),
               'ok': False}
        try:
            prof = M.sc_build_profile(x['params'], M._samuel_cache, verbose=False)
            if prof is None:
                raise RuntimeError('profile failed')
            taup = M.build_taup(prof, f'ppc175_{JOB}', M._samuel_cache)
            h_cr = (prof.get('crust') or {}).get('h')
            z976  = M.src_depth(ev976.get('depth', 10.0), h_cr)
            z1000 = M.src_depth(ev1000.get('depth', 10.0), h_cr)
            for tag, dlt in DELTAS.items():
                a = taup.get_travel_times(source_depth_in_km=z976, distance_in_degree=dlt,
                                          phase_list=['PP', 'SS', 'SKS'])
                pp, ss, sks = first(a, 'PP'), first(a, 'SS'), first(a, 'SKS')
                rec[f'sks976_{tag}'] = None if (sks is None or pp is None) else sks - pp
                rec[f'sspp976_{tag}'] = None if (ss is None or pp is None) else ss - pp
                if pp is not None:      # every SKS branch, not only the earliest
                    rec[f'sks976_all_{tag}'] = sorted({round(t.time - pp, 2) for t in a if t.name == 'SKS'})
            a = taup.get_travel_times(source_depth_in_km=z1000, distance_in_degree=ev1000['delta'],
                                      phase_list=['PP', 'SKS'])
            pp, sks = first(a, 'PP'), first(a, 'SKS')
            rec['sks1000_new'] = None if (sks is None or pp is None) else sks - pp
            rec['ok'] = True
        except Exception as e:
            rec['err'] = str(e)[:200]
        with open(out, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(f'  [{k+1}/{len(mine)}] {rec["id"]} {rec["state"]:8s} ok={rec["ok"]} '
              f'SKS-PP976={rec.get("sks976_mid")} S1000a stored/new={rec["sks1000_stored"]}/{rec.get("sks1000_new")}',
              flush=True)


def plot():
    import matplotlib.pyplot as plt
    R = []
    for f in sorted(glob.glob(f'{OUT}_job*.jsonl')):
        with open(f) as fh:
            R += [json.loads(l) for l in fh if l.strip()]
    ok = [r for r in R if r['ok']]
    print(f'{len(R)} records, {len(ok)} ok')
    g = lambda k, rs=ok: np.array([np.nan if r.get(k) is None else r[k] for r in rs], float)

    # rebuild check
    d = g('sks1000_new') - g('sks1000_stored')
    print(f'rebuild check, S1000a SKS-PP new - stored: median {np.nanmedian(d):+.2f} s, '
          f'max |d| {np.nanmax(np.abs(d)):.2f} s, n {np.sum(np.isfinite(d))}')

    states = ['solid', 'layered', 'molten']
    cols = {'solid': 'tab:blue', 'layered': 'tab:purple', 'molten': 'tab:red', 'none': '0.5'}
    print('\nS0976a SKS-PP (s), Delta 143.6; residual = obs - pred in units of SD 7.1 s')
    for s in states + ['all']:
        rs = ok if s == 'all' else [r for r in ok if r['state'] == s]
        if not rs:
            continue
        v = g('sks976_mid', rs)
        fin = v[np.isfinite(v)]
        if not len(fin):
            print(f'  {s:8s} n {len(rs):3d}  no SKS'); continue
        print(f'  {s:8s} n {len(rs):3d}  SKS exists {len(fin)/len(rs):.2f}  '
              f'median {np.median(fin):.1f} [{np.percentile(fin,16):.1f}, {np.percentile(fin,84):.1f}]  '
              f'resid {(OBS_976-np.median(fin))/SD_976:+.2f} SD  '
              f'within 1 SD {np.mean(np.abs(fin-OBS_976) <= SD_976):.2f}')
    for tag in ('lo', 'hi'):
        dd = g(f'sks976_{tag}') - g('sks976_mid')
        print(f'  Delta {DELTAS[tag]:.1f}: shift vs 143.6 median {np.nanmedian(dd):+.1f} s')
    nb = np.array([len(r.get('sks976_all_mid') or []) for r in ok])
    print(f'  SKS branches at 143.6: {dict(zip(*np.unique(nb, return_counts=True)))}')
    late = [r['sks976_all_mid'][-1] for r in ok if r.get('sks976_all_mid')]
    if late:
        print(f'  latest SKS branch: median {np.median(late):.1f} s (earliest is used above)')
    print(f'  SS-PP at 143.6: median {np.nanmedian(g("sspp976_mid")):.1f} s (obs 854.4 in likelihood)')

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    bins = np.arange(260, 360, 3)
    for s in states:
        v = g('sks976_mid', [r for r in ok if r['state'] == s]); v = v[np.isfinite(v)]
        if len(v):
            ax[0].hist(v, bins=bins, histtype='step', lw=2, color=cols[s], label=f'{s} (n={len(v)})')
    ax[0].axvspan(OBS_976 - SD_976, OBS_976 + SD_976, color='0.8', zorder=0, label='Irving 2023 mean $\\pm$ SD')
    for t in PICKS_976:
        ax[0].axvline(t, color='k', lw=0.8, ls=':')
    ax[0].set_xlabel('S0976a SKS$-$PP (s), $\\Delta$ = 143.6$^\\circ$', fontsize=14)
    ax[0].set_ylabel('count', fontsize=14); ax[0].legend(fontsize=11)

    for s in states:
        rs = [r for r in ok if r['state'] == s]
        ax[1].scatter(g('R_cmb', rs), g('sks976_mid', rs), s=14, color=cols[s], label=s)
    ax[1].axhspan(OBS_976 - SD_976, OBS_976 + SD_976, color='0.8', zorder=0)
    ax[1].set_xlabel('$R_{cmb}$ (km)', fontsize=14); ax[1].set_ylabel('S0976a SKS$-$PP (s)', fontsize=14)

    for tag, ls in (('lo', '--'), ('mid', '-'), ('hi', ':')):
        v = g(f'sks976_{tag}'); v = v[np.isfinite(v)]
        ax[2].hist(v, bins=bins, histtype='step', lw=2, ls=ls, color='k',
                   label=f'$\\Delta$ = {DELTAS[tag]:.1f}$^\\circ$')
    ax[2].axvspan(OBS_976 - SD_976, OBS_976 + SD_976, color='0.8', zorder=0)
    ax[2].set_xlabel('S0976a SKS$-$PP (s), all states', fontsize=14); ax[2].legend(fontsize=11)
    for a in ax:
        a.tick_params(labelsize=14)
    fig.suptitle(f'{PREFIX}: S0976a SKS$-$PP posterior predictive (not in likelihood)', fontsize=14)
    fig.tight_layout()
    fig.savefig(f'{OUT}.png', dpi=200)
    print(f'saved {OUT}.png')


if __name__ == '__main__':
    plot() if PLOT else compute()
