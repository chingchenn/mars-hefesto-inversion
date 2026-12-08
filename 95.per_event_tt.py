#!/usr/bin/env python
"""
95. Per-event travel-time residuals from saved TauP models (M, 12/7).

96 showed a jump of the travel-time misfit between crust thickness 48 and 52 km
with no missing phases. This script finds which events and phases cause it.
It reloads the TauP models that 96 left in TAUP_WORK_DIR (t96_XXX.npz) and
recomputes each event's contribution exactly as compute_misfit in _a84.py:
event term = mean over its phases of min(|obs - pred|/sigma, RES_CAP)
(missing phase = MISS_PENALTY), total = sum of event terms.

Run on beno3 (repo root), after 96:
  SAMPLES=H1,H3 H_A=48 H_B=52 python 95.per_event_tt.py
"""
import os, sys, json, glob, importlib.util
import numpy as np

HERE    = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.environ.get('SAMPLES', 'H1,H3').split(',')
H_A     = float(os.environ.get('H_A', 48))
H_B     = float(os.environ.get('H_B', 52))
N_DETAIL = int(os.environ.get('N_DETAIL', 4))
# DEPTH_SCALE=1: source depths inside the Samuel crust (< 66.7 km) are stretched with the
# crust, z_src * h / 66.7, so a source keeps its place in the (stretched) crustal profile
DEPTH_SCALE = os.environ.get('DEPTH_SCALE', '0') == '1'
H_SAMUEL = 66.7

spec = importlib.util.spec_from_file_location('t99', os.path.join(HERE, '99.core_compensation_test.py'))
t99 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t99)
m = t99.load_model()
from obspy.taup import TauPyModel

STD = ['P', 'S', 'pP', 'sP', 'PP', 'PPP', 'SS', 'SSS', 'sS', 'ScS', 'SKS']
PAIRS = {'S-P': ('S', 'P'), 'pP-P': ('pP', 'P'), 'sP-P': ('sP', 'P'), 'PP-P': ('PP', 'P'),
         'PPP-P': ('PPP', 'P'), 'sS-S': ('sS', 'S'), 'SS-S': ('SS', 'S'), 'SSS-S': ('SSS', 'S'),
         'ScS-S': ('ScS', 'S'), 'SS-PP': ('SS', 'PP'), 'SKS-PP': ('SKS', 'PP'),
         'PP-PbdiffPcP': ('PP', 'Pdiff')}

def per_event(npz, h):
    tm = TauPyModel(model=npz)
    out = {}
    for ev, obs in m.SAMUEL_DATA.items():
        try:
            z = obs.get('depth', 10.0)
            if DEPTH_SCALE and z < H_SAMUEL:
                z = z*h/H_SAMUEL
            arr = tm.get_travel_times(source_depth_in_km=z,
                                      distance_in_degree=obs['delta'],
                                      phase_list=STD + (['Pdiff'] if ev == 'S1000a' else []))
        except Exception as e:
            out[ev] = dict(term=None, phases={}, err=str(e)); continue
        t = {}
        for a in arr:
            t.setdefault(a.name, a.time)
        ph, s, n = {}, 0.0, 0
        for p, ov in obs.items():
            if p in ('delta', 'depth') or not isinstance(ov, tuple):
                continue
            a, b = PAIRS[p]
            pred = None if (a not in t or b not in t) else t[a] - t[b]
            if pred is None:
                ph[p] = (ov[0], None, None); s += m.MISS_PENALTY; n += 1; continue
            r = (ov[0] - pred)/ov[1]
            ph[p] = (ov[0], pred, r); s += min(abs(r), m.RES_CAP); n += 1
        out[ev] = dict(term=s/n if n else None, phases=ph)
    return out

R = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, '96_out', 'case_*.json'))]
for s in SAMPLES:
    ids = {r['h']: r['id'] for r in R if r['sample'] == s}
    if H_A not in ids or H_B not in ids:
        print(f'{s}: no 96 case at h={H_A} or {H_B}'); continue
    ea = per_event(os.path.join(m.TAUP_WORK_DIR, f't96_{ids[H_A]:03d}.npz'), H_A)
    eb = per_event(os.path.join(m.TAUP_WORK_DIR, f't96_{ids[H_B]:03d}.npz'), H_B)
    rows = []
    for ev in m.SAMUEL_DATA:
        a, b = ea[ev]['term'], eb[ev]['term']
        if a is not None and b is not None:
            rows.append((b - a, ev, a, b))
    rows.sort()
    tot_a = sum(r[2] for r in rows); tot_b = sum(r[3] for r in rows)
    print(f'\n== {s} (DEPTH_SCALE={DEPTH_SCALE}): event terms at h={H_A:.0f} vs {H_B:.0f} km (sum {tot_a:.2f} -> {tot_b:.2f})')
    print(f"{'event':>8} {'depth':>6} {'delta':>6} {'h_A':>6} {'h_B':>6} {'diff':>6}")
    for d, ev, a, b in rows:
        if abs(d) >= 0.05:
            o = m.SAMUEL_DATA[ev]
            print(f"{ev:>8} {o.get('depth', 10):6.1f} {o['delta']:6.1f} {a:6.2f} {b:6.2f} {d:+6.2f}")
    print(f'-- phase detail (obs, pred, (obs-pred)/sigma) for the {N_DETAIL} largest changes')
    for d, ev, a, b in sorted(rows, key=lambda r: -abs(r[0]))[:N_DETAIL]:
        print(f'  {ev} (depth {m.SAMUEL_DATA[ev].get("depth", 10)} km)')
        for p in ea[ev]['phases']:
            pa, pb = ea[ev]['phases'][p], eb[ev]['phases'][p]
            f = lambda x: '  None' if x is None else f'{x:6.1f}'
            g = lambda x: '  None' if x is None else f'{x:+6.2f}'
            print(f'    {p:>12} obs {pa[0]:6.1f} | h_A pred {f(pa[1])} r {g(pa[2])} | h_B pred {f(pb[1])} r {g(pb[2])}')
