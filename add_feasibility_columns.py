"""Appends the geometric feasibility of every design and of its reference (mbrsfs.geometry.feasibility, columns feasible, ref_ok,
d_over_s, aspect_min, thin; the same as run_deterministic.py and run_thickness.py write) to result files computed without them.
Pure geometry: nothing is solved again. Usage: python3 add_feasibility_columns.py results/deterministic_b2.csv [...]"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from mbrsfs import BASE
from mbrsfs.feasible import check
for fn in sys.argv[1:]:
    D = pd.read_csv(fn); D = D.drop(columns=[c for c in ('feasible', 'ref_ok', 'd_over_s', 'aspect_min', 'thin') if c in D])
    if 't' in D and 'R' not in D: P_of = lambda r: dict(BASE, t=r.t, R=1e3*r.t, V=1e7*r.t**3)     # coupled scaling of run_thickness.py
    else: P_of = lambda r: BASE
    rows = []
    for r in D.itertuples():
        P = P_of(r); f = check(r.b, r.p, r.n0, P); fr = check(r.b, 0, r.n0, P)
        rows.append((int(f['ok']), int(fr['ok']), f['d_over_s_max'], f['aspect_min'], f['thin']))
    D[['feasible', 'ref_ok', 'd_over_s', 'aspect_min', 'thin']] = np.array(rows, dtype=object); D.to_csv(fn, index=False)
    print(fn, len(D), 'rows; feasible design and reference:', int(((D.feasible == 1) & (D.ref_ok == 1)).sum()))
