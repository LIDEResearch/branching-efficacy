"""Coupled scaling of Section 5 (b = 2).  Usage: python3 run_thickness.py <study>
  paper : R = 1e3 t, Re = 1e3 t/(1 mm), V = 1e7 t^3 (V/R^3 = 0.01, as the baseline; 1e8 t^3 until 2026-12-04); t = 1, 10, 100, 1000 um; p = 0..10; n0 = 3..30 and 14 values up to 360
  dense : same scaling, 31 log-spaced thicknesses between 1 and 1000 um, n0 = N0_DENSE"""
import sys, csv, numpy as np
sys.path.insert(0, '.')
from mbrsfs import BASE
from mbrsfs.metrics import evaluate, legacy, COLS, row, FEAS_COLS, frow
study = sys.argv[1]
N0_DENSE = 3                                                       # n0 of the dense study (a design feasible up to p = 6)
N0X = list(range(3, 31)) + [33, 36, 40, 45, 50, 60, 72, 90, 120, 150, 180, 240, 300, 360]
if study == 'paper': ts = [1e-6, 1e-5, 1e-4, 1e-3]; n0s = N0X
else: ts = list(np.logspace(-6, -3, 31)); n0s = [N0_DENSE]
def cond(t):
    return dict(BASE, t=t, R=1e3*t, Re=1e6*t, V=1e7*t**3)
with open(f'results/thickness_{study}.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['t'] + COLS + ['eff_old'] + FEAS_COLS)
    for t in ts:
        P = cond(t)
        for n0 in n0s:
            ref = evaluate(2, 0, n0, P)
            for p in range(0, 11):
                o = ref if p == 0 else evaluate(2, p, n0, P, ref=ref)
                w.writerow([t] + row(o) + [legacy(2, p, n0, P)['eff']] + frow(o))
        f.flush(); print(study, t, flush=True)
