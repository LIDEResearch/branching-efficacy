"""Efficacy under the three operating conditions of Section 4.3 (Table and Figure of that section).
 Re  : tree and reference at the same inlet Reynolds number (the paper).
 mdot: tree and reference with the same total mass flow rate (inlet Re of the tree = Re sqrt(g)).
 W   : tree and reference with the same pumping power (inlet Re of the tree found by root finding); Efficacy = thermal gain.
Feasibility (mbrsfs.feasible) is printed with every row and the cell counts are given for all cells and for the feasible ones.
Usage: python3 alt_constraints.py -> results/alt_constraints.txt and results/operating_conditions.csv (b = 2 map, n0 = 3..30, p = 1..10)"""
import sys; sys.path.insert(0, '.')
import numpy as np
from scipy.optimize import brentq
from mbrsfs import BASE
from mbrsfs.geometry import geometry
from mbrsfs.hydraulics import design
from mbrsfs.thermal import solve
from mbrsfs.feasible import ok as feasible
import pandas as pd
out = open('results/alt_constraints.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s + '\n')
def run(b, p, n0, Re):
    P = dict(BASE, Re=Re); g = geometry(b, p, n0); h = design(g, P); t = solve(b, p, n0, h, P)
    return t['Tm'], h['W'], h['mdot']
def three(b, p, n0):
    T0, W0, m0 = run(b, 0, n0, BASE['Re']); g = geometry(b, p, n0)['g']
    T1, W1, m1 = run(b, p, n0, BASE['Re'])                                   # same Re
    ReM = BASE['Re']*np.sqrt(g); T2, W2, m2 = run(b, p, n0, ReM)             # same mass flow rate
    ReW = brentq(lambda R: run(b, p, n0, R)[1] - W0, 10.0, 3000.0, xtol=1e-3); T3, W3, m3 = run(b, p, n0, ReW)   # same pumping power
    return dict(eRe=(T0/T1)/(W1/W0), gRe=T0/T1, wRe=W1/W0, mratio=m1/m0, eM=(T0/T2)/(W2/W0), gM=T0/T2, wM=W2/W0, ReM=ReM,
                eW=T0/T3, ReW=ReW, mW=m3/m0)
if __name__ == '__main__':
    for b in (2, 3):
        for n0 in (3, 5, 10, 30):
            pr(f'\nb = {b}, n0 = {n0}')
            pr('  p | same Re: mdot/mdot_ref  gain   W~   Eff | same mdot: Re_tree  gain   W~    Eff | same W: Re_tree mdot/mdot_ref  Eff = gain | feasible')
            for p in (1, 2, 3, 4, 6, 10):
                r = three(b, p, n0)
                pr('  %2d |   %.2f  %5.2f  %4.2f  %5.2f |   %5.0f  %5.2f  %5.2f  %5.2f |   %5.0f  %.2f  %5.2f' % (p, r['mratio'], r['gRe'], r['wRe'], r['eRe'], r['ReM'], r['gM'], r['wM'], r['eM'], r['ReW'], r['mW'], r['eW']) + ('  yes' if feasible(b, p, n0, BASE) else '  no'))
    # maps, n0 = 3..30, p = 1..10
    CSV = []
    for b in (2, 3):
        rows = []
        for n0 in range(3, 31):
            for p in range(1, 11): rows.append(dict(b=b, p=p, n0=n0, feasible=feasible(b, p, n0, BASE), **three(b, p, n0)))
        D = pd.DataFrame(rows); CSV.append(D)
        for lab, S in (('all cells', D), ('feasible cells', D[D.feasible])):
            pr(f'\nb = {b}, map n0 = 3..30, p = 1..10, {lab} ({len(S)})')
            for k, name in (('eRe', 'same Re'), ('eM', 'same mdot'), ('eW', 'same W')):
                v = S[k].values; A = S[S[k] > 1]
                best = A.loc[A.groupby('n0')[k].idxmax()].set_index('n0').p if len(A) else pd.Series(dtype=int)
                pr(f'  {name:10s}: Efficacy > 1 in {int((v > 1).sum())} cells; range {v.min():.2f}..{v.max():.2f}; best p for n0 = 3,4,5,6,8,10,12,15,20,30: {[int(best.get(n, 0)) for n in (3,4,5,6,8,10,12,15,20,30)]}')
            pr(f'  Re of the tree at equal mass flow rate: up to {S.ReM.max():.0f};  at equal pumping power: {S.ReW.min():.0f}..{S.ReW.max():.0f}')
            pr(f'  equal mass flow rate, p = 1: Efficacy {S[S.p == 1].eM.min():.2f}..{S[S.p == 1].eM.max():.2f}')
    pd.concat(CSV)[['b', 'p', 'n0', 'eRe', 'gRe', 'wRe', 'eM', 'gM', 'wM', 'ReM', 'eW', 'ReW', 'mratio', 'mW', 'feasible']].to_csv('results/operating_conditions.csv', index=False)
    out.close()
