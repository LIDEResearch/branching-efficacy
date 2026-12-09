"""Statistics quoted in Section 5 -> results/stats_thickness_feasible.txt

Feasible = the tree and its reference can be built (columns feasible and ref_ok of the result files). Under the coupled scaling
V/R^3 is the same at every thickness, so the feasible (p, n0) cells are the same at every thickness (checked below)."""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from scipy.stats import kendalltau
out = open('results/stats_thickness_feasible.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s+'\n')
f3 = lambda v: np.round(np.asarray(v, float), 3); kt = lambda a, b_: kendalltau(a, b_).statistic
A = pd.read_csv('results/thickness_paper.csv'); Dn = pd.read_csv('results/thickness_dense.csv')
for X in (A, Dn): X['both'] = (X.feasible > 0) & (X.ref_ok > 0); X['gain'] = X.eff*X.Wt
ts = sorted(A.t.unique()); N0D = int(Dn.n0.iloc[0])
cells = [frozenset(map(tuple, A[(A.t == t) & A.both][['p', 'n0']].astype(int).values)) for t in ts]
pr(f'== 0. feasibility: V/R^3 = 0.01 (V = 1e7 t^3, R = 1e3 t); same feasible cells at every thickness: {all(c == cells[0] for c in cells)};'
   f' feasible branched cells, n0 <= 30: {int(A[(A.t == ts[0]) & (A.n0 <= 30) & (A.p > 0)].both.sum())} of 280 ==')
pmax = {int(n): int(g[g.both].p.max()) if g.both.any() else -1 for n, g in A[A.t == ts[0]].groupby('n0')}
pr(' largest feasible p for n0 = 3, 4, 5, 10, 20, 30:', [pmax[n] for n in (3, 4, 5, 10, 20, 30)])
pr(' 4(t/s)^2 at the rim over the feasible designs: max', f'{A[A.both].thin.max():.2e}', ' (each t:', [f'{A[(A.t == t) & A.both].thin.max():.1e}' for t in ts], ')')
pr(f'== A. paper scaling, n0 = {N0D} (feasible p only) ==')
for t in ts:
    g = A[(A.t == t) & (A.n0 == N0D) & A.both].sort_values('p'); u = g.iloc[0]
    pr(f' t={t*1e6:g} um: Re={1e6*t:g}, M={u.M:.3g}, Tm0={u.Tm:.4g}, Tm0*M={u.Tm*u.M:.3g}, W/W_hp(p=0)={u.W/u.W_hp:.3f}; p = {g.p.min()}..{g.p.max()}; eff =', f3(g.eff.values),
       '; gain =', f3(g.gain.values), '; best p:', int(g.p.values[g.eff.values.argmax()]))
pr('== C. feasible region (p >= 1, n0 <= 30) per thickness ==')
for t in ts:
    a = A[(A.t == t) & (A.n0 <= 30) & (A.p > 0)]; f = a[a.both]; c = f[f.eff > 1]
    pr(f' t={t*1e6:g} um: Efficacy > 1 in {len(c)} of {len(f)} feasible cells (all cells: {int((a.eff > 1).sum())} of {len(a)}); feasible: Efficacy {f.eff.min():.3f}..{f.eff.max():.3f},'
       f' max at p={int(f.loc[f.eff.idxmax()].p)}, n0={int(f.loc[f.eff.idxmax()].n0)}; thermal gain {f.gain.min():.3f}..{f.gain.max():.3f}, below one in {int((f.gain < 1).sum())} cells; three-term estimate: {(f.eff_old > 1).sum()} cells')
    best = {int(n): int(g.p.values[g.eff.values.argmax()]) for n, g in A[(A.t == t) & (A.n0 <= 30) & A.both].groupby('n0')}
    pr(f'     best feasible p (p = 0 when no tree pays) for n0 = 3, 4, 5, 10, 20, 30: {[best[n] for n in (3, 4, 5, 10, 20, 30)]}')
    adm = f[f.eff > 1]; z = adm.eff/adm.eff.max() if len(adm) else adm.eff
    pr(f'     staged filter: {len(a)} branched designs, feasible {len(f)}, admissible {len(adm)}, kept by a bandwidth on Efficacy of 5 %: {(z >= .95).sum()}, 10 %: {(z >= .9).sum()}, 20 %: {(z >= .8).sum()}')
pr(f'== D. dense grid (n0 = {N0D}): Efficacy against t, feasible p ==')
T = sorted(Dn.t.unique()); pf = sorted(Dn[Dn.both & (Dn.p > 0)].p.unique().astype(int)); P = [0] + pf
E = np.array([[Dn[(Dn.t == t) & (Dn.p == p)].eff.values[0] for p in P] for t in T])
pr(' feasible p:', pf)
for j, p in enumerate(P[1:], 1):
    e = E[:, j]; cr = [f'{np.sqrt(T[i]*T[i+1])*1e6:.2g}' for i in range(len(T)-1) if (e[i]-1)*(e[i+1]-1) < 0]
    pr(f' p={p}: eff at t = 1, 3.2, 10, 32, 100, 320, 1000 um:', f3(e[[0, 5, 10, 15, 20, 25, 30]]), ' crosses unity near t [um]:', cr)
bp = np.array(P)[E.argmax(axis=1)]; pr(' best feasible p along t:', bp.tolist()); pr(' t [um] where best p changes:', [f'{T[i+1]*1e6:.3g} ({bp[i]}->{bp[i+1]})' for i in range(len(T)-1) if bp[i] != bp[i+1]])
u = Dn[Dn.p == 0].sort_values('t'); pr(' M of the reference at 1, 2.2, 3.2, 10 um:', [round(float(np.interp(np.log(x), np.log(u.t), u.M)), 1) for x in (1e-6, 2.2e-6, 3.2e-6, 1e-5)])
pr('== F. Kendall tau, thickness sets (b = 2, p = 0..10, n0 = 3..30, feasible) ==')
A30 = A[(A.n0 <= 30) & A.both]
pairs = [('zeta', 'eff'), ('psi', 'eff'), ('psi', 'psit'), ('eff', 'psit')]
per = np.array([[kt(g[a], g[b_]) for a, b_ in pairs] for _, g in A30.groupby('t')]); pool = [kt(A30[a], A30[b_]) for a, b_ in pairs]
pr(' each t: min', np.round(per.min(0), 2), ' max', np.round(per.max(0), 2)); pr(' pooled:', np.round(pool, 2))
np.save('results/kendall_thickness.npy', np.vstack([per.min(0), per.max(0), pool]))
out.close()
