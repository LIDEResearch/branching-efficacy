"""Statistics quoted in Section 5 -> results/stats_thickness.txt"""
import numpy as np, pandas as pd
from scipy.stats import kendalltau
out = open('results/stats_thickness.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s+'\n')
f3 = lambda v: np.round(np.asarray(v, float), 3); kt = lambda a, b_: kendalltau(a, b_).statistic
A = pd.read_csv('results/thickness_paper.csv'); Dn = pd.read_csv('results/thickness_dense.csv')
ts = sorted(A.t.unique())
pr('== A. paper scaling, n0 = 3 ==')
for t in ts:
    g = A[(A.t == t) & (A.n0 == 3)].sort_values('p'); u = g.iloc[0]
    pr(f' t={t*1e6:g} um: Re={1e6*t:g}, M={u.M:.3g}, Tm0={u.Tm:.4g}, W/W_hp(p=0)={u.W/u.W_hp:.3f}; eff =', f3(g.eff.values), '; psit =', f3(g.psit.values), '; psi =', f3(g.psi.values), '; best p eff/psit/psi:', int(g.eff.values.argmax()), int(g.psit.values.argmax()), int(g.psi.values.argmax()))
pr('== B. n0 maximising each metric per (t, p), n0 in 3..360 ==')
for t in ts:
    a = A[A.t == t]; s = []
    for m in ('eff', 'psit', 'psi'): s.append(m + ':' + str([int(a[a.p == p].sort_values(m).n0.iloc[-1]) for p in range(0, 11)]))
    pr(f' t={t*1e6:g} um ', ' '.join(s))
pr('== C. region eff > 1 (p >= 1, n0 <= 30) per thickness ==')
for t in ts:
    a = A[(A.t == t) & (A.n0 <= 30) & (A.p > 0)]; c = a[a.eff > 1]; c2 = a[a.psit > 1]
    pr(f' t={t*1e6:g} um: {len(c)} of {len(a)} cells; largest n0 per p: ' + ', '.join(f'p{int(p)}:{int(g.n0.max())}' for p, g in c.groupby('p')) + f' | psit>1: {len(c2)} cells; max eff {a.eff.max():.3f} at p={int(a.loc[a.eff.idxmax()].p)}, n0={int(a.loc[a.eff.idxmax()].n0)}; three-term estimate: {(a.eff_old > 1).sum()} cells')
    adm = a[a.eff > 1]; z = adm.eff/adm.eff.max() if len(adm) else adm.eff
    pr(f'     staged filter: {len(a)+28} designs, admissible {len(adm)}, kept by a bandwidth on Efficacy of 5 %: {(z >= .95).sum()}, 20 %: {(z >= .8).sum()}')
pr('== D. dense grid (n0 = 3): Efficacy against t ==')
T = sorted(Dn.t.unique()); E = np.array([[Dn[(Dn.t == t) & (Dn.p == p)].eff.values[0] for p in range(0, 11)] for t in T])
for p in (1, 2, 3, 4, 5):
    e = E[:, p]; cr = [f'{np.sqrt(T[i]*T[i+1])*1e6:.2g}' for i in range(len(T)-1) if (e[i]-1)*(e[i+1]-1) < 0]
    pr(f' p={p}: eff at t = 1, 3.2, 10, 32, 100, 320, 1000 um:', f3(e[[0, 5, 10, 15, 20, 25, 30]]), ' crosses unity near t [um]:', cr)
bp = E.argmax(axis=1); pr(' best p along t:', bp.tolist()); pr(' t [um] where best p changes:', [f'{T[i+1]*1e6:.3g}' for i in range(len(T)-1) if bp[i] != bp[i+1]])
pr('== F. Kendall tau, thickness sets (b = 2, p = 0..10, n0 = 3..30) ==')
A30 = A[A.n0 <= 30]
pairs = [('zeta', 'eff'), ('psi', 'eff'), ('psi', 'psit'), ('eff', 'psit')]
per = np.array([[kt(g[a], g[b_]) for a, b_ in pairs] for _, g in A30.groupby('t')]); pool = [kt(A30[a], A30[b_]) for a, b_ in pairs]
pr(' each t: min', np.round(per.min(0), 2), ' max', np.round(per.max(0), 2)); pr(' pooled:', np.round(pool, 2))
np.save('results/kendall_thickness.npy', np.vstack([per.min(0), per.max(0), pool]))
out.close()
