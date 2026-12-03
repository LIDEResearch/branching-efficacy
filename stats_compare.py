"""Old (three-term estimate, fully developed flow) against new (2-D conjugate model with entrance region) on the same
designs -> results/stats_compare.txt, results/mc_legacy_N100000.npz"""
import numpy as np, pandas as pd, sys
sys.path.insert(0, '.')
from mbrsfs import BASE
from mbrsfs.metrics import legacy
from mbrsfs.geometry import geometry, svelteness
out = open('results/stats_compare.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s+'\n')
z = np.load('results/mc_N100000.npz', allow_pickle=True); X = z['inputs']; Y = pd.DataFrame(z['outputs'], columns=list(z['output_names']))
E = np.empty(len(X)); Z = np.empty(len(X)); TM = np.empty(len(X))
for i, (p, n0, V, R, t, Re) in enumerate(X):
    l = legacy(2, int(p), int(n0), dict(BASE, V=V, R=R, t=t, Re=Re)); E[i] = l['eff']; Z[i] = l['zeta']; TM[i] = l['Tm']
np.savez_compressed('results/mc_legacy_N100000.npz', eff=E, zeta=Z, Tm=TM)
br = X[:, 0] > 0; p = X[:, 0]
pr('== Monte Carlo, same 1e5 samples: old | new ==')
pr(f' Tm median: {np.median(TM):.4g} | {Y.Tm.median():.4g};  ratio Tm_old/Tm_new median {np.median(TM/Y.Tm):.3g} [Q1 {np.quantile(TM/Y.Tm, .25):.3g}, Q3 {np.quantile(TM/Y.Tm, .75):.3g}]')
pr(f' zeta: mean p=0 {Z[~br].mean():.4g} | {Y.zeta[~br].mean():.4g}; mean p>0 {Z[br].mean():.4g} | {Y.zeta[br].mean():.4g}; gain {100*(Z[br].mean()/Z[~br].mean()-1):+.1f} % | {100*(Y.zeta[br].mean()/Y.zeta[~br].mean()-1):+.1f} %; max ratio p>0/p=0: {Z[br].max()/Z[~br].max():.2f} | {Y.zeta[br].max()/Y.zeta[~br].max():.2f}')
pr(f' Efficacy, branched: median {np.median(E[br]):.3f} | {Y.eff[br].median():.3f}; mean {E[br].mean():.3f} | {Y.eff[br].mean():.3f}; share > 1: {100*(E[br] > 1).mean():.1f} % | {100*(Y.eff[br] > 1).mean():.1f} %; max {E[br].max():.3g} | {Y.eff[br].max():.3g}')
pr(' median Efficacy by p (1..6): old', [round(float(np.median(E[p == k])), 3) for k in range(1, 7)], '| new', [round(float(Y.eff[p == k].median()), 3) for k in range(1, 7)])
pr(' share Efficacy > 1 by p (1..6): old', [round(float((E[p == k] > 1).mean()), 3) for k in range(1, 7)], '| new', [round(float((Y.eff[p == k] > 1).mean()), 3) for k in range(1, 7)])
from scipy.stats import spearmanr
pr(f' Spearman between old and new Efficacy (branched): {spearmanr(E[br], Y.eff[br]).statistic:.2f}; agreement on the side of unity: {100*((E[br] > 1) == (Y.eff[br] > 1)).mean():.1f} %')
for nm, k in (('p', 0), ('n0', 1), ('V', 2), ('R', 3), ('t', 4), ('Re', 5)):
    pr(f' Spearman {nm}: Efficacy old {spearmanr(X[:, k], E).statistic:+.2f} | new {spearmanr(X[:, k], Y.eff).statistic:+.2f};  zeta old {spearmanr(X[:, k], Z).statistic:+.2f} | new {spearmanr(X[:, k], Y.zeta).statistic:+.2f}')
D = pd.concat([pd.read_csv(f'results/deterministic_b{b}.csv') for b in (2, 3)]); D = D[D.n0 <= 30]
pr('== baseline: T~m terms of the three-term estimate against the 2-D model (n0 = 3, b = 2) ==')
for pp in range(0, 6):
    r = D[(D.b == 2) & (D.n0 == 3) & (D.p == pp)].iloc[0]; pr(f' p={pp}: Tm old {r.Tm_old:.4f} | 2-D fully developed {r.Tm_fd:.4f} | 2-D with entrance region {r.Tm:.4f};  Efficacy old {r.eff_old:.3f} | fd {r.eff_fd:.3f} | new {r.eff:.3f}')
out.close()
