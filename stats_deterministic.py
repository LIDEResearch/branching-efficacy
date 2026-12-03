"""Statistics quoted in Section 4 (and in the staged filter of Section 7) -> results/stats_deterministic.txt"""
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr
D = pd.concat([pd.read_csv(f'results/deterministic_b{b}.csv') for b in (2, 3)], ignore_index=True)
out = open('results/stats_deterministic.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s+'\n')
S = D[D.n0 <= 30]; f3 = lambda v: np.round(np.asarray(v, float), 3)
pr('== A. Efficacy maps, n0 = 3..30 ==')
for b in (2, 3):
    s = S[(S.b == b) & (S.p > 0)]
    for m in ('eff', 'psit', 'zeta', 'psi'):
        i = s[m].idxmax(); pr(f' b={b} max {m} = {s[m][i]:.4g} at p={s.p[i]}, n0={s.n0[i]}')
    for m, lab in (('eff', 'present'), ('eff_fd', 'fully developed'), ('eff_old', 'three-term estimate')):
        c = s[s[m] > 1]; pr(f' b={b} {lab}: cells with Efficacy > 1 (p >= 1, n0 <= 30): {len(c)} of {len(s)};  largest n0 per p: ' + ', '.join(f'p{p}:{int(g.n0.max())}' for p, g in c.groupby('p')))
    c = s[s.psit > 1]; pr(f' b={b} Psi~ > 1: {len(c)} cells; largest n0 per p: ' + ', '.join(f'p{p}:{int(g.n0.max())}' for p, g in c.groupby('p')))
    pr(f' b={b} zeta < 1 for all n0 at p = ', [p for p in range(1, 11) if (s[s.p == p].zeta < 1).all()], ' zeta>1 anywhere at p=', [p for p in range(1, 11) if (s[s.p == p].zeta > 1).any()])
    for n0 in (3, 4, 5, 6, 10, 20, 30):
        r = S[(S.b == b) & (S.n0 == n0)].sort_values('p'); pr(f' b={b} n0={n0}: eff(p=0..10) =', f3(r.eff.values), ' best p:', int(r.p.values[np.argmax(r.eff.values)]))
    r = S[(S.b == b) & (S.n0 == 3)].sort_values('p')
    pr(f' b={b} n0=3: Tm =', np.round(r.Tm.values, 4), ' Wt =', f3(r.Wt.values), ' psit =', f3(r.psit.values), ' eff_fd =', f3(r.eff_fd.values), ' eff_old =', f3(r.eff_old.values), ' hot level =', r.level_hot.values.astype(int), ' r_hot =', np.round(r.r_hot.values, 2))
    pr(f' b={b}: best p (max Efficacy) for n0 = 3..30:', [int(S[(S.b == b) & (S.n0 == n)].sort_values('p').eff.values.argmax()) for n in range(3, 31)])
    pr(f' b={b}: best p (max Psi~) for n0 = 3..30:', [int(S[(S.b == b) & (S.n0 == n)].sort_values('p').psit.values.argmax()) for n in range(3, 31)])
pr(' b=3 better than b=2 (Efficacy) at (p,n0):', [(int(p), int(n)) for p in range(1, 11) for n in range(3, 31) if S[(S.b == 3) & (S.p == p) & (S.n0 == n)].eff.values[0] > S[(S.b == 2) & (S.p == p) & (S.n0 == n)].eff.values[0]][:60])
pr('== B. unbranched layouts ==')
u = D[(D.b == 2) & (D.p == 0)].set_index('n0')
for n in (3, 10, 30, 360): pr(f' n0={n}: zeta = Theta = {u.zeta[n]:.4g}, Tm = {u.Tm[n]:.4g}, W = {u.W[n]:.4g} W, W/W_hp = {u.W[n]/u.W_hp[n]:.3f}')
pr(f' n0 = 3 -> 30: Theta x {u.theta[30]/u.theta[3]:.1f}, W x {u.W[30]/u.W[3]:.1f}')
pr('== C. Kendall tau between the metrics (baseline set: b = 2,3; p = 0..10; n0 = 3..30) ==')
kt = lambda a, b_: kendalltau(a, b_).statistic
pr(' zeta-eff %.2f | Psi-eff %.2f | Psi-Psit %.2f | eff-Psit %.2f' % (kt(S.zeta, S.eff), kt(S.psi, S.eff), kt(S.psi, S.psit), kt(S.eff, S.psit)))
pr('== D. Spearman rho, n0 = 3..30, each (b, p >= 1) ==')
rs = []; 
for (b, p), g in S[S.p > 0].groupby(['b', 'p']): rs.append([spearmanr(g.Sv, g.n0).statistic] + [spearmanr(g[m], g.Sv).statistic for m in ('psi', 'eff', 'psit', 'zeta')])
rs = np.array(rs); pr(' Sv-n0: max %.3f;  metric-Sv min: Psi %.3f, eff %.3f, Psit %.3f, zeta %.3f' % (rs[:, 0].max(), rs[:, 1].min(), rs[:, 2].min(), rs[:, 3].min(), rs[:, 4].min()))
pr('== E. n0 = 30..360 ==')
for m in ('zeta', 'psi', 'eff', 'psit'):
    mono = all(np.all(np.diff(g.sort_values('n0')[m].values) < 0) for (b, p), g in D[(D.n0 >= 30) & (D.p > 0)].groupby(['b', 'p']))
    pr(f' {m} decreases monotonically with n0 from 30 to 360 for every p > 0 and both b: {mono}')
for b in (2, 3):
    s = D[(D.b == b) & (D.p > 0)]
    pr(f' b={b}: largest n0 with eff > 1: {int(s[s.eff > 1].n0.max())}; with psit > 1: {int(s[s.psit > 1].n0.max())}; per p (eff): ' + ', '.join(f'p{p}:{int(g.n0.max())}' for p, g in s[s.eff > 1].groupby('p')))
pr(' packing A0/(pi R^2) max over the sweep: %.4f ; min: %.4f' % (D.A0.max(), D.A0.min()))
pr('== F. staged filter at the baseline (b = 2,3; n0 = 3..360) ==')
adm = D[(D.p > 0) & (D.eff > 1)]; a = adm.eff/adm.eff.max()
pr(f' designs: {len(D)}; admissible (eff > 1, p > 0): {len(adm)}; kept by a bandwidth on Efficacy of 5 %: {(a >= 0.95).sum()}, 20 %: {(a >= 0.8).sum()}, 50 %: {(a >= 0.5).sum()}')
pr(' within 20 %:', adm[a >= 0.8][['b', 'p', 'n0']].astype(int).values.tolist())
pr('== G. hot spot ==')
for b in (2, 3):
    s = S[S.b == b]; pr(f' b={b}: share of designs with interior hot spot (r_hot < 0.95) by p:', [round(float((s[s.p == p].r_hot < 0.95).mean()), 2) for p in range(0, 11)])
out.close()
