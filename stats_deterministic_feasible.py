"""Statistics quoted in Section 4 (and in the staged filter of Section 7) -> results/stats_deterministic_feasible.txt

Feasible = the tree and its unbranched reference can be built (columns feasible and ref_ok of the result files, written by
mbrsfs.geometry.feasibility: no overlap, d <= s at the end of every level, and L >= d for every channel). Every statistic is
given for the feasible designs; the statistics of all designs are kept where the text compares the two."""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr
from mbrsfs import BASE
from mbrsfs.feasible import p_max, tag, ok
D = pd.concat([pd.read_csv(f'results/deterministic_b{b}.csv') for b in (2, 3)], ignore_index=True)
D['both'] = (D.feasible > 0) & (D.ref_ok > 0); D['gain'] = D.eff*D.Wt
out = open('results/stats_deterministic_feasible.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s+'\n')
f3 = lambda v: np.round(np.asarray(v, float), 3)
def runs(d):
    """'n0 a-b: v' runs of equal values of a dict n0 -> v."""
    r = []
    for k, v in d.items():
        if r and r[-1][2] == v: r[-1][1] = k
        else: r.append([k, k, v])
    return ',  '.join(f'n0 {a}{"" if a == e else f"-{e}"}: {v}' for a, e, v in r)
S = D[D.n0 <= 30]; F = D[D.both]; SF = S[S.both]
pr(f'Baseline: V/R^3 = {BASE["V"]/BASE["R"]**3:g} (V = {BASE["V"]:g} m3, R = {BASE["R"]:g} m, t = {BASE["t"]:g} m, Re = {BASE["Re"]:g})')

pr('== 0. geometric limit ==')
for b in (2, 3):
    s = D[(D.b == b) & (D.p > 0)]; s30 = s[s.n0 <= 30]
    pr(f' b={b}: feasible branched designs, n0 = 3..30: {int(s30.both.sum())} of {len(s30)};  n0 = 3..360: {int(s.both.sum())} of {len(s)}')
    pr(f'   overlap only {int(((s.feasible == 0) & (s.aspect_min >= 1)).sum())}, too short only {int(((s.d_over_s <= 1) & (s.aspect_min < 1)).sum())}, both {int(((s.d_over_s > 1) & (s.aspect_min < 1)).sum())}')
    r0 = D[(D.b == b) & (D.p == 0)]; pr(f'   unbranched references that do not fit: n0 >= {int(r0[r0.feasible == 0].n0.min()) if (r0.feasible == 0).any() else "none (n0 <= 360)"}')
    lim = {int(n): int(g[g.both].p.max()) if g.both.any() else (0 if g.ref_ok.any() else -1) for n, g in D[D.b == b].groupby('n0')}
    pr('   largest feasible p by n0 (0: no tree fits, -1: no reference):', runs(lim))
    pr(f'   4(t/s)^2 at the rim over the feasible designs: max {F[F.b == b].thin.max():.2e}')

pr('== A. Efficacy maps, n0 = 3..30 (feasible designs) ==')
for b in (2, 3):
    s = SF[(SF.b == b) & (SF.p > 0)]; sa = S[(S.b == b) & (S.p > 0)]
    pr(f' b={b}: Efficacy > 1 in {int((s.eff > 1).sum())} of {len(s)} feasible cells (all cells: {int((sa.eff > 1).sum())} of {len(sa)});  Efficacy {s.eff.min():.3f}..{s.eff.max():.3f}')
    for m in ('eff', 'gain', 'Wt'):
        i = s[m].idxmax(); pr(f'   max {m} = {s[m][i]:.4g} at p={s.p[i]}, n0={s.n0[i]};  min {s[m].min():.4g}')
    for lim in (1.5, 2.0):
        c = s[s.eff > lim]; pr(f'   Efficacy > {lim}: {len(c)} cells, n0 <= {int(c.n0.max()) if len(c) else "-"}')
    for n0lo in (10, 20):
        c = s[s.n0 >= n0lo]; pr(f'   n0 >= {n0lo}: Efficacy {c.eff.min():.3f}..{c.eff.max():.3f}')
    for m, lab in (('eff_fd', 'fully developed'), ('eff_old', 'three-term estimate')):
        pr(f'   {lab}: Efficacy > 1 in {int((s[m] > 1).sum())} of {len(s)} feasible cells')
    best = {int(n): int(g.p.values[np.argmax(g.eff.values)]) for n, g in SF[SF.b == b].groupby('n0')}
    lim = {int(n): int(g.p.max()) for n, g in SF[SF.b == b].groupby('n0')}
    pr('   best feasible p (max Efficacy) by n0:', runs(best))
    pr('   best p = largest feasible p for n0 =', [n for n in best if best[n] == lim[n]], ' best p < largest feasible p for n0 =', [n for n in best if best[n] < lim[n]])
    for n0 in (3, 4, 5, 6, 10, 20, 30):
        r = SF[(SF.b == b) & (SF.n0 == n0)].sort_values('p')
        pr(f'   n0={n0}: feasible p = {r.p.min()}..{r.p.max()};  eff =', f3(r.eff.values), ' gain =', f3(r.gain.values), ' Wt =', f3(r.Wt.values),
           ' r_hot =', np.round(r.r_hot.values, 2), ' hot level =', r.level_hot.values.astype(int))
    r = SF[(SF.b == b) & (SF.n0 == 3)].sort_values('p')
    pr(f'   n0=3: Tm =', np.round(r.Tm.values, 5), ' eff_fd =', f3(r.eff_fd.values), ' eff_old =', f3(r.eff_old.values))
C = SF[SF.p > 0].pivot_table(index=['p', 'n0'], columns='b', values='eff').dropna()
pr(f' b=3 against b=2 on the {len(C)} cells feasible for both: b=3 higher in', [(int(p), int(n)) for (p, n), r in C.iterrows() if r[3] > r[2]][:40])
for p in (1, 2):
    c = C.loc[p] if p in C.index.get_level_values(0) else None
    if c is not None: pr(f'   p={p}: b=3 higher for {int((c[3] > c[2]).sum())} of {len(c)} n0;  n0=3: b=2 {c.loc[3, 2]:.3f}, b=3 {c.loc[3, 3]:.3f}' if 3 in c.index else '')
for b in (2, 3):
    i = SF[(SF.b == b) & (SF.p > 0)].eff.idxmax(); pr(f' b={b}: highest feasible Efficacy {SF.eff[i]:.3f} at p={SF.p[i]}, n0={SF.n0[i]} (gain {SF.gain[i]:.3f}, W~ {SF.Wt[i]:.3f}, d/s {SF.d_over_s[i]:.2f}, L/d {SF.aspect_min[i]:.2f})')

pr('== B. unbranched layouts ==')
u = D[(D.b == 2) & (D.p == 0)].set_index('n0')
for n in (3, 10, 30, 360): pr(f' n0={n}: Theta = {u.theta[n]:.4g}, Tm = {u.Tm[n]:.4g}, W = {u.W[n]:.4g} W, W/W_hp = {u.W[n]/u.W_hp[n]:.3f}, d0 = {u.d0[n]:.4f} m, feasible {bool(u.feasible[n])}')
pr(f' W/W_hp, n0 = 3..30: {(u.W/u.W_hp)[3:30].min():.2f}..{(u.W/u.W_hp)[3:30].max():.2f};  V/(pi R^2 t) = {BASE["V"]/(np.pi*BASE["R"]**2*BASE["t"]):.3g}')

pr('== C. Kendall tau between the metrics (feasible, b = 2,3; p = 0..10; n0 = 3..30) ==')
kt = lambda a, b_: kendalltau(a, b_).statistic
pr(' zeta-eff %.2f | Psi-eff %.2f | Psi-Psit %.2f | eff-Psit %.2f' % (kt(SF.zeta, SF.eff), kt(SF.psi, SF.eff), kt(SF.psi, SF.psit), kt(SF.eff, SF.psit)))
b_ = SF[SF.p > 0]; pr(f' Svt over feasible branched designs: {b_.Svt.min():.2f}..{b_.Svt.max():.2f};  psit > 1 in {int((b_.psit > 1).sum())} of {len(b_)}')

pr('== D. Svelteness (feasible, n0 = 3..30) ==')
pr(f' Sv of the unbranched layout {SF[SF.p == 0].Sv.iloc[0]:.3f};  branched {b_.Sv.min():.2f}..{b_.Sv.max():.2f}')
rs = []
for (b, p), g in b_.groupby(['b', 'p']):
    if len(g) >= 4: rs.append([b, p, len(g), spearmanr(g.Sv, g.n0).statistic, spearmanr(g.eff, g.Sv).statistic])
rs = np.array(rs); pr(' per (b, p) with at least 4 feasible n0 (%d curves): Spearman Sv-n0 %.3f..%.3f; eff-Sv %.3f..%.3f' % (len(rs), rs[:, 3].min(), rs[:, 3].max(), rs[:, 4].min(), rs[:, 4].max()))
for r in rs: pr('   b=%d p=%d (%d n0): Sv-n0 %.2f, eff-Sv %.2f' % tuple(r))
pr(f' over all feasible branched designs: Spearman eff-Sv {spearmanr(b_.eff, b_.Sv).statistic:.2f}')
a_ = S[S.p > 0]; pr(f' all branched designs (n0 <= 30): Sv {a_.Sv.min():.2f}..{a_.Sv.max():.2f}; Spearman eff-Sv {spearmanr(a_.eff, a_.Sv).statistic:.2f}; Sv of feasible vs infeasible, median {a_[a_.both].Sv.median():.2f} vs {a_[~a_.both].Sv.median():.2f}')

pr('== E. n0 = 30..360 (feasible) ==')
for b in (2, 3):
    s = F[(F.b == b) & (F.p > 0) & (F.n0 > 30)]
    if len(s): pr(f' b={b}: n0 > 30: {len(s)} feasible designs, p = {sorted(s.p.unique().tolist())}, Efficacy {s.eff.min():.3f}..{s.eff.max():.3f}, largest n0 {int(s.n0.max())}')
    else: pr(f' b={b}: no feasible branched design beyond n0 = 30')

pr('== F. packing criterion A0/(pi R^2) <= 0.1 (secondary check) ==')
pr(f' all designs: max {D.A0.max():.4f};  feasible designs: max {F.A0.max():.4f};  feasible designs it removes: {int((F.A0 > 0.1).sum())}')

pr('== G. staged filter at the baseline (b = 2,3; n0 = 3..360) ==')
B = D[D.p > 0]; fe = B[B.both]; adm = fe[fe.eff > 1]; a = adm.eff/adm.eff.max()
pr(f' branched designs: {len(B)}; feasible: {len(fe)}; admissible (eff > 1): {len(adm)}; bandwidth 5 %: {(a >= 0.95).sum()}, 10 %: {(a >= 0.9).sum()}, 20 %: {(a >= 0.8).sum()}, 50 %: {(a >= 0.5).sum()}')
pr(' within 10 %:', adm[a >= 0.9][['b', 'p', 'n0']].astype(int).values.tolist())
pr(' within 20 %:', adm[a >= 0.8][['b', 'p', 'n0']].astype(int).values.tolist())

pr('== H. hot spot (feasible) ==')
for b in (2, 3):
    s = SF[SF.b == b]; pr(f' b={b}: share of feasible designs with interior hot spot (r_hot < 0.95) by p:', [round(float((s[s.p == p].r_hot < 0.95).mean()), 2) if (s.p == p).any() else None for p in range(0, 11)])

pr('== I. sensitivity of the geometric limit to the thresholds (b = 2,3; n0 = 3..30) ==')
for lab, kw in (('L/d >= 1, no wall (rule of the paper)', {}), ('L/d >= 2', dict(min_aspect=2.0)), ('wall 0.1 d', dict(wall_rel=0.1)), ('L/d >= 2 and wall 0.1 d', dict(min_aspect=2.0, wall_rel=0.1))):
    T = tag(S[S.p > 0][['b', 'p', 'n0', 'eff']].copy(), lambda r: BASE, **kw)
    lims = {b: {n: p_max(b, n, BASE, **kw) for n in (3, 4, 5, 10, 20, 30)} for b in (2, 3)}
    pr(f' {lab}: feasible cells b=2 {int(T[T.b == 2].both.sum())}, b=3 {int(T[T.b == 3].both.sum())};  Efficacy > 1 among them {100*(T[T.both].eff > 1).mean():.1f} %;  largest p for n0 = 3,4,5,10,20,30: b=2 {list(lims[2].values())}, b=3 {list(lims[3].values())}')

pr('== J. geometric limit against V/R^3 (largest feasible p; n0 = 3..30) ==')
for b in (2, 3):
    for vr in (0.001, 0.003, 0.01, 0.03, 0.1):
        P = dict(BASE, V=vr*BASE['R']**3); lim = {n: p_max(b, n, P) for n in range(3, 31)}
        pr(f' b={b} V/R^3={vr:g}: feasible branched cells {sum(ok(b, p, n, P) for n in range(3, 31) for p in range(1, 11))} of 280; ', runs(lim))
out.close()
