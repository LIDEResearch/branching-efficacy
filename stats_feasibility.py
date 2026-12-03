"""Geometric feasibility of the designs of the paper -> results/stats_feasibility.txt

A tree can be built when, at every level, neighbouring channels do not overlap (d <= s at the end of the level) and every channel
is at least as long as it is wide (L >= d); see mbrsfs.geometry.feasibility. Efficacy also needs a buildable reference
(p = 0, same n0 and constraints). Everything here is geometry: the result files are filtered after the fact, nothing is solved again."""
import numpy as np, pandas as pd
from mbrsfs import BASE
from mbrsfs.geometry import geometry, feasibility
from mbrsfs.hydraulics import design
out = open('results/stats_feasibility.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s + '\n')

def feas(b, p, n0, P):
    g = geometry(int(b), int(p), int(n0)); f = feasibility(g, design(g, P)['d0'], P['R'], P['t'])
    return f['ok'], bool(f['overlap'].any()), bool(f['short'].any()), f['d_over_s_max'], f['aspect_min']

def tag(D, P_of):
    """Adds feasible, overlap, short, d_s, LD (this design) and ref_ok (its unbranched reference) to D."""
    rows = [feas(r.b, r.p, r.n0, P_of(r)) for r in D.itertuples()]
    D = D.assign(**dict(zip(['feasible', 'overlap', 'short', 'd_s', 'LD'], map(np.array, zip(*rows)))))
    D['ref_ok'] = [feas(r.b, 0, r.n0, P_of(r))[0] for r in D.itertuples()]
    D['both'] = D.feasible & D.ref_ok; D['gain'] = D.eff*D.Wt; return D

def summary(name, D):
    B = D[D.p > 0]; n = len(B)
    pr(f'\n== {name}: {n} branched designs ==')
    for lab, m in (('A0 <= 0.1 (current packing criterion)', B.A0 <= 0.1), ('no overlap, d <= s', ~B.overlap), ('L >= d', ~B.short),
                   ('feasible (d <= s and L >= d)', B.feasible), ('feasible, reference feasible', B.both), ('feasible, reference feasible, A0 <= 0.1', B.both & (B.A0 <= 0.1))):
        pr(f'  {lab:42s} {int(m.sum()):7d} ({100*m.mean():5.1f} %)')
    pr(f'  overlap only {int((B.overlap & ~B.short).sum())}, too short only {int((B.short & ~B.overlap).sum())}, both {int((B.overlap & B.short).sum())}')
    for lab, m in (('all', np.ones(n, bool)), ('feasible with feasible reference', B.both.values), ('infeasible', ~B.both.values)):
        S = B[m]
        if len(S): pr(f'  {lab:34s} Efficacy > 1: {100*(S.eff > 1).mean():5.1f} %;  median Efficacy {S.eff.median():.3f}, gain {S.gain.median():.3f}, W~ {S.Wt.median():.3f}')
    return B

pr('Feasibility: no overlap (d <= s at the end of every level, s the chord between channel ends) and L >= d for every channel')
DET = {}
for b in (2, 3):
    D = tag(pd.read_csv(f'results/deterministic_b{b}.csv'), lambda r: BASE); DET[b] = D
    B = summary(f'baseline map, b = {b} (n0 x p of the paper)', D)
    R0 = D[D.p == 0]; pr(f'  unbranched references that overlap: n0 >= {int(R0[~R0.feasible].n0.min()) if (~R0.feasible).any() else "none"}')
    pr('  largest feasible p for each n0 (geometric limit on branching; - = none):')
    lim = B[B.feasible].groupby('n0').p.max().reindex(sorted(D.n0.unique()))
    runs = []                                                       # runs of n0 with the same limit
    for k, v in lim.items():
        v = -1 if np.isnan(v) else int(v)
        if runs and runs[-1][2] == v: runs[-1][1] = int(k)
        else: runs.append([int(k), int(k), v])
    pr('    ' + ',  '.join(f'n0 {a}{"" if a == e else f"-{e}"}: {"none" if v < 0 else v}' for a, e, v in runs))
    F = B[B.both].sort_values('eff', ascending=False)
    pr('  highest Efficacy among feasible designs (b, p, n0, Efficacy, gain, W~, d/s, L/d):')
    for r in F.head(5).itertuples(): pr(f'    {int(r.b)} {int(r.p)} {int(r.n0):4d}  {r.eff:.3f}  {r.gain:.3f}  {r.Wt:.3f}  {r.d_s:.2f}  {r.LD:.2f}')
    if len(F): pr(f'  lowest Efficacy among feasible designs: {F.eff.min():.3f} ({int(F.iloc[-1].b)}, {int(F.iloc[-1].p)}, {int(F.iloc[-1].n0)})')

T = pd.read_csv('results/thickness_paper.csv')
T = tag(T, lambda r: dict(BASE, t=r.t)); summary('thickness sweep (thickness_paper.csv)', T)

z = np.load('results/mc_N100000.npz', allow_pickle=True)
M = pd.DataFrame(z['outputs'], columns=list(z['output_names'])); names = list(z['input_names'])
for k, nm in enumerate(names):
    if nm not in ('p', 'n0'): M[nm] = z['inputs'][:, k]
M = tag(M, lambda r: dict(BASE, V=r.V, R=r.R, t=r.t, Re=r.Re)); B = summary('Monte Carlo sample, N = 1e5', M)
pr('  share feasible by p:   ' + '  '.join(f'{int(k)}:{100*v:.0f}%' for k, v in B.groupby('p').both.mean().items()))
pr('  share feasible by n0:  ' + '  '.join(f'{iv}:{100*v:.0f}%' for iv, v in B.groupby(pd.cut(B.n0, [0, 5, 10, 30, 100, 1000])).both.mean().items()))
q = B.V/(np.pi*B.R**2*B.t)
pr('  share feasible by V/(pi R^2 t): ' + '  '.join(f'{iv}:{100*v:.0f}%' for iv, v in B.groupby(pd.qcut(q, 5)).both.mean().items()))
out.close()
