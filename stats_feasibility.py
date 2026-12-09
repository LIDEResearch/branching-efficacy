"""Geometric feasibility applied to the three data sets, and every number that the paper quotes for the feasible designs.
-> results/stats_feasibility.txt
A design is feasible when its tree and its unbranched reference can be built (mbrsfs.geometry.feasibility): neighbouring channels do
not overlap (d <= s at the end of every level) and every channel is at least LD_MIN diameters long (L/d >= LD_MIN). The verdict
depends on b, p, n0 and V/R^3 only, so it is computed here from the geometry and needs no column of the result files.
tag(D) adds to a data frame with the columns b, p, n0, eff, Wt (and V, R when the constraints vary from row to row) the columns
feas (feasible design and reference), overlap (some level overlaps, design or reference), LD and LDref (smallest L/d of the design
and of its reference) and gain."""
import sys; sys.path.insert(0, '.')
from functools import lru_cache
import numpy as np, pandas as pd
from mbrsfs import BASE
from mbrsfs.geometry import LD_MIN
from mbrsfs.feasible import check

@lru_cache(maxsize=None)
def _verdict(b, p, n0, vr3, ldmin):
    f = check(b, p, n0, dict(R=1.0, V=vr3, t=None), min_aspect=ldmin)
    return bool(f['ok']), bool(f['overlap'].any()), float(f['aspect_min'])

def tag(D, ldmin=LD_MIN):
    D = D.copy(); vr3 = (D.V/D.R**3).to_numpy() if {'V', 'R'} <= set(D.columns) else np.full(len(D), BASE['V']/BASE['R']**3)
    rows = [(_verdict(int(b), int(p), int(n), float(v), ldmin), _verdict(int(b), 0, int(n), float(v), ldmin))
            for b, p, n, v in zip(D.b, D.p, D.n0, vr3)]
    D['feas'] = [d[0] and r[0] for d, r in rows]; D['overlap'] = [d[1] or r[1] for d, r in rows]
    D['LD'] = [d[2] for d, r in rows]; D['LDref'] = [r[2] for d, r in rows]; D['gain'] = D.eff*D.Wt; return D
def load_det():
    return tag(pd.concat([pd.read_csv(f'results/deterministic_b{b}.csv') for b in (2, 3)], ignore_index=True))
def load_mc(N=100000):
    z = np.load(f'results/mc_N{N}.npz', allow_pickle=True); T = pd.DataFrame(z['outputs'], columns=list(z['output_names']))
    for k, c in enumerate(z['input_names']):
        if c not in T: T[c] = z['inputs'][:, k]
    T = tag(T); T.attrs['draws'] = int(z['draws']) if 'draws' in z.files else (len(z['candidates']) if 'candidates' in z.files else len(T)); return T
if __name__ == '__main__':
    out = open('results/stats_feasibility.txt', 'w')
    def pr(*a):
        s = ' '.join(str(x) for x in a); print(s); out.write(s + '\n')
    r2 = lambda v: [round(float(x), 2) for x in v]
    D = load_det(); S = D[(D.n0 <= 30) & (D.p > 0)]
    pr('== A. baseline maps (n0 = 3..30, p = 1..10): feasibility and Branching Efficacy ==')
    for b in (2, 3):
        s = S[S.b == b]; f = s[s.feas]
        pr(f' b={b}: feasible cells {len(f)} of {len(s)}; eff > 1 in {(s.eff > 1).sum()} cells, of which feasible {(f.eff > 1).sum()}; feasible with eff <= 1: {(f.eff <= 1).sum()}')
        pr(f'   deepest feasible level per n0 (3..30):', [int(g[g.feas].p.max()) if g.feas.any() else 0 for n, g in s.groupby('n0')])
        i = f.eff.idxmax(); pr(f'   highest feasible Efficacy {f.eff[i]:.3f} at p={int(f.p[i])}, n0={int(f.n0[i])} (gain {f.gain[i]:.2f}, Wt {f.Wt[i]:.2f}, L/d {f.LD[i]:.2f}); highest of all cells {s.eff.max():.3f} at p={int(s.p[s.eff.idxmax()])}, n0={int(s.n0[s.eff.idxmax()])}')
        pr(f'   feasible: Efficacy range {f.eff.min():.2f}..{f.eff.max():.2f}; gain {f.gain.min():.2f}..{f.gain.max():.2f}; Wt {f.Wt.min():.2f}..{f.Wt.max():.2f}; Efficacy > 1.5 only for n0 <= {int(f[f.eff > 1.5].n0.max())}; for n0 >= 20: {f[f.n0 >= 20].eff.min():.2f}..{f[f.n0 >= 20].eff.max():.2f}')
        best = {int(n): int(g.loc[g.eff.idxmax()].p) for n, g in f.groupby('n0')}; pr(f'   best feasible level per n0:', best)
        for n0 in (3, 4, 5, 6, 10, 20, 30):
            g = D[(D.b == b) & (D.n0 == n0)].sort_values('p'); pr(f'   n0={n0}: p feasible up to {int(g[g.feas].p.max())}; L/d {r2(g.LD)}; eff {r2(g.eff)}; gain {r2(g.gain)}; Wt {r2(g.Wt)}')
    c = S.pivot_table(index=['p', 'n0'], columns='b', values=['eff', 'feas']); both = c[(c[('feas', 2)] == 1) & (c[('feas', 3)] == 1)]
    pr(f' cells feasible for both b: {len(both)}; b=3 more efficacious in {(both[("eff", 3)] > both[("eff", 2)]).sum()} of them; by level:', {int(p): (int((g[("eff", 3)] > g[("eff", 2)]).sum()), len(g)) for p, g in both.groupby(level=0)})
    A = D[D.p > 0]; pr(f' full sweep (b = 2,3; n0 = 3..360; p = 1..10): feasible {A.feas.sum()} of {len(A)} ({100*A.feas.mean():.1f} %); largest feasible n0 per p (b=2):', {int(p): int(g[g.feas].n0.max()) for p, g in A[A.b == 2].groupby('p') if g.feas.any()})
    pr(f'   feasible and n0 > 30: Efficacy {A[A.feas & (A.n0 > 30)].eff.min():.2f}..{A[A.feas & (A.n0 > 30)].eff.max():.2f}; packing A0 over the sweep {D.A0.min():.4f}..{D.A0.max():.4f}; feasible designs with A0 > 0.1: {int((D.feas & (D.A0 > 0.1)).sum())}')
    pr(' sensitivity to the minimum L/d (b=2 / b=3 feasible cells of 280; highest feasible Efficacy):')
    for m in (0.5, 1.0, 2.0):
        Dm = tag(D, m); Sm = Dm[(Dm.n0 <= 30) & (Dm.p > 0) & Dm.feas]; pr(f'   L/d >= {m}: {int((Sm.b == 2).sum())} / {int((Sm.b == 3).sum())}; max eff b=2 {Sm[Sm.b == 2].eff.max():.2f} (p={int(Sm.p[Sm[Sm.b == 2].eff.idxmax()])}, n0={int(Sm.n0[Sm[Sm.b == 2].eff.idxmax()])}), b=3 {Sm[Sm.b == 3].eff.max():.2f} (p={int(Sm.p[Sm[Sm.b == 3].eff.idxmax()])}, n0={int(Sm.n0[Sm[Sm.b == 3].eff.idxmax()])})')
    pr('== B. staged filter at the baseline (b = 2,3; n0 = 3..360) ==')
    adm = A[A.feas & (A.eff > 1)]; a = adm.eff/adm.eff.max()
    pr(f' branched {len(A)}; feasible {A.feas.sum()}; feasible and eff > 1: {len(adm)}; within 20/10/5 % of the best: {[int((a >= 1-e).sum()) for e in (.2, .1, .05)]}')
    for e in (.2, .1, .05): pr(f'   {int(e*100)} %:', adm[a >= 1-e][['b', 'p', 'n0']].astype(int).values.tolist())
    try:
        Th = tag(pd.read_csv('results/thickness_paper.csv')); pr('== C. coupled scaling ==')
        for t in sorted(Th.t.unique()):
            g = Th[np.isclose(Th.t, t) & (Th.n0 <= 30) & (Th.p > 0)]; f = g[g.feas]; n3 = Th[np.isclose(Th.t, t) & (Th.n0 == 3)].sort_values('p')
            adm = f[f.eff > 1]; a = adm.eff/adm.eff.max() if len(adm) else adm.eff
            pr(f' t={t*1e6:g} um: feasible cells {len(f)} of {len(g)}; eff > 1 among feasible {len(adm)}; n0=3 feasible up to p={int(n3[n3.feas].p.max())}; eff(n0=3, p=0..10) {r2(n3.eff)}; M(n0=3,p=0) {n3.M.iloc[0]:.4g}; kept 20/10/5 %: {[int((a >= 1-e).sum()) for e in (.2, .1, .05)]}')
            if len(f): pr(f'    feasible: eff {f.eff.min():.2f}..{f.eff.max():.2f} (max at p={int(f.p[f.eff.idxmax()])}, n0={int(f.n0[f.eff.idxmax()])}); gain {f.gain.min():.2f}..{f.gain.max():.2f}; share gain < 1: {100*(f.gain < 1).mean():.0f} %')
    except FileNotFoundError: pr('== C. coupled scaling: no data ==')
    try:
        T = load_mc(); br = T[T.p > 0]; pr('== D. Monte Carlo (N = 1e5 feasible designs) ==')
        pr(f' draws {T.attrs["draws"]}; acceptance {100*len(T)/T.attrs["draws"]:.1f} %; all feasible: {bool(T.feas.all())}; branched {len(br)}, unbranched {len(T)-len(br)}')
        pr(f' designs per level p = 0..6:', T.groupby('p').size().astype(int).tolist(), '; per n0 (3, 4, 5, 10, 20, 30):', T.groupby('n0').size().loc[[3, 4, 5, 10, 20, 30]].astype(int).tolist())
        pr(f' packing (secondary): A0 > 0.1 in {100*(T.A0 > 0.1).mean():.1f} % of the sample, A0 > 1 in {100*(T.A0 > 1).mean():.2f} %; A0 <= 0.1: {int((T.A0 <= 0.1).sum())} designs, of which branched {int(((T.A0 <= 0.1) & (T.p > 0)).sum())}')
        for name, s in (('all branched', br), ('branched with A0 <= 0.1', br[br.A0 <= 0.1])):
            pr(f' {name}: eff > 1 in {100*(s.eff > 1).mean():.1f} %; median {s.eff.median():.3f} (Q1 {s.eff.quantile(.25):.3f}, Q3 {s.eff.quantile(.75):.3f}); mean {s.eff.mean():.3f}; min {s.eff.min():.3f}; max {s.eff.max():.3f}; eff > 2 in {100*(s.eff > 2).mean():.1f} %; gain median {s.gain.median():.2f}, max {s.gain.max():.1f}, min {s.gain.min():.2f}; Wt median {s.Wt.median():.2f}, max {s.Wt.max():.2f}')
        pr(f' d0 > t in {100*(T.d0 > T.t).mean():.1f} % of the sample; V/(pi R^2 t): {(T.V/(np.pi*T.R**2*T.t)).min():.3g}..{(T.V/(np.pi*T.R**2*T.t)).max():.3g}, median {(T.V/(np.pi*T.R**2*T.t)).median():.4g}; M min {T.M.min():.3g}, median {T.M.median():.3g}; W/W_hp of unbranched: median {(T[T.p == 0].W/T[T.p == 0].W_hp).median():.2f} (Q1 {(T[T.p == 0].W/T[T.p == 0].W_hp).quantile(.25):.2f}, Q3 {(T[T.p == 0].W/T[T.p == 0].W_hp).quantile(.75):.2f})')
        g = br.groupby('p'); pr(' by level p = 1..6: median eff', r2(g.eff.median()), '; share > 1 (%)', [round(100*float(v)) for v in g.eff.apply(lambda v: (v > 1).mean())], '; median gain', r2(g.gain.median()), '; median Wt', r2(g.Wt.median()), '; max eff', r2(g.eff.max()), '; max gain', r2(g.gain.max()))
        pr(' Sv median p=0:', round(float(T[T.p == 0].Sv.median()), 2), ' p=1:', round(float(T[T.p == 1].Sv.median()), 2), ' branched:', round(float(br.Sv.median()), 2))
        for lo, hi in ((3, 5), (6, 10), (11, 20), (21, 30)): s = br[(br.n0 >= lo) & (br.n0 <= hi)]; pr(f' n0 = {lo}-{hi}: median eff {s.eff.median():.2f}; share > 1 {100*(s.eff > 1).mean():.0f} %; designs {len(s)}')
        cm = br.groupby(['p', 'n0']).eff; pr(f' cells (p, n0) with designs: {cm.ngroups} of 168; median designs per cell {int(cm.size().median())}, min {int(cm.size().min())}; cells with median eff > 1.5: n0 <= {int(cm.median()[cm.median() > 1.5].index.get_level_values(1).max())}')
        gm = br.groupby(['p', 'n0']).eff.transform('mean'); pr(f' share of the variance of eff explained by the (p, n0) cell means: {100*(1-((br.eff-gm)**2).sum()/((br.eff-br.eff.mean())**2).sum()):.1f} %')
        for n0 in (3, 4, 5): pr(f' n0={n0}: median eff by p', r2(br[br.n0 == n0].groupby('p').eff.median()), ' designs', br[br.n0 == n0].groupby('p').size().astype(int).tolist())
        top = br[br.eff >= br.eff.quantile(.99)]; pr(f' top 1 % (eff > {br.eff.quantile(.99):.2f}): p in {sorted(top.p.unique().astype(int).tolist())}, n0 in {sorted(top.n0.unique().astype(int).tolist())}')
        adm = br[br.eff > 1]; a = adm.eff/adm.eff.max(); pr(f' staged filter: branched {len(br)}; eff > 1: {len(adm)} ({100*len(adm)/len(T):.1f} % of the sample), cells {adm.groupby(["p", "n0"]).ngroups}; within 20/10/5 %: {[int((a >= 1-e).sum()) for e in (.2, .1, .05)]}; 10 %: n0 {sorted(adm[a >= .9].n0.unique().astype(int).tolist())}, p {sorted(adm[a >= .9].p.unique().astype(int).tolist())}')
    except FileNotFoundError: pr('== D. Monte Carlo: no data ==')
    out.close()
