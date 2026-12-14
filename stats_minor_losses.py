"""Minor losses against friction, and their effect on Branching Efficacy (paper, Section 2.1) -> results/stats_minor_losses.txt
The model counts friction only (Shah apparent friction, junction losses neglected). Here minor losses are added afterwards, on 2e4
branched designs of the Monte Carlo sample (seed 0), for the design and for its unbranched reference alike:
  entrance K_in = 0.5 at the inlet velocity, exit K_out = 1 at the velocity of the last level, and K_j per junction at the velocity
  of the child channels (the reference has no junctions).
At equal inlet Reynolds number the mass flow rate is fixed, so the pumping power scales with the pressure drop, and the corrected
Efficacy is eff (1 + r_ref)/(1 + r), with r the ratio of minor to friction losses along a path."""
import sys
sys.path.insert(0, '.')
import numpy as np
from functools import lru_cache
from mbrsfs import BASE
from mbrsfs.geometry import geometry
from mbrsfs.hydraulics import design

K_IN, K_OUT, K_J = 0.5, 1.0, (0.5, 1.0, 1.5)
NSUB, SEED = 20000, 0
G = lru_cache(maxsize=None)(lambda b, p, n0: geometry(b, p, n0))
rho, mu = BASE['rho'], BASE['mu']

def path(p, n0, P, b=2):
    """Mean velocity of each level along a path from inlet to rim, and the friction pressure drop along it (Pa)."""
    cl = design(G(b, p, n0), P)['classes']
    u = np.array([4*c['mdot']/(rho*np.pi*c['d']**2) for c in cl])
    fr = sum(128*mu*c['L']*c['mdot']/(np.pi*rho*c['d']**4)*c['fratio'] for c in cl)
    return u, fr

def ratio(u, fr, kj):
    """Minor over friction losses along the path."""
    return 0.5*rho*(K_IN*u[0]**2 + K_OUT*u[-1]**2 + kj*np.sum(u[1:]**2))/fr

def baseline():
    """The same estimate on the feasible branched designs of the baseline sweep (b = 2, 3; n0 = 3..360) of Table 1
    -> results/stats_minor_losses_baseline.txt"""
    from stats_feasibility import load_det
    D = load_det(); D = D[D.feas & (D.p > 0)]; P = dict(BASE); out = open('results/stats_minor_losses_baseline.txt', 'w')
    def pr(s):
        print(s); out.write(s + '\n')
    pr(f'{len(D)} feasible branched designs of the baseline sweep (b = 2, 3); K_in = {K_IN}, K_out = {K_OUT}')
    for b in (2, 3, None):
        S = D if b is None else D[D.b == b]; lab = 'all' if b is None else f'b = {b}'
        Pd = [(path(int(p), int(n0), P, int(bb)), path(0, int(n0), P, int(bb))) for bb, p, n0 in zip(S.b, S.p, S.n0)]; e = S.eff.to_numpy()
        rb = np.array([ratio(u, fr, 1.0) for (u, fr), _ in Pd]); rr = np.array([ratio(u, fr, 0.0) for _, (u, fr) in Pd])
        pr(f' {lab}: n = {len(S)}; minor/friction with K_j = 1: branched median {np.median(rb):.2f} (<= 0.1 in {100*(rb <= .1).mean():.0f} %),'
           f' unbranched reference median {np.median(rr):.2f}; without minor losses: eff > 1 in {100*(e > 1).mean():.1f} %, median {np.median(e):.3f}, max {e.max():.3f}')
        for kj in K_J:
            c = np.array([(1 + ratio(ur, frr, 0.0))/(1 + ratio(u, fr, kj)) for (u, fr), (ur, frr) in Pd]); ec = e*c
            pr(f'   K_j = {kj}: eff > 1 in {100*(ec > 1).mean():.1f} %, median {np.median(ec):.3f} (change {100*(np.median(ec)/np.median(e) - 1):+.1f} %),'
               f' max {ec.max():.3f} (change {100*(ec.max()/e.max() - 1):+.1f} %)')
    out.close()

if __name__ == '__main__' and '--baseline' in sys.argv:
    baseline()
elif __name__ == '__main__':
    z = np.load('results/mc_N100000.npz', allow_pickle=True); X = z['inputs']
    I = [str(c) for c in z['input_names']]; O = [str(c) for c in z['output_names']]
    col = {c: X[:, I.index(c)] for c in ('p', 'n0', 'V', 'R', 't', 'Re')}; eff = z['outputs'][:, O.index('eff')]
    idx = np.random.default_rng(SEED).choice(np.flatnonzero(col['p'] > 0), NSUB, replace=False)
    D = []
    for i in idx:
        P = dict(BASE, V=col['V'][i], R=col['R'][i], t=col['t'][i], Re=col['Re'][i]); n0 = int(col['n0'][i])
        D.append((path(int(col['p'][i]), n0, P), path(0, n0, P)))
    e = eff[idx]; out = open('results/stats_minor_losses.txt', 'w')
    def pr(s):
        print(s); out.write(s + '\n')
    rb = np.array([ratio(u, fr, 1.0) for (u, fr), _ in D]); rr = np.array([ratio(u, fr, 0.0) for _, (u, fr) in D])
    pr(f'{NSUB} branched designs of results/mc_N100000.npz (seed {SEED}); K_in = {K_IN}, K_out = {K_OUT}')
    pr(f' minor/friction with K_j = 1: branched median {np.median(rb):.2f} (<= 0.1 in {100*(rb <= .1).mean():.0f} %),'
       f' unbranched reference median {np.median(rr):.2f} (<= 0.1 in {100*(rr <= .1).mean():.0f} %)')
    pr(f' without minor losses (model): eff > 1 in {100*(e > 1).mean():.1f} %, median {np.median(e):.3f}')
    for kj in K_J:
        c = np.array([(1 + ratio(ur, frr, 0.0))/(1 + ratio(u, fr, kj)) for (u, fr), (ur, frr) in D]); ec = e*c
        pr(f' K_j = {kj}: eff > 1 in {100*(ec > 1).mean():.1f} %, median {np.median(ec):.3f} (change {100*(np.median(ec)/np.median(e) - 1):+.1f} %)')
    out.close()
