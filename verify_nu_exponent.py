"""Sensitivity to the exponent of the Churchill-Ozoe correlation (Appendix A.2): the form used in the paper (n = 10/3, exponents 5/3
and 3/10, Shah & London) against the one recommended by Churchill and Ozoe (n = 5/2, exponents 5/4 and 2/5), over the feasible
designs of the baseline maps. -> results/verification_nu_exponent.txt"""
import sys; sys.path.insert(0, '.')
import numpy as np
import mbrsfs.thermal as th
from mbrsfs import BASE
from mbrsfs.metrics import evaluate
from stats_feasibility import load_det
def nu_n(n):
    def f(xstar, Pr):
        Gz = np.pi/(4*np.maximum(xstar, 1e-12)); a = 1 + (Gz/55.0)**(10/9)
        return 5.364*a**0.3*(1 + ((Gz/28.8)/(np.sqrt(1 + (Pr/0.0207)**(2/3))*a**0.6))**(n/2))**(1/n) - 1.0
    return f
out = open('results/verification_nu_exponent.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s + '\n')
ref = th.nu_developing; new = nu_n(5/2); xs = np.logspace(-5, 0, 400); Pr = BASE['mu']*BASE['cp']/BASE['kf']
assert np.allclose(nu_n(10/3)(xs, Pr), ref(xs, Pr)); r = new(xs, Pr)/ref(xs, Pr)
pr(f'Nu(n = 5/2)/Nu(n = 10/3) at Pr = {Pr:.2f}: max {r.max():.3f} at x* = {xs[r.argmax()]:.2g}; min {r.min():.3f}')
D = load_det(); S = D[(D.n0 <= 30) & D.feas & (D.p > 0)]; rows = []
for b in (2, 3):
    for n0 in (3, 4, 5, 6, 8, 10, 15, 20, 30):
        th.nu_developing = ref; r0 = evaluate(b, 0, n0, BASE); th.nu_developing = new; r1 = evaluate(b, 0, n0, BASE); rows.append((b, 0, n0, r1['Tm']/r0['Tm']-1, 0.0))
        for p in sorted(S[(S.b == b) & (S.n0 == n0)].p.astype(int)):
            th.nu_developing = ref; o0 = evaluate(b, p, n0, BASE, ref=r0); th.nu_developing = new; o1 = evaluate(b, p, n0, BASE, ref=r1)
            rows.append((b, p, n0, o1['Tm']/o0['Tm']-1, o1['eff']/o0['eff']-1))
th.nu_developing = ref; R = np.array(rows)
pr(f'{len(R)} feasible baseline designs (b = 2, 3; n0 = 3, 4, 5, 6, 8, 10, 15, 20, 30; every feasible p, and p = 0)')
pr(f' T~m changes by {100*R[:, 3].min():.2f} .. {100*R[:, 3].max():.2f} %; median {100*np.median(R[:, 3]):.2f} %')
br = R[R[:, 1] > 0]; pr(f' Branching Efficacy changes by {100*br[:, 4].min():.2f} .. {100*br[:, 4].max():.2f} %; largest |change| {100*np.abs(br[:, 4]).max():.2f} % at (b, p, n0) = {tuple(int(v) for v in br[np.abs(br[:, 4]).argmax(), :3])}')
out.close()
