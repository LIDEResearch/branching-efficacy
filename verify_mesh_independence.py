"""Mesh independence of T~m and Efficacy, and sensitivity to the hub radius (rows 1, 2 and 4 of the table of numerical checks).
Mesh density k = elements across the half-spacing between neighbouring channels (the paper uses k = 4)."""
import sys; sys.path.insert(0, '.')
import numpy as np
from mbrsfs import BASE, thermal
from mbrsfs.metrics import evaluate
out = open('results/verification_mesh.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s + '\n')
pr('1. baseline designs, k = 4 and 8 against 12 (per cent)')
for b, p, n0 in [(2, 1, 3), (2, 3, 3), (2, 6, 3), (2, 10, 3), (3, 2, 3), (3, 6, 3), (2, 2, 10), (2, 3, 30)]:
    v = {}
    for k in (4, 8, 12): r0 = evaluate(b, 0, n0, BASE, k_res=k); v[k] = evaluate(b, p, n0, BASE, k_res=k, ref=r0)
    pr(f'   b={b} p={p} n0={n0}: T~m {[round(100*(v[k]["Tm"]/v[12]["Tm"]-1), 2) for k in (4, 8)]}  Efficacy {[round(100*(v[k]["eff"]/v[12]["eff"]-1), 2) for k in (4, 8)]}')
pr('2. Monte Carlo subsample (every 33rd sample of N = 1e4), k = 4 against 8')
X = np.load('results/mc_N10000.npz', allow_pickle=True)['inputs']; d = []
for i in range(0, 10000, 33):
    p, n0, V, R, t, Re = X[i]; P = dict(BASE, V=V, R=R, t=t, Re=Re)
    d.append(100*(evaluate(2, int(p), int(n0), P, k_res=4)['eff']/evaluate(2, int(p), int(n0), P, k_res=8)['eff'] - 1))
d = np.array(d); pr(f'   {len(d)} samples: Efficacy rms {np.sqrt((d**2).mean()):.2f} %, maximum {np.abs(d).max():.2f} %')
pr('3. hub radius (T~m at p = 0, Efficacy at p = 1 and 3; n0 = 3 then 30)')
for rin in (0.01, 0.02, 0.04):
    thermal.R_IN = rin; thermal.mesh.cache_clear(); o = []
    for n0 in (3, 30):
        r0 = evaluate(2, 0, n0, BASE); o += [r0['Tm']] + [evaluate(2, p, n0, BASE, ref=r0)['eff'] for p in (1, 3)]
    pr(f'   R_in = {rin} R:', np.round(o, 5))
thermal.R_IN = 0.02; thermal.mesh.cache_clear(); out.close()
