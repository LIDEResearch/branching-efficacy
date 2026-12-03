"""Verification of the conjugate thermal model (results/verification.txt).
1. Mesh convergence of T~m (baseline, developing flow).
2. Energy balance: the streams leave with the heat imposed on the plate (T~f,out -> 1/M when all streams are equal).
3. Wechsatol, Lorente & Bejan (2003), Fig. 2: radial channels, M = 90, no wall resistance; values digitised from
   the figure at 300 dpi (reading uncertainty about 2 %).
4. Many-channel limit: T~m - 1/M -> pi/(2 n0^2) (radial, no wall resistance, large M).
5. Sub-grid closure for unresolved outer levels: full resolution against truncated resolution."""
import sys, numpy as np
sys.path.insert(0, '.')
from mbrsfs import BASE
from mbrsfs.geometry import geometry
from mbrsfs.hydraulics import design
from mbrsfs.thermal import solve
from verify_polar_fv import polar_fv
out = open('results/verification.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s+'\n')
pr('1. mesh convergence (T~m; k_res = mesh edges per half-spacing between channels)')
for (b, p, n0) in [(2, 0, 3), (2, 1, 3), (2, 3, 3), (2, 6, 3), (3, 2, 3), (2, 2, 10)]:
    g = geometry(b, p, n0); h = design(g, BASE); v = [solve(b, p, n0, h, BASE, k_res=k) for k in (4, 8, 12)]
    pr(f'   b={b} p={p} n0={n0:2d}:  k=4: {v[0]["Tm"]:.5f} ({v[0]["nodes"]} nodes)   k=8: {v[1]["Tm"]:.5f}   k=12: {v[2]["Tm"]:.5f} ({v[2]["nodes"]} nodes)   k=4 vs k=12: {100*(v[0]["Tm"]/v[2]["Tm"]-1):+.2f} %')
pr('2. energy balance: T~f at the outlets times M (should be 1)')
for (b, p, n0) in [(2, 0, 3), (2, 2, 5), (3, 1, 4)]:
    g = geometry(b, p, n0); h = design(g, BASE); r = solve(b, p, n0, h, BASE, field=True)
    m = r['mesh']; M = h['mdot']*BASE['cp']/(BASE['k']*BASE['t'])
    lev = m['lev'][m['cid']]; endnodes = [m['ea'][i, 1] for i in range(len(m['ea'])) if lev[i] == p and abs(np.hypot(*m['X'][m['ea'][i, 1]])-1) < 1e-9]
    loc = {n: j for j, n in enumerate(r['chn'])}; wts = np.array([m['w'][m['cid'][i]] for i in range(len(m['ea'])) if lev[i] == p and abs(np.hypot(*m['X'][m['ea'][i, 1]])-1) < 1e-9])
    Tout = np.array([r['Tf'][loc[n]] for n in endnodes]); hub = 1 - 0.02**2
    pr(f'   b={b} p={p} n0={n0}: flow-weighted mean outlet T~f x M = {np.sum(wts*Tout)/np.sum(wts)*M:.4f}  (plate area outside the hub: {hub:.4f})')
pr('3. Wechsatol et al. (2003), Fig. 2, M = 90, radial channels, T~w = T~f')
fig2 = {2: 0.1393, 3: 0.0822, 6: 0.0342, 12: 0.0186, 24: 0.0129}
for n0, v in fig2.items():
    g = geometry(2, 0, n0); P = dict(BASE); h = design(g, P); P['cp'] = BASE['cp']*90/(h['mdot']*BASE['cp']/(BASE['k']*BASE['t'])); r = solve(2, 0, n0, h, P, nu=1e12)
    fv = polar_fv(n0, 90.0)[0]
    pr(f'   n0={n0:2d}: finite elements {r["Tm"]:.4f}   finite volumes (polar, independent code) {fv:.4f}   Fig. 2 {v:.4f}   FE/FV {r["Tm"]/fv:.3f}   FE/Fig. 2 {r["Tm"]/v:.3f}')
pr('4. many-channel limit, radial, isothermal channels: T~m/(pi/(2 n0^2))')
for n0 in (3, 6, 12, 24, 48, 96):
    P = dict(BASE, cp=1e13); r = solve(2, 0, n0, design(geometry(2, 0, n0), P), P, nu=1e12, k_res=8)
    pr(f'   n0={n0:2d}: {r["Tm"]/(np.pi/(2*n0**2)):.3f}   (divided by 2 pi/n0^2: {r["Tm"]/(2*np.pi/n0**2):.3f})')
pr('5. closure for unresolved outer levels (T~m): full against truncated resolution')
for (b, p, n0, pr_) in [(2, 8, 3, 5), (2, 8, 10, 5), (2, 6, 3, 4), (3, 6, 3, 4), (3, 7, 5, 5)]:
    g = geometry(b, p, n0); h = design(g, BASE); full = solve(b, p, n0, h, BASE); tr = solve(b, p, n0, h, BASE, p_res=pr_)
    pr(f'   b={b} p={p} n0={n0:2d}: full {full["Tm"]:.5f} (hot spot in level {full["level_hot"]})   resolved to level {pr_}: {tr["Tm"]:.5f}   difference {100*(tr["Tm"]/full["Tm"]-1):+.1f} %')
out.close()
