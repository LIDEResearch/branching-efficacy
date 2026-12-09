"""Worked example of the technical annex: every intermediate quantity of one design (baseline V/R^3 = 0.01, b = 2, n0 = 3, p = 3: the feasible design with the highest Efficacy)
and of its unbranched reference. Usage: python3 worked_example.py  -> results/worked_example.txt"""
import sys; sys.path.insert(0, '.')
import numpy as np
from mbrsfs import BASE
from mbrsfs.geometry import geometry, svelteness, channels, feasibility
from mbrsfs.hydraulics import design
from mbrsfs.thermal import solve, mesh, nu_developing
from mbrsfs.metrics import evaluate
out = open('results/worked_example.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s + '\n')
P = dict(BASE); b, n0 = 2, 3
for p in (3, 0):
    pr(f'===== b = {b}, n0 = {n0}, p = {p} =====')
    g = geometry(b, p, n0); h = design(g, P)
    pr('alpha_i [deg]      :', np.round(np.degrees(g['alpha']), 3))
    pr('level radii R_i/R  :', np.round(g['R'], 5)); pr('lengths Lo_i/R     :', np.round(g['Lo'], 5))
    pr('diameters d_i/d0   :', np.round(g['do'], 5)); pr('objective g        :', round(g['g'], 5))
    pr('d0 [m]             :', round(h['d0'], 5), '  mdot [kg/s]:', round(h['mdot'], 6))
    fe = feasibility(g, h['d0'], P['R'], P['t'])
    pr('feasibility        :', 'feasible' if fe['ok'] else 'NOT feasible: ' + '; '.join(fe['reasons']))
    pr('  d_i/s_i at R_i   :', np.round(fe['d_over_s'], 3), '  L/d:', np.round(fe['aspect'], 3), '  4(t/s_p)^2 = %.2e' % fe['thin'])
    for c in h['classes']:
        pr('  level %d: L = %.4f m, d = %.4f m, Re = %.1f, x+ = L/(d Re) = %.5f, f_app/f_fd = %.3f' % (c['level'], c['L'], c['d'], c['Re'], c['L']/(c['d']*c['Re']), c['fratio']))
    pr('W_HP [W]           : %.4e   W (developing) [W]: %.4e' % (h['W_hp'], h['W']))
    kt = P['k']*P['t']; M = h['mdot']*P['cp']/kt; Pr = P['mu']*P['cp']/P['kf']
    pr('M                  :', round(M, 2), '  Pr:', round(Pr, 3), '  Lambda (Nu = 4.364):', round(np.pi*4.364*P['kf']*P['R']/kt, 3))
    for c in h['classes']:
        xs = c['L']/(c['d']*c['Re']*Pr); pr('  level %d: x* at the end = %.5f, Nu there = %.2f' % (c['level'], xs, nu_developing(xs, Pr)))
    m = mesh(b, p, n0); r = solve(b, p, n0, h, P)
    pr('mesh               : %d nodes, %d triangles, %d channel edges' % (len(m['X']), len(m['tri']), len(m['ea'])))
    pr('T~m                : %.5f at r/R = %.3f, theta = %.1f deg (level %d);  T~f,out = %.5f (1/M = %.5f)' % (r['Tm'], r['r_hot'], np.degrees(r['th_hot']), r['level_hot'], r['Tf_out'], 1/M))
    pr('many-channel est.  : %.5f' % (1/M + 2/(n0*b**p*np.pi*4.364*P['kf']*P['R']/kt) + np.pi/(2*(n0*b**p)**2)))
    pr('Sv                 :', round(svelteness(g, P['R'], P['V']), 4))
o = evaluate(b, 3, n0, P)
pr('===== metrics ====='); pr('thermal gain = %.3f, pumping-power ratio = %.3f, Efficacy = %.3f, Sv~ = %.3f' % (o['eff']*o['Wt'], o['Wt'], o['eff'], o['Svt']))
out.close()
