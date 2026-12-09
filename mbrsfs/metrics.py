"""Performance and performance-geometry metrics of one design and of its unbranched reference.

Theta = 1/T~m;  W~ = W(p)/W(p = 0, same n0 and constraints);  zeta = Theta/W~;
Efficacy = zeta/zeta_ref = (Theta/Theta_ref)/W~;  Sv~ = Sv/Sv_ref;  Psi = zeta Sv~;  Psi~ = Efficacy Sv~;
The column zeta2024 = Theta/(W/W_W), W_W = (k t/(rho cp))^2 mu R^3/V^2, is kept in the data files but is not used in the paper."""
import numpy as np
from .geometry import geometry, svelteness, feasibility
from .hydraulics import design
from .thermal import solve

def evaluate(b, p, n0, P, nu='developing', friction='developing', ref=None, **kw):
    """Returns a dict of outputs. `ref`: output of a previous call for (b, 0, n0, P) (saves one solve)."""
    geo = geometry(b, p, n0); hyd = design(geo, P); th = solve(b, p, n0, hyd, P, nu=nu, **kw)
    W = hyd['W'] if friction == 'developing' else hyd['W_hp']
    out = dict(b=b, p=p, n0=n0, Tm=th['Tm'], W=W, W_hp=hyd['W_hp'], Sv=svelteness(geo, P['R'], P['V']), d0=hyd['d0'], mdot=hyd['mdot'],
               r_hot=th['r_hot'], level_hot=th['level_hot'], resolved=th['resolved'], M=hyd['mdot']*P['cp']/(P['k']*P['t']),
               A0=n0*np.pi*hyd['d0']**2/4/(np.pi*P['R']**2))
    fe = feasibility(geo, hyd['d0'], P['R'], P['t'])                 # geometric feasibility (not part of COLS: added to files post hoc)
    out.update(feasible=fe['ok'], d_over_s=fe['d_over_s_max'], aspect_min=fe['aspect_min'], thin=fe['thin'], infeasible_why=fe['reasons'])
    if p == 0: ref = out
    elif ref is None: ref = evaluate(b, 0, n0, P, nu=nu, friction=friction, **kw)
    out['ref_ok'] = ref['feasible']
    Wt = W/ref['W']; out['Wt'] = Wt; out['theta'] = 1/out['Tm']; out['zeta'] = out['theta']/Wt
    out['eff'] = out['zeta']*ref['Tm']; out['Svt'] = out['Sv']/ref['Sv']; out['psi'] = out['zeta']*out['Svt']; out['psit'] = out['eff']*out['Svt']
    WW = (P['k']*P['t']/(P['rho']*P['cp']))**2*P['mu']*P['R']**3/P['V']**2
    out['zeta2024'] = out['theta']*WW/W
    return out

def legacy(b, p, n0, P, Nu=4.36):
    """Three-term estimate of the earlier papers (2023, 2024, thesis): T~m = kt/(mdot cp) + kt/(pi Nu kf L_p) + 2 pi/(n0 b^p)^2,
    Hagen-Poiseuille pumping power. Kept to reproduce the previously published values."""
    def one(pp):
        geo = geometry(b, pp, n0); hyd = design(geo, P); kt = P['k']*P['t']
        Tm = kt/(hyd['mdot']*P['cp']) + kt/(np.pi*Nu*P['kf']*geo['Lo'][pp]*P['R']) + 2*np.pi/(n0*b**pp)**2
        return Tm, hyd['W_hp']
    Tm, W = one(p); Tm0, W0 = one(0)
    return dict(Tm=Tm, Wt=W/W0, zeta=(1/Tm)/(W/W0), eff=(Tm0/Tm)/(W/W0))

COLS = ['b', 'p', 'n0', 'Tm', 'W', 'W_hp', 'Wt', 'theta', 'zeta', 'eff', 'Sv', 'Svt', 'psi', 'psit', 'zeta2024', 'd0', 'mdot', 'M', 'A0', 'r_hot', 'level_hot', 'resolved']
def row(o): return [float(o[c]) for c in COLS]
FEAS_COLS = ['feasible', 'ref_ok', 'd_over_s', 'aspect_min', 'thin']     # appended to the deterministic and thickness files
def frow(o): return [int(o['feasible']), int(o['ref_ok'])] + [float(o[c]) for c in FEAS_COLS[2:]]
