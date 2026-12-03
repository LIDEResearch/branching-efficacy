"""Hydraulics: Hagen-Poiseuille design (volume constraint, diameters) and pumping power with developing flow.

Design: V = (pi/4) n0 d0^2 g R  ->  d0;  mdot = (pi/4) Re mu d0 n0  (Re in the initial channels).
Pumping power: sum over all channels of mdot_c dp_c/rho, with dp_c = dp_HP f_app Re/16 and the apparent Fanning
friction factor of Shah (1978) for the hydrodynamic entrance region of a circular duct,
    f_app Re = 3.44/sqrt(x+) + (1.25/(4 x+) + 16 - 3.44/sqrt(x+))/(1 + 0.000212/x+^2),   x+ = L/(d Re_c).
(Shah 1978, Eq. (8) with K(inf) = 1.25, f Re = 16 and C = 0.000212 of his Table 1; within 1.9 % of the numerical solutions for
x+ > 0.00022). The flow is taken to redevelop after every branching (retained by Alharbi et al. 2003 after 3-D simulations);
junction losses are not included."""
import numpy as np
from .geometry import channels

def fapp_Re(xplus):
    xplus = np.asarray(xplus, float); s = 3.44/np.sqrt(xplus)
    return s + (1.25/(4*xplus) + 16.0 - s)/(1.0 + 0.000212/xplus**2)

def design(geo, P):
    b, n0 = geo['b'], geo['n0']; g = geo['g']*P['R']
    d0 = np.sqrt(4*P['V']/(n0*np.pi*g)); mdot = 0.25*P['Re']*P['mu']*np.pi*d0*n0
    W_hp = 0.0; W_dev = 0.0; cls = []
    for (i, kind, L, d, num) in channels(geo):
        Lc = L*P['R']; dc = d*d0; mc = mdot/(n0*b**i); Re_c = 4*mc/(np.pi*P['mu']*dc)
        dp_hp = 128*P['mu']*Lc*mc/(np.pi*P['rho']*dc**4)
        fr = float(fapp_Re(Lc/(dc*Re_c)))/16.0
        W_hp += n0*num*mc*dp_hp/P['rho']; W_dev += n0*num*mc*dp_hp*fr/P['rho']
        cls.append(dict(level=i, kind=kind, L=Lc, d=dc, Re=Re_c, mdot=mc, fratio=fr))
    return dict(d0=d0, mdot=mdot, W_hp=W_hp, W=W_dev, classes=cls, g=g)
