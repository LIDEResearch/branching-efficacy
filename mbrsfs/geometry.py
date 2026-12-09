"""Geometry of the MBRSFS (Clemente & Panao, IJHMT 216 (2023) 124568), per unit disc radius.

Level i = 0..p. R[i]: outer radius of level i (R[p] = 1). Lo[i]: length of the outer channels of level i
(Lo[0] = R[0]); Lc[i]: length of the central channel of level i (b = 3 only; equal to R[i] - R[i-1]).
The branching angles follow from minimising the Hagen-Poiseuille objective
    g = sum_i b^(-i/3) Lo_i B_i^(2/3)                              (2023, Eq. 45)
level by level (memory effect).  b = 2: B_i = 2^i, closed form cos(alpha_i) = ghat_{i-1}/2^(i/3).
b = 3: B_i = 3^(i-1) (2 + (Lo_i/Lc_i)^(-3/2)), bounded scalar minimisation.
Diameters (2023, Eqs. 39, 42): do_i = d0 b^(-i/6) B_i^(-1/6) (outer), dc_i = do_i (Lc_i/Lo_i)^(1/4) (central)."""
import numpy as np
from functools import lru_cache
from scipy.optimize import minimize_scalar

@lru_cache(maxsize=None)
def geometry(b, p, n0):
    assert b in (2, 3)
    ghat, alpha, rho, lam = 1.0, [], [], []
    for i in range(1, p+1):
        gam = (b-1)*np.pi/(n0*b**i)                     # branching arc of the outer children
        if b == 2:
            c = 2**(i/3); a = np.arccos(min(ghat/c, 1.0)); a = max(a, gam+1e-9)
            r = np.sin(a-gam)/np.sin(a); l = np.sin(gam)/np.sin(a); ghat = r*ghat + c*l
        else:
            def f(a, ghat=ghat, gam=gam, i=i):
                r = np.sin(a-gam)/np.sin(a); l = np.sin(gam)/np.sin(a); xc = 1.0 - r
                return r*ghat + 3**(-i/3)*l*(3**(i-1)*(2 + (l/xc)**(-1.5)))**(2/3)
            res = minimize_scalar(f, bounds=(gam+1e-6, np.pi/2+gam/2-1e-6), method='bounded', options=dict(xatol=1e-12))
            a = res.x; ghat = res.fun; r = np.sin(a-gam)/np.sin(a); l = np.sin(gam)/np.sin(a)
        alpha.append(a); rho.append(r); lam.append(l)
    R = np.ones(p+1)
    for i in range(p, 0, -1): R[i-1] = R[i]*rho[i-1]
    Lo = np.empty(p+1); Lo[0] = R[0]
    for i in range(1, p+1): Lo[i] = R[i]*lam[i-1]
    Lc = np.zeros(p+1); B = np.ones(p+1)
    for i in range(1, p+1):
        if b == 2: B[i] = 2.0**i
        else: Lc[i] = R[i]-R[i-1]; B[i] = 3.0**(i-1)*(2 + (Lo[i]/Lc[i])**(-1.5))
    i_ = np.arange(p+1)
    g = float(np.sum(b**(-i_/3.0)*Lo*B**(2/3)))
    do = b**(-i_/6.0)*B**(-1/6)                            # outer-channel diameter / d0
    dc = np.where(Lc > 0, do*(np.where(Lc > 0, Lc, 1)/Lo)**0.25, 0.0)
    return dict(b=b, p=p, n0=n0, R=R, Lo=Lo, Lc=Lc, alpha=np.array(alpha), g=g, do=do, dc=dc, B=B)

def svelteness(geo, R, V):
    """Sv = (R_0 + Ac^(1/2))/V^(1/3) for p > 0 and R/V^(1/3) for p = 0, with the configuration area of the engine."""
    b = geo['b']; Rr = geo['R']*R
    if geo['p'] == 0: return R/V**(1/3)
    fac = (4*(b//2)-2)*(1-(b % 2)/2)*(b-1)*np.pi/b
    return (Rr[0] + np.sqrt(fac*np.sum(Rr[1:]**2 - Rr[:-1]**2)))/V**(1/3)

def channels(geo):
    """Channel classes: list of (level, kind, length/R, diameter/d0, number per initial channel), kind 'o' or 'c'."""
    b, p = geo['b'], geo['p']; out = [(0, 'o', geo['Lo'][0], 1.0, 1.0)]
    for i in range(1, p+1):
        if b == 2: out.append((i, 'o', geo['Lo'][i], geo['do'][i], 2.0**i))
        else:
            out.append((i, 'o', geo['Lo'][i], geo['do'][i], 2*3.0**(i-1)))
            out.append((i, 'c', geo['Lc'][i], geo['dc'][i], 3.0**(i-1)))
    return out

def feasibility(geo, d0, R, t=None, wall=0.0, min_aspect=1.0, wall_rel=0.0):
    """Whether the tree can be built, level by level (d0, R, t and wall in metres).

    1. No overlap: at the end of every level (radius R_i) the n0 b^i channel ends are evenly spaced, centre to centre
       s_i = 2 R_i sin(pi/(n0 b^i)) (chord); neighbouring channels must keep a wall of at least `wall` between them,
       d_nb,i + wall <= s_i, where d_nb,i is the mean diameter of the widest neighbouring pair (do_i for b = 2; the larger of
       do_i and (do_i + dc_i)/2 for b = 3).  At the branching points the children start inside the parent's junction,
       so the end of the level is where the spacing is tightest relative to the diameters. `wall_rel` adds a wall proportional
       to that diameter: d_nb,i (1 + wall_rel) + wall <= s_i.
    Since every length scales with R and d0 = (4 V/(n0 pi g R))^(1/2), the verdict depends on V/R^3, b, p and n0 only.
    2. Tube segments: every channel at least `min_aspect` diameters long, L/d >= min_aspect (the Hagen-Poiseuille design and the
       developing-flow friction and heat-transfer correlations all assume a tube, not a junction).
    Also returned, as an indicator of the thin-disk model (not a criterion): 4 (t/s_p)^2 at the rim, which should be << 1."""
    b, p, n0 = geo['b'], geo['p'], geo['n0']
    i_ = np.arange(p+1); Ri = geo['R']*R; n = n0*float(b)**i_
    s = 2*Ri*np.sin(np.pi/n)
    do = geo['do']*d0; dc = geo['dc']*d0
    dnb = do if b == 2 else np.where(i_ > 0, np.maximum(do, (do + dc)/2), do)
    gap = s - dnb                                                   # wall between neighbouring channels at R_i
    asp = geo['Lo']*R/do
    if b == 3: asp = np.where(i_ > 0, np.minimum(asp, geo['Lc']*R/np.where(dc > 0, dc, 1)), asp)
    overlap = gap < wall + wall_rel*dnb; short = asp < min_aspect
    reasons = []
    for i in i_:
        if overlap[i]: reasons.append(f'level {i}: neighbouring channels {"overlap" if gap[i] < 0 else "leave a wall thinner than required"} (d = {dnb[i]*1e3:.3g} mm, spacing {s[i]*1e3:.3g} mm)')
        if short[i]: reasons.append(f'level {i}: channels shorter than {min_aspect:g} diameter{"s" if min_aspect != 1 else ""} (L/d = {asp[i]:.2f})')
    out = dict(ok=not (overlap.any() or short.any()), overlap=overlap, short=short, s=s, d=dnb, gap=gap, aspect=asp,
               d_over_s=dnb/s, aspect_min=float(asp.min()), d_over_s_max=float((dnb/s).max()), reasons=reasons, wall=wall, wall_rel=wall_rel, min_aspect=min_aspect)
    if t is not None: out['thin'] = float(4*(t/s[-1])**2)
    return out

LD_MIN = 1.0          # minimum length-to-diameter ratio of a channel (feasibility(min_aspect=LD_MIN)); below it a channel is a junction
