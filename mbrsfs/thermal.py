"""Conjugate thermal model of the MBRSFS.

Plate: thin disc of radius R, thickness t, conductivity k; a uniform heat flux q'' = q/(pi R^2) is imposed on one face,
the other face and the rim are insulated. In-plane conduction (lengths/R, T~ = (T - T0) k t/q):
        lap(T~) + 1/pi = 0.
Channels: lines on the plate. At a point of a channel the plate delivers the heat rate per unit length
        q'~ = Bi (T~_w - T~_f),         Bi = pi Nu k_f R/(k t),
and the stream of that channel warms as
        M_c dT~_f/ds~ = q'~,            M_c = mdot_c c_p/(k t)   (sum over the initial channels: M = mdot c_p/(k t)).
Nu is the local Nusselt number of simultaneously developing laminar flow with uniform heat flux
(Churchill & Ozoe 1973); the thermal boundary layer restarts at every branching.
T~_m = max of T~ over the plate.  With Nu -> infinity and radial channels this is the numerical model of
Wechsatol, Lorente & Bejan (2003), Eqs. (8)-(10).

Numerics: linear finite elements on a triangular mesh of half a sector (0 <= theta <= pi/n0, symmetry on both rays),
channels along mesh edges, exact (exponential) energy balance of the stream on every channel edge. A hub of radius R_IN is removed.
Levels above `p_res` (b = 3, very deep trees) are not meshed: their streams collect the heat of the outer annulus and
the plate there is estimated with the strip solution (see `solve`)."""
import numpy as np, scipy.sparse as sps, scipy.sparse.linalg as spl, triangle
from functools import lru_cache
from .geometry import geometry

R_IN = 0.02          # hub radius / R
K_RES = 4            # mesh edges per half-spacing between neighbouring channels
P_RES = {2: 8, 3: 6}      # deepest level resolved by the mesh (deeper levels: closure in `solve`)

def nu_developing(xstar, Pr):
    """Local Nu (wall minus mixed-mean temperature), simultaneously developing laminar flow, uniform wall heat flux.
    Churchill & Ozoe (1973), Eq. (32), in the form of Shah & London (1978), Eq. (258): exponents 5/3 and 3/10, i.e. n = 10/3 in
    the notation of the paper (the authors recommend n = 5/2: exponents 5/4 and 2/5, up to 7 % higher). Checked against Hornbeck's
    numerical solution (Shah & London, Table 22): within 5 % at Pr = 2 and 3 % at Pr = 5. Gz = pi/(4 x*), x* = x/(d Re Pr)."""
    Gz = np.pi/(4*np.maximum(xstar, 1e-12)); a = 1 + (Gz/55.0)**(10/9)
    return 5.364*a**0.3*(1 + ((Gz/28.8)/(np.sqrt(1 + (Pr/0.0207)**(2/3))*a**0.6))**(5/3))**0.3 - 1.0

def _tree(geo, p_res):
    """Channel segments in the half-sector: dicts with level, kind, start/end (r, theta), weight (0.5 on the axis)."""
    b, n0 = geo['b'], geo['n0']; R = geo['R']; segs = [dict(level=0, kind='o', a=(R_IN, 0.0), e=(R[0], 0.0), w=0.5)]
    front = [(0.0, True)]
    for i in range(1, p_res+1):
        bet = 2*np.pi/(n0*b**i); new = []
        offs = [(-0.5, 'o'), (0.5, 'o')] if b == 2 else [(-1.0, 'o'), (0.0, 'c'), (1.0, 'o')]
        for (th, axis) in front:
            for off, kind in offs:
                th2 = th + off*bet
                if th2 < -1e-12: continue
                onax = axis and abs(off) < 1e-12
                segs.append(dict(level=i, kind=kind, a=(R[i-1], th), e=(R[i], th2), w=0.5 if onax else 1.0)); new.append((th2, onax))
        front = new
    return segs

def _level_of(r, R):
    return np.minimum(np.searchsorted(R, r, side='left'), len(R)-1)

def _htarget(r, geo, k_res):
    lev = _level_of(r, geo['R']); n = geo['n0']*geo['b']**lev
    return np.maximum(np.pi*np.maximum(r, R_IN)/n/k_res, 2e-4)

def _seed(pa, pe, geo, k_res, polar=False):
    """Points from pa to pe (Cartesian) or along a ray/arc (polar tuples), spacing ~ h(r)."""
    if polar:
        (ra, ta), (re, te) = pa, pe; L = abs(re-ra) if abs(te-ta) < 1e-14 else ra*abs(te-ta)
        f = lambda u: ((ra+(re-ra)*u)*np.cos(ta+(te-ta)*u), (ra+(re-ra)*u)*np.sin(ta+(te-ta)*u))
    else:
        pa = np.asarray(pa); pe = np.asarray(pe); L = np.hypot(*(pe-pa)); f = lambda u: tuple(pa+(pe-pa)*u)
    s = [0.0]
    while s[-1] < L:
        x, y = f(min(s[-1]/L, 1.0)); s.append(s[-1] + float(_htarget(np.hypot(x, y), geo, k_res)))
    m = max(len(s)-1, 2); u = np.array(s[:m+1]); u = u/u[-1]
    return [f(ui) for ui in u]

@lru_cache(maxsize=512)
def mesh(b, p, n0, k_res=K_RES, p_res=None):
    geo = geometry(b, p, n0); p_res = min(p, P_RES[b] if p_res is None else p_res)
    Rout = geo['R'][p_res]; th_max = np.pi/n0; segs = _tree(geo, p_res)
    pts = {}; V = []; S = []; SM = []
    def vid(xy):                                        # vertices closer than 1e-7 are the same vertex
        kx, ky = int(round(xy[0]*1e7)), int(round(xy[1]*1e7))
        for dx in (0, -1, 1):
            for dy in (0, -1, 1):
                if (kx+dx, ky+dy) in pts: return pts[(kx+dx, ky+dy)]
        pts[(kx, ky)] = len(V); V.append(xy)
        return pts[(kx, ky)]
    def add(line, marker):
        ids = [vid(q) for q in line]
        for a_, b_ in zip(ids[:-1], ids[1:]):
            if a_ != b_: S.append((a_, b_)); SM.append(marker)
    pol = lambda rt: (rt[0]*np.cos(rt[1]), rt[0]*np.sin(rt[1]))
    for c, sg in enumerate(segs): add(_seed(pol(sg['a']), pol(sg['e']), geo, k_res), c+2)
    # boundary: axis beyond the on-axis channels, outer arc (through the channel ends), far ray, hub arc
    axis_end = max([sg['e'][0] for sg in segs if sg['w'] == 0.5 and abs(sg['e'][1]) < 1e-12])
    if axis_end < Rout - 1e-12: add(_seed((axis_end, 0.0), (Rout, 0.0), geo, k_res, polar=True), 1)
    ends = sorted({round(sg['e'][1], 12) for sg in segs if sg['level'] == p_res} | {0.0, th_max})
    for ta, te in zip(ends[:-1], ends[1:]): add(_seed((Rout, ta), (Rout, te), geo, 2*k_res, polar=True), 1)
    add(_seed((Rout, th_max), (R_IN, th_max), geo, k_res, polar=True), 1)
    add(_seed((R_IN, th_max), (R_IN, 0.0), geo, k_res, polar=True), 1)
    A = dict(vertices=np.array(V), segments=np.array(S), segment_markers=np.array(SM).reshape(-1, 1))
    T = triangle.triangulate(A, 'pq28')
    for _ in range(2):                                  # refine to the local target size
        cen = T['vertices'][T['triangles']].mean(axis=1); h = _htarget(np.hypot(cen[:, 0], cen[:, 1]), geo, k_res)
        T['triangle_max_area'] = (0.6*h*h).reshape(-1, 1)
        T = triangle.triangulate(T, 'rpq28a')
    X = T['vertices']; tri = T['triangles']; sg_ = T['segments']; sm = T['segment_markers'].ravel()
    # P1 stiffness and load
    x1, x2, x3 = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
    bb = np.stack([x2[:, 1]-x3[:, 1], x3[:, 1]-x1[:, 1], x1[:, 1]-x2[:, 1]], 1); cc = np.stack([x3[:, 0]-x2[:, 0], x1[:, 0]-x3[:, 0], x2[:, 0]-x1[:, 0]], 1)
    area = 0.5*np.abs((x2[:, 0]-x1[:, 0])*(x3[:, 1]-x1[:, 1]) - (x3[:, 0]-x1[:, 0])*(x2[:, 1]-x1[:, 1]))
    Ke = (bb[:, :, None]*bb[:, None, :] + cc[:, :, None]*cc[:, None, :])/(4*area[:, None, None])
    I = np.repeat(tri, 3, axis=1).ravel(); J = np.tile(tri, (1, 3)).ravel(); N = len(X)
    K = sps.csr_matrix((Ke.ravel(), (I, J)), shape=(N, N))
    f = np.bincount(tri.ravel(), weights=np.repeat(area/3/np.pi, 3), minlength=N)
    f *= (0.5*th_max*(Rout**2 - R_IN**2))/area.sum()       # arcs are polygons in the mesh: keep the imposed heat exact
    # channel edges, oriented downstream, with distance from the start of their channel
    ch = sm >= 2; ea = sg_[ch]; cid = sm[ch]-2
    starts = np.array([pol(segs[c]['a']) for c in cid]); sa = np.hypot(*(X[ea[:, 0]]-starts).T); sb = np.hypot(*(X[ea[:, 1]]-starts).T)
    flip = sa > sb; ea[flip] = ea[flip][:, ::-1]; sa, sb = np.minimum(sa, sb), np.maximum(sa, sb)
    inlet = int(np.argmin(np.hypot(X[:, 0]-R_IN, X[:, 1])))
    return dict(geo=geo, p_res=p_res, X=X, tri=tri, K=K, f=f, ea=ea, sa=sa, sb=sb, cid=cid, inlet=inlet,
                lev=np.array([s['level'] for s in segs]), kind=np.array([s['kind'] for s in segs]), w=np.array([s['w'] for s in segs]), Rout=Rout)

def solve(b, p, n0, hyd, P, nu='developing', k_res=K_RES, p_res=None, field=False):
    """Peak dimensionless plate temperature. hyd = hydraulics.design(geo, P)."""
    m = mesh(b, p, n0, k_res, p_res); geo = m['geo']; X = m['X']; N = len(X)
    kt = P['k']*P['t']; Pr = P['mu']*P['cp']/P['kf']; Mtot = hyd['mdot']*P['cp']/kt; Rd = P['R']
    cls = {(c['level'], c['kind']): c for c in hyd['classes']}
    ea, sa, sb, cid = m['ea'], m['sa'], m['sb'], m['cid']; lev = m['lev'][cid]; knd = m['kind'][cid]; w = m['w'][cid]
    dch = np.array([cls[(l, k_)]['d'] for l, k_ in zip(lev, knd)]); Rech = np.array([cls[(l, k_)]['Re'] for l, k_ in zip(lev, knd)])
    Le = sb - sa
    def Bi(s):
        if callable(nu): return nu(lev, s*Rd)*P['kf']*Rd/kt          # user-supplied h P_heated/k_f (non-circular channels, verification only)
        if nu == 'developing': Nu = nu_developing(s*Rd/(dch*Rech*Pr), Pr)
        elif nu == 'fd': Nu = 4.364
        else: Nu = float(nu)
        return np.pi*Nu*P['kf']*Rd/kt
    # one stream per channel edge (a -> b): with the mean wall temperature Tw of the edge, the exact solution of
    #   Me dTf/ds = c (Tw - Tf)   over the edge is   Tf_b = Tw - (Tw - Tf_a) exp(-NTU),  NTU = c/Me,
    # and the edge takes the heat rate G (Tw - Tf_a), G = Me (1 - exp(-NTU)), half from each of its two plate nodes.
    # Second order for small NTU, monotone for any NTU (saturated streams, T_f -> T_w).
    c = w*0.5*(Bi(sa + Le/4) + Bi(sb - Le/4))*Le; Me = w*Mtot/(n0*b**lev); G = -Me*np.expm1(-c/Me)
    a_, b_ = ea[:, 0], ea[:, 1]
    chn = np.unique(ea); loc = -np.ones(N, int); loc[chn] = np.arange(len(chn)); nc = len(chn)
    ra, rb = loc[a_], loc[b_]; r_in = loc[m['inlet']]
    A11 = m['K'] + sps.csr_matrix((np.r_[G, G, G, G]/4, (np.r_[a_, a_, b_, b_], np.r_[a_, b_, a_, b_])), shape=(N, N))
    A12 = sps.csr_matrix((np.r_[-G/2, -G/2], (np.r_[a_, b_], np.r_[ra, ra])), shape=(N, nc))
    A21 = sps.csr_matrix((np.r_[-G/2, -G/2], (np.r_[rb, rb], np.r_[a_, b_])), shape=(nc, N))
    A22 = sps.csr_matrix((np.r_[Me, -Me + G, [1.0]], (np.r_[rb, rb, [r_in]], np.r_[rb, ra, [r_in]])), shape=(nc, nc))
    sol = spl.spsolve(sps.bmat([[A11, A12], [A21, A22]], format='csc'), np.r_[m['f'], np.zeros(nc)])
    T = sol[:N]; Tf = sol[N:]
    imax = int(np.argmax(T)); out = dict(Tm=float(T[imax]), r_hot=float(np.hypot(*X[imax])), th_hot=float(np.arctan2(X[imax, 1], X[imax, 0])), nodes=N,
                                           Tf_out=float(Tf.max()), level_hot=int(_level_of(np.hypot(*X[imax]), geo['R'])), resolved=True)
    if m['p_res'] < p:                                    # unresolved outer levels: strip estimate on top of the stream temperature
        best = -np.inf; Rr = geo['R']
        for i in range(m['p_res']+1, p+1):
            c = cls[(i, 'o')]; ni = n0*b**i
            Nu = nu_developing(c['L']/(c['d']*c['Re']*Pr), Pr) if nu == 'developing' else (4.364 if nu == 'fd' else float(nu))
            Bi_i = np.pi*Nu*P['kf']*Rd/kt
            est = Tf.max() + (Rr[i]**2 - m['Rout']**2)/Mtot + 2*Rr[i]/(ni*Bi_i) + np.pi*Rr[i]**2/(2*ni**2)
            best = max(best, est)
        if best > out['Tm']: out.update(Tm=float(best), r_hot=1.0, level_hot=p, resolved=False)
        out['Tf_out'] = float(Tf.max() + (1 - m['Rout']**2)/Mtot)
    if field: out.update(T=T, Tf=Tf, chn=chn, mesh=m)
    return out
