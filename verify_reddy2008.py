"""Validation against the three-dimensional conjugate CFD of Reddy, Ramana & Narasimhan, Int. J. Thermal Sciences 47 (2008) 1482-1489.

Their case: silicon disc (R = 20 mm, thickness 2 mm, k = 148 W/m K), uniform heat flux q'' = 100 kW/m2 (q* = 0.4) on the bottom
face, all other faces adiabatic; water enters at the centre at 300 K with temperature-dependent properties; n0 = 3 initial
channels, bifurcations, k = 0..4 branching levels; rectangular grooves 0.5 mm deep, widths 1, 0.7937, 0.63, 0.5, 0.3968 mm,
open face adiabatic (three heated walls). Same dimensionless groups as this work: T = (T - Tin) k t/q, M = mdot cp/(k t).

Reference data: (i) markers of their Fig. 3(a), digitised from the 200 dpi figure embedded in the PDF (axes located from the
tick marks; reading uncertainty about +/-0.002 in T and +/-0.2 in M); (ii) Table 3 (k = 2, M = 42.39: Tmax = 344.87 K, T = 0.1057);
(iii) critical flow rates Mcr at T = 0.1488 quoted in their Figs. 3(a) and 8.

Model variants (to separate the causes of the differences):
  A  the model of the paper as it is: own architecture, circular channels (Churchill-Ozoe), properties at 300 K;
  B  A with the radii of Reddy's Table 1;
  C  B with water properties at the mean bulk temperature of each case;
  D  C with the heat-transfer conductance of rectangular grooves heated on three walls (see `cond_rect`).
Usage: python3 verify_reddy2008.py"""
import numpy as np, json, sys
import mbrsfs.thermal as th
import rectduct
from mbrsfs.geometry import geometry as own_geometry

Rd, td, ks, qpp, Tin = 0.020, 0.002, 148.0, 1.0e5, 300.0
q = qpp*np.pi*Rd**2; SCALE = q/(ks*td); CP_M = 4182.5                # M = 42.39 <-> 3 g/s in the paper
H = 0.5e-3; Wk = 1e-3*np.array([1.0, 0.7937, 0.6300, 0.5, 0.3968])
RADII = {0: [20.0], 1: [4.28, 20.0], 2: [3.14, 12.78, 20.0], 3: [3.06, 10.82, 17.04, 20.0], 4: [2.18, 10.22, 16.06, 18.84, 20.0]}   # mm, Table 1 (cumulated X)
FIG3A = {0: [(42.4, 0.287)],
         1: [(10.6, 0.275), (14.2, 0.237), (21.2, 0.199), (31.8, 0.1725), (42.4, 0.157)],
         2: [(5.3, 0.3005), (7.1, 0.229), (10.6, 0.188), (21.2, 0.1425), (31.8, 0.118), (42.4, 0.1035)],
         3: [(5.3, 0.254), (7.85, 0.194), (10.65, 0.161), (14.2, 0.124), (21.2, 0.108), (31.8, 0.087), (42.4, 0.0755)],
         4: [(5.3, 0.226), (7.75, 0.171), (10.6, 0.1395), (14.2, 0.115), (21.2, 0.091), (31.8, 0.0735), (42.4, 0.0635)]}
MCR = {0: 559.5, 1: 49.42, 2: 19.24, 3: 12.57, 4: 9.75}; SPT = 0.1488
TABLE3 = (2, 42.39, (344.8708 - 300.0)/SCALE)

def water(T):
    """Reddy et al., Table 2 (T in K; density with T in C)."""
    Tc = T - 273.15
    rho = (999.8396 + 18.22494*Tc - 7.92221e-3*Tc**2 - 5.54485e-5*Tc**3 + 1.4956e-7*Tc**4 - 3.93295e-10*Tc**5)/(1 + 1.8159e-2*Tc)
    return dict(rho=rho, mu=2.414e-5*10**(247.8/(T - 140.0)), cp=8958.9 - 40.535*T + 0.11243*T**2 - 1.0138e-4*T**3,
                kf=-0.58166 + 6.3555e-3*T - 7.9643e-6*T**2)

# ---- Nusselt numbers ---------------------------------------------------------------------------------------------------
def fRe_sqrtA(eps): return 12.0/(np.sqrt(eps)*(1 + eps)*(1 - 192*eps/np.pi**5*np.tanh(np.pi/(2*eps))))     # Muzychka & Yovanovich (2004), Eq. (21)
def nu_MY(zs, Pr, fRe, nu_fd):
    """Local Nusselt number (length scale sqrt(A)), combined entry, uniform wall flux: Muzychka & Yovanovich (2004), Eq. (45),
    with the fully developed term given as `nu_fd`."""
    m = 2.27 + 1.65*Pr**(1/3); fPr = 0.886/(1 + (1.909*Pr**(1/6))**4.5)**(2/9)
    return ((fPr/np.sqrt(zs))**m + ((0.501*(fRe/zs)**(1/3))**5 + nu_fd**5)**(m/5))**(1/m)
A44 = np.array([0.5, 0.7, 1.0, 1.43, 2.0, 2.5]); N44 = np.array([4.505, 3.991, 3.556, 3.195, 3.146, 3.169])
def nu3_fd(astar):
    """Fully developed Nu_H1 (hydraulic diameter), three walls heated, one wall of side 2b adiabatic, a* = 2b/2a:
    Shah & London (1978), Table 44 (from Schmidt & Newell)."""
    return float(np.interp(astar, A44, N44))

def cond_rect(mdot_tot, pr, anchor=True):
    """h P_heated/k_f along a rectangular groove of level i (three heated walls), as a function of the distance x from its start.
    Shape effect from Muzychka & Yovanovich (2004), fully developed limit from Shah & London, Table 44.
    anchor=True: Churchill-Ozoe (circular, the correlation of the paper) times the ratio rectangular/circular of the M-Y model
    at the same z* = x mu/(mdot_i Pr), so that only the effect of shape is taken from the M-Y model."""
    Pr = pr['mu']*pr['cp']/pr['kf']
    def f(lev, x):
        W = Wk[lev]; A = W*H; sA = np.sqrt(A); Dh = 2*W*H/(W + H); Ph = W + 2*H; eps = np.minimum(W, H)/np.maximum(W, H)
        mi = mdot_tot/(3*2.0**lev); zs = np.maximum(x, 1e-9)*pr['mu']/(mi*Pr)                 # z/(sqrt(A) Re_sqrtA Pr), any shape
        nfd = np.array([nu3_fd(w/H) for w in np.atleast_1d(W)])*sA/Dh
        nu_r = nu_MY(zs, Pr, fRe_sqrtA(eps), nfd)                                           # based on sqrt(A)
        if anchor:
            nu_c = nu_MY(zs, Pr, 8*np.sqrt(np.pi), 4.364*np.sqrt(np.pi)/2)                  # circular tube, same model
            co = th.nu_developing(zs*4/np.pi, Pr)                                           # x* = x/(d Re Pr) = (4/pi) z*
            nu_r = nu_r*(co*np.sqrt(np.pi)/2)/nu_c
        return nu_r*Ph/sA
    return f

def cond_rect_num(mdot_tot, pr, simultaneous=True):
    """h P_heated/k_f from the numerical entrance solution of the groove itself (rectduct.nu_x: fully developed velocity, three heated
    walls, H1), multiplied, if `simultaneous`, by the ratio simultaneously developing/thermally developing of the circular tube at
    the same x* (Churchill-Ozoe with the actual Pr over its Pr -> infinity limit)."""
    Pr = pr['mu']*pr['cp']/pr['kf']
    def f(lev, x):
        out = np.empty(len(x))
        for l in np.unique(lev):
            W = Wk[l]; A = W*H; Dh = 2*W*H/(W + H); Ph = W + 2*H; mi = mdot_tot/(3*2.0**l); m_ = lev == l
            xs = np.maximum(x[m_], 1e-9)*A*pr['mu']/(Dh**2*mi*Pr)
            xt, nt = rectduct.nu_x(round(float(W/H), 4)); nu = np.interp(xs, xt, nt)
            if simultaneous: nu = nu*th.nu_developing(xs, Pr)/th.nu_developing(xs, 1e12)
            out[m_] = nu*Ph/Dh
        return out
    return f

# ---- geometry and solution ------------------------------------------------------------------------------------------
def reddy_geometry(b, p, n0):
    g = dict(own_geometry(b, p, n0)); R = np.array(RADII[p])/20.0; Lo = np.empty(p+1); Lo[0] = R[0]
    for i in range(1, p+1): Lo[i] = np.sqrt(R[i-1]**2 + R[i]**2 - 2*R[i-1]*R[i]*np.cos(np.pi/(n0*b**i)))
    g.update(R=R, Lo=Lo); return g

def run(k, M, variant, k_res=th.K_RES, full=False):
    mdot = M*ks*td/CP_M
    Tb = Tin if variant in 'AB' else Tin + 0.5*q/(mdot*4180.0)
    pr = water(Tb)
    th.geometry = reddy_geometry if variant != 'A' else own_geometry; th.mesh.cache_clear()
    geo = th.geometry(2, k, 3)
    d0 = 2*Wk[0]*H/(Wk[0] + H)                                # any value: for circular ducts the conductance depends on mdot only
    cls = [dict(level=i, kind='o', L=geo['Lo'][i]*Rd, d=d0*2**(-i/3), Re=4*mdot/(3*2**i)/(np.pi*pr['mu']*d0*2**(-i/3))) for i in range(k+1)]
    P = dict(R=Rd, t=td, k=ks, mu=pr['mu'], kf=pr['kf'], cp=pr['cp'], rho=pr['rho']); hyd = dict(mdot=mdot, classes=cls)
    if variant in 'DE': nu = cond_rect(mdot, pr, anchor=(variant == 'D'))
    elif variant in 'FGH': nu = cond_rect_num(mdot, pr, variant != 'G')
    else: nu = 'developing'
    if variant == 'H':
        # liquid heated with temperature-dependent viscosity: Nu multiplied by (mu_bulk/mu_wall)^0.14 on every channel edge
        # (Sieder-Tate; Shah & London 1978, Ch. IV), iterated on the computed wall and stream temperatures.
        base = nu; mult = [1.0]
        nu = lambda lev, x: base(lev, x)*mult[0]
        for it in range(12):
            o = th.solve(2, k, 3, hyd, P, nu=nu, k_res=k_res, field=True); m = o['mesh']; ea = m['ea']
            loc = -np.ones(len(o['T']), int); loc[o['chn']] = np.arange(len(o['chn']))
            Tw = Tin + SCALE*0.5*(o['T'][ea[:, 0]] + o['T'][ea[:, 1]]); Tf = Tin + SCALE*0.5*(o['Tf'][loc[ea[:, 0]]] + o['Tf'][loc[ea[:, 1]]])
            new = (water(Tf)['mu']/water(np.maximum(Tw, Tf))['mu'])**0.14
            if np.max(np.abs(new - mult[0])) < 1e-5: break
            mult[0] = 0.5*(new + mult[0]) if it else new
    else:
        o = th.solve(2, k, 3, hyd, P, nu=nu, k_res=k_res, field=full)
    th.geometry = own_geometry; th.mesh.cache_clear()
    return o if full else o['Tm']

if __name__ == '__main__':
    out = {}
    print('own radii/R  :', {k: np.round(own_geometry(2, k, 3)['R']*20, 2).tolist() for k in range(1, 5)})
    print('Reddy radii  :', {k: RADII[k] for k in range(1, 5)})
    for v, name in [('A', 'paper model as is'), ('B', '+ Reddy radii'), ('C', '+ properties at mean bulk T'), ('D', '+ rectangular grooves, 3 heated walls (C-O x shape ratio)'),
                    ('E', 'same, Muzychka-Yovanovich model alone'), ('F', '+ grooves: numerical entrance solution x simultaneous-development ratio'),
                    ('G', 'same, thermally developing only'), ('H', 'F + viscosity ratio (mu_b/mu_w)^0.14')]:
        dev = []; rows = []
        for k, pts in FIG3A.items():
            for (M, Tr) in pts:
                Tm = run(k, M, v); dev.append((k, M, Tr, Tm, Tm/Tr - 1)); rows.append(Tm)
        d = np.array([x[4] for x in dev]); out[v] = dev
        print('\n%s  %s:  mean %+.1f %%, rms %.1f %%, range %+.1f .. %+.1f %%' % (v, name, 100*d.mean(), 100*np.sqrt((d**2).mean()), 100*d.min(), 100*d.max()))
        for k in FIG3A:
            dk = np.array([x[4] for x in dev if x[0] == k]); print('   k=%d: ' % k + ' '.join('%+5.1f' % (100*x) for x in dk))
        Tm = run(*TABLE3[:2], v); print('   Table 3 (k=2, M=42.39): Reddy %.4f, model %.4f (%+.1f %%)' % (TABLE3[2], Tm, 100*(Tm/TABLE3[2]-1)))
        print('   at Mcr (Reddy T = 0.1488): ' + ' '.join('k=%d %.4f (%+.1f %%)' % (k, t_, 100*(t_/SPT-1)) for k, t_ in [(k, run(k, MCR[k], v)) for k in MCR]))
    json.dump({v: [list(map(float, r)) for r in rows] for v, rows in out.items()}, open('results/verify_reddy2008.json', 'w'))
