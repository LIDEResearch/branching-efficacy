"""Thermally developing laminar flow in a rectangular duct with one adiabatic wall (verification tool, not used by the paper's model).

Duct W x H, fully developed velocity (no slip on the four walls). Three walls (the two sides of height H and the bottom of width W)
are at a peripherally uniform temperature T_w(x) and deliver an axially uniform heat rate per unit length q' (boundary condition H1);
the fourth wall (top, width W) is adiabatic.  With lengths in D_h, x* = x/(D_h Re Pr) and theta = (T - T_in) k_f/q':
    (u/u_m) d(theta)/dx* = lap(theta),   theta_b = x* D_h^2/A,   Nu = h D_h/k_f = 1/(P_h (theta_w - theta_b)),  h based on the heated perimeter.
Finite volumes on a uniform cell-centred grid (half width by symmetry), implicit marching in x*; at each step theta_w follows
from the energy balance by superposition.  nu_x(W/H) returns (x*, Nu_x)."""
import numpy as np, scipy.sparse as sps, scipy.sparse.linalg as spl
from functools import lru_cache

def _lap(nx, ny, dx, dy, bc):
    """5-point Laplacian on nx x ny cells; bc = dict(left,right,bottom,top) in {'D','N'}; returns (A, bD) with lap(T) = A T + bD*T_wall."""
    N = nx*ny; idx = lambda i, j: i*ny + j; r = []; c = []; v = []; bD = np.zeros(N)
    for i in range(nx):
        for j in range(ny):
            k = idx(i, j); d = 0.0
            for (ii, jj, h, side) in ((i-1, j, dx, 'left'), (i+1, j, dx, 'right'), (i, j-1, dy, 'bottom'), (i, j+1, dy, 'top')):
                if 0 <= ii < nx and 0 <= jj < ny: r.append(k); c.append(idx(ii, jj)); v.append(1/h**2); d -= 1/h**2
                elif bc[side] == 'D': d -= 2/h**2; bD[k] += 2/h**2
            r.append(k); c.append(k); v.append(d)
    return sps.csc_matrix((v, (r, c)), shape=(N, N)), bD

@lru_cache(maxsize=None)
def nu_x(WH, n=48, heated3=True, xs0=1e-6, xs1=2.0, steps=700):
    W, H = WH, 1.0; Dh = 2*W*H/(W + H); W, H = W/Dh, H/Dh; A = W*H; Ph = (W + 2*H) if heated3 else 2*(W + H)
    nx = max(int(round(n*W/(2*H)/1)), 12) if W/2 < H else n; ny = max(int(round(nx*H/(W/2))), 12); dx = (W/2)/nx; dy = H/ny
    Lu, _ = _lap(nx, ny, dx, dy, dict(left='N', right='D', bottom='D', top='D'))               # x = 0: symmetry; all walls no slip
    u = spl.spsolve(Lu, -np.ones(nx*ny)); u = u/u.mean()
    Lt, bD = _lap(nx, ny, dx, dy, dict(left='N', right='D', bottom='D', top='N' if heated3 else 'D'))
    xs = np.r_[0.0, np.geomspace(xs0, xs1, steps)]; th = np.zeros(nx*ny); out = []
    for a, b in zip(xs[:-1], xs[1:]):
        dxs = b - a; lu = spl.splu((sps.diags(u/dxs) - Lt).tocsc())
        p0 = lu.solve(u*th/dxs); p1 = lu.solve(bD)
        thw = (b/A - (u*p0).mean())/((u*p1).mean()); th = p0 + thw*p1
        out.append((b, 1.0/(Ph*(thw - b/A))))
    return np.array(out).T

if __name__ == '__main__':
    print('fully developed Nu_H1, Shah & London (1978), Table 44 in brackets')
    for WH, ref3, ref4 in [(2.0, 3.146, 4.111), (1.43, 3.195, 3.740), (1.0, 3.556, 3.599), (0.7, 3.991, 3.740), (0.5, 4.505, 4.111)]:
        for n in (32, 48, 64):
            x3, n3 = nu_x(WH, n=n); x4, n4 = nu_x(WH, n=n, heated3=False)
            print('W/H = %.2f  n = %d   3 walls %.3f [%.3f]   4 walls %.3f [%.3f]' % (WH, n, n3[-1], ref3, n4[-1], ref4))
    x, nu = nu_x(1.0, heated3=False)
    print('square duct, 4 walls, Nu_x at 1/x* = 200, 100, 50, 20, 10:', np.round(np.interp([1/200, 1/100, 1/50, 1/20, 1/10], x, nu), 2))
