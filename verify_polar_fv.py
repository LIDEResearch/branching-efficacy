"""Independent check of the finite-element solver: finite-volume solution in polar coordinates of the model of
Wechsatol, Lorente & Bejan (2003), Eqs. (8)-(10): radial line streams, T~w = T~f, M = mdot cp/(k t)."""
import numpy as np, scipy.sparse as sps, scipy.sparse.linalg as spl
def polar_fv(n0, M, Nr=400, Nt=80, r_in=0.02):
    dr = (1-r_in)/Nr; dth = (np.pi/n0)/Nt; r = r_in + (np.arange(Nr)+0.5)*dr; rf = r_in + np.arange(Nr+1)*dr
    idx = lambda i, j: i*Nt + j; N = Nr*Nt; nf = Nr; rows, cols, vals = [], [], []; rhs = np.zeros(N+nf)
    def add(a, b_, v): rows.append(a); cols.append(b_); vals.append(v)
    for i in range(Nr):
        for j in range(Nt):
            a = idx(i, j); rhs[a] = r[i]*dr*dth/np.pi
            if i > 0: c = rf[i]*dth/dr; add(a, a, c); add(a, idx(i-1, j), -c)
            if i < Nr-1: c = rf[i+1]*dth/dr; add(a, a, c); add(a, idx(i+1, j), -c)
            if j > 0: c = dr/(r[i]*dth); add(a, a, c); add(a, idx(i, j-1), -c)
            if j < Nt-1: c = dr/(r[i]*dth); add(a, a, c); add(a, idx(i, j+1), -c)
            if j == 0:                                   # channel on theta = 0: wall temperature = mean stream temperature of the cell
                c = dr/(r[i]*dth/2); add(a, a, c); add(a, N+i, -c/2)
                if i > 0: add(a, N+i-1, -c/2)
                # stream: (M/(2 n0)) (Tf_i - Tf_{i-1}) = c (T_i0 - (Tf_i + Tf_{i-1})/2)
                add(N+i, N+i, M/(2*n0) + c/2); add(N+i, a, -c)
                if i > 0: add(N+i, N+i-1, -M/(2*n0) + c/2)
    T = spl.spsolve(sps.csr_matrix((vals, (rows, cols)), shape=(N+nf, N+nf)).tocsc(), rhs)
    return T[:N].max(), T[-1]*M
if __name__ == '__main__':
    for n0 in (2, 3, 6, 12, 24):
        a, e = polar_fv(n0, 90.0); b_, _ = polar_fv(n0, 90.0, 200, 40)
        print(n0, round(a, 5), round(b_, 5), 'energy', round(e, 4))
