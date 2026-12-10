"""Geometric feasibility of a design and of its unbranched reference: the one implementation used by every script.

A design is feasible when its tree can be built (mbrsfs.geometry.feasibility: no overlap, d <= s at the end of every level, and
L >= d for every channel). Branching Efficacy needs a feasible reference too (p = 0, same n0 and constraints), so `ok` checks both.
Defaults: no wall between neighbouring channels (wall_rel = 0) and L/d >= 1 (min_aspect = 1)."""
import numpy as np
from .geometry import geometry, feasibility

def check(b, p, n0, P, wall_rel=0.0, min_aspect=1.0):
    """Output of mbrsfs.geometry.feasibility for design (b, p, n0) under the constraints P (dict with R, V, t)."""
    g = geometry(int(b), int(p), int(n0)); d0 = np.sqrt(4*P['V']/(int(n0)*np.pi*g['g']*P['R']))     # as in hydraulics.design
    return feasibility(g, d0, P['R'], P.get('t'), min_aspect=min_aspect, wall_rel=wall_rel)

def ok(b, p, n0, P, **kw):
    """True when the design and its unbranched reference are both feasible."""
    return check(b, p, n0, P, **kw)['ok'] and (p == 0 or check(b, 0, n0, P, **kw)['ok'])

def ok_vr3(b, p, n0, vr3, **kw):
    """Same as `ok` from V/R^3 alone (the verdict does not depend on R, t or Re)."""
    return ok(b, p, n0, dict(R=1.0, V=float(vr3), t=None), **kw)

def tag(D, P_of, **kw):
    """Adds to the DataFrame D (columns b, p, n0) the columns feasible, overlap, short, d_s (largest d/s), LD (smallest L/d),
    thin (4 (t/s_p)^2 at the rim), ref_ok (reference feasible) and both (feasible and ref_ok). P_of(row) gives the constraints."""
    rows = []; refs = {}
    for r in D.itertuples():
        P = P_of(r); f = check(r.b, r.p, r.n0, P, **kw)
        key = (int(r.b), int(r.n0), tuple(sorted((k, v) for k, v in P.items() if k in ('R', 'V'))))
        if key not in refs: refs[key] = check(r.b, 0, r.n0, P, **kw)['ok']
        rows.append((f['ok'], bool(f['overlap'].any()), bool(f['short'].any()), f['d_over_s_max'], f['aspect_min'], f.get('thin', np.nan), refs[key]))
    D = D.assign(**dict(zip(['feasible', 'overlap', 'short', 'd_s', 'LD', 'thin', 'ref_ok'], map(np.array, zip(*rows)))))
    D['both'] = D.feasible & D.ref_ok
    return D

def p_max(b, n0, P, p_top=10, **kw):
    """Largest feasible branching level for n0 under P (with a feasible reference); -1 if not even the reference fits, 0 if no tree does."""
    if not check(b, 0, n0, P, **kw)['ok']: return -1
    best = 0
    for p in range(1, p_top + 1):
        if check(b, p, n0, P, **kw)['ok']: best = p
    return best

# ---- Validity of the model (not feasibility): the disk must be thin on the scale of the channel spacing ----
THIN_MAX = 0.1      # largest 4 (t/s_p)^2 at the rim: the through-thickness temperature difference over the in-plane one between
                    # two channels a distance s apart (paper, Section 3); above it the two-dimensional disk model does not hold

def thin(b, p, n0, R, t):
    """4 (t/s_p)^2 with s_p = 2 R sin(pi/(n0 b^p)), the spacing of the channel ends at the rim (the tightest; the reference's is wider)."""
    return 4.0*(t/(2.0*R*np.sin(np.pi/(n0*float(b)**p))))**2

def valid(b, p, n0, R, t, limit=THIN_MAX):
    """True when the thin-disk model describes the design (and therefore its reference, whose spacing at the rim is wider)."""
    return thin(b, p, n0, R, t) <= limit
