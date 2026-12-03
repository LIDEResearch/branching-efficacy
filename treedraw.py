"""Drawing of a full multi-branching radial tree (all sectors), used for insets and illustrations."""
import numpy as np
from mbrsfs.geometry import geometry
from mbrsfs.thermal import _tree
def segments_full(b, p, n0):
    """Segments (level, xa, ya, xb, yb) of every channel of the tree (b, p, n0), in units of R."""
    geo = geometry(b, p, n0); S = []
    for sg in _tree(geo, p):
        (ra, ta), (re, te) = sg['a'], sg['e']
        for sgn in ((1, -1) if (abs(ta) > 1e-12 or abs(te) > 1e-12) else (1,)):
            for k in range(n0):
                r0 = 2*np.pi*k/n0; S.append((sg['level'], ra*np.cos(sgn*ta+r0), ra*np.sin(sgn*ta+r0), re*np.cos(sgn*te+r0), re*np.sin(sgn*te+r0)))
    return S
def draw_tree(ax, b, p, n0, color='k', lw=0.8, rim_lw=0.8):
    """Draw the tree and the rim of the disk on axes with equal aspect, limits [-1.05, 1.05]."""
    from matplotlib.patches import Circle
    for (l, xa, ya, xb, yb) in segments_full(b, p, n0): ax.plot([xa, xb], [ya, yb], color=color, lw=max(lw - 0.15*min(l, 3), 0.35), solid_capstyle='round')
    ax.add_patch(Circle((0, 0), 1, fc='none', ec=color, lw=rim_lw)); ax.set_xlim(-1.06, 1.06); ax.set_ylim(-1.06, 1.06); ax.set_aspect('equal'); ax.axis('off')
