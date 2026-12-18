"""Graphical abstract (Elsevier: at least 1328 x 531 px, readable at 13 x 5 cm). Three panels, left to right:
the question (unbranched reference against a tree, and the definition of Branching Efficacy), the answer (Efficacy map of
bifurcations with the geometric limit and the best tree), and the physics (hot spot on the rim at p = 1, inside the disk at p = 3).
Drawn at the printed size, 13 x 5.2 cm, from results/deterministic_b2.csv and the solver; output in ../figures/."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from figstyle import *
import matplotlib.tri as mtri
from matplotlib.patches import Circle, FancyArrowPatch
from mbrsfs import BASE
from mbrsfs.geometry import geometry
from mbrsfs.hydraulics import design
from mbrsfs.thermal import solve
from treedraw import draw_tree, segments_full
from stats_feasibility import tag
OUT = sys.argv[1] if len(sys.argv) > 1 else '../figures/'
FS, FT, FH = 6.5, 5.6, 7.5                         # printed sizes (pt): text, ticks, panel headings
CM = 1/2.54; W, H = 13.0*CM, 5.2*CM
fig = plt.figure(figsize=(W, H))
D = tag(pd.read_csv('results/deterministic_b2.csv')); D = D[D.n0 <= 30]

def head(x, txt):
    fig.text(x, 0.955, txt, ha='center', va='top', fontsize=FH)
def arrow(x0, x1, y=0.50):
    fig.patches.append(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=9, lw=1.0, color='0.35'))

# ---------- 1. the question ----------
head(0.165, 'Is branching worth its cost?')
for x, p, lab in ((0.035, 0, 'reference, $p=0$'), (0.185, 3, 'tree, $p=3$')):
    ax = fig.add_axes([x, 0.42, 0.11, 0.11*W/H]); draw_tree(ax, 2, p, 3, color='k', lw=0.9, rim_lw=0.7)
    ax.text(0, -1.22, lab, ha='center', va='top', fontsize=FT)
fig.text(0.165, 0.555, 'vs', ha='center', va='center', fontsize=FS, style='italic')
fig.text(0.165, 0.245, r'Branching Efficacy  $\tilde\zeta=\dfrac{\Theta/\Theta_{\mathrm{ref}}}{\dot W/\dot W_{\mathrm{ref}}}$', ha='center', va='center', fontsize=FS)
fig.text(0.165, 0.075, 'same $n_0$, $R$, $V$, $t$ and $\\mathrm{Re}$\nbranching pays off if $\\tilde\\zeta>1$', ha='center', va='center', fontsize=FT, color='0.25')
arrow(0.322, 0.350)

# ---------- 2. the answer ----------
head(0.51, 'It pays off with few channels')
ax = fig.add_axes([0.405, 0.17, 0.21, 0.66]); n0v = np.arange(3, 31); pv = list(range(0, 11))
Z = np.array([[D[(D.p == p) & (D.n0 == n)].eff.values[0] for n in n0v] for p in pv])
cs = ax.contourf(n0v, pv, Z, np.linspace(Z.min(), Z.max(), 21), cmap=PARULA)
pm = np.array([D[(D.n0 == n) & D.feas].p.max() for n in n0v]) + 0.5
xs = np.repeat(np.r_[n0v - 0.5, n0v[-1] + 0.5], 2)[1:-1]; ys = np.repeat(pm, 2)
ax.fill_between(xs, ys, 10, facecolor='none', edgecolor='w', hatch='////', lw=0, alpha=0.6, zorder=4); ax.plot(xs, ys, color='w', lw=1.0, zorder=5)
ax.text(22, 7.6, 'cannot be built\nfrom tubes', color='w', fontsize=FT, ha='center', va='center', zorder=6)
f = D[D.feas & (D.p > 0)]; i = f.eff.idxmax(); bp, bn, be = int(f.p[i]), int(f.n0[i]), f.eff[i]
ax.plot(bn, bp, '*', ms=8, mfc='w', mec='k', mew=0.6, zorder=7, clip_on=False)
ax.annotate(r'$\tilde\zeta_{\max}=%.2f$' % be, (bn, bp), xytext=(11, 2.3), fontsize=FS, color='w', zorder=7,
            arrowprops=dict(arrowstyle='-', color='w', lw=0.6))
ax.set_xlim(3, 30); ax.set_ylim(0, 10); ax.set_xticks([5, 10, 20, 30]); ax.set_yticks([0, 2, 4, 6, 8, 10])
ax.set_xlabel('initial channels, $n_0$', fontsize=FS, labelpad=1); ax.set_ylabel('branching level, $p$', fontsize=FS, labelpad=1)
ax.tick_params(labelsize=FT, length=2, width=0.5, pad=1.5)
for s in ax.spines.values(): s.set_linewidth(0.6)
cax = fig.add_axes([0.622, 0.17, 0.011, 0.66]); cb = fig.colorbar(cs, cax=cax, ticks=[1, 1.5, 2, 2.5, 3])
cb.ax.tick_params(labelsize=FT, length=1.5, width=0.4, pad=1); cb.outline.set_linewidth(0.5); cax.set_title(r'$\tilde\zeta$', fontsize=FS, pad=2)
arrow(0.675, 0.703)

# ---------- 3. the physics ----------
head(0.843, 'The hot spot moves inside')
def field(x, p, lab):
    geo = geometry(2, p, 3); r = solve(2, p, 3, design(geo, BASE), BASE, field=True); m = r['mesh']; X = m['X']; T = r['T']
    ax = fig.add_axes([x, 0.30, 0.125, 0.125*W/H]); ax.set_aspect('equal'); ax.axis('off'); lev = np.linspace(0, T.max(), 21)
    for k in range(3):
        for sgn in (1, -1):
            c, s_ = np.cos(2*np.pi*k/3), np.sin(2*np.pi*k/3)
            ax.tricontourf(mtri.Triangulation(X[:, 0]*c - sgn*X[:, 1]*s_, X[:, 0]*s_ + sgn*X[:, 1]*c, m['tri']), T, lev, cmap=PARULA)
    for (l, xa, ya, xb, yb) in segments_full(2, p, 3): ax.plot([xa, xb], [ya, yb], color='w', lw=0.75 - 0.12*min(l, 3), solid_capstyle='round')
    j = int(np.argmax(T)); rh, th = np.hypot(*X[j]), np.arctan2(X[j, 1], X[j, 0])
    for k in range(3):
        for sgn in (1, -1): ax.plot(rh*np.cos(sgn*th + 2*np.pi*k/3), rh*np.sin(sgn*th + 2*np.pi*k/3), 'x', color='r', ms=3.5, mew=1.0)
    ax.add_patch(Circle((0, 0), 1, fc='none', ec='k', lw=0.6)); ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.text(0, -1.2, lab, ha='center', va='top', fontsize=FT)
field(0.712, 1, '$p=1$: on the rim')
field(0.850, 3, '$p=3$: inside the disk')
fig.text(0.843, 0.075, '$\\times$ hot spot\nthermal gain stagnates beyond $p=3$', ha='center', va='center', fontsize=FT, color='0.25')
fig.savefig(OUT + 'graphical_abstract.pdf'); fig.savefig(OUT + 'graphical_abstract.png', dpi=300)
print('graphical abstract written to', OUT)
