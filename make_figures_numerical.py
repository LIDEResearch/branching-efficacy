"""Figures of Section 3, numerical solution (figures/numerical): model sketch, computational domain and mesh, stream balance on a channel edge,
temperature fields and profiles along a flow path. Canvases at the printed size (labels at the size of the main text)."""
import os, sys, numpy as np
sys.path.insert(0, '.')
from figstyle import *
import matplotlib.tri as mtri
from matplotlib.patches import Rectangle, FancyArrowPatch, Wedge, Circle
from mbrsfs import BASE
from mbrsfs.geometry import geometry
from mbrsfs.hydraulics import design
from mbrsfs.thermal import solve, _tree, R_IN, nu_developing
OUT = '../figures/numerical/'; os.makedirs(OUT, exist_ok=True)
W48 = 0.48*TEXT_WIDTH_PT/72; LEVC = ['#0072BD', '#D95319', '#EDB120', '#7E2F8E']
def blank(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_aspect('equal'); ax.axis('off'); return fig, ax
def arrow(ax, a, b_, col='k', lw=0.8, ms=7): ax.add_patch(FancyArrowPatch(a, b_, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=col, shrinkA=0, shrinkB=0))
def segments_full(b, p, n0):
    geo = geometry(b, p, n0); S = []
    for sg in _tree(geo, p):
        (ra, ta), (re, te) = sg['a'], sg['e']
        for sgn in ((1, -1) if (abs(ta) > 1e-12 or abs(te) > 1e-12) else (1,)):
            for k in range(n0):
                r0 = 2*np.pi*k/n0; S.append((sg['level'], ra*np.cos(sgn*ta+r0), ra*np.sin(sgn*ta+r0), re*np.cos(sgn*te+r0), re*np.sin(sgn*te+r0)))
    return S
# ---------- B1a: cross-section of the plate ----------
fig, ax = blank(W48, 0.62*W48); ax.set_xlim(-0.25, 4.25); ax.set_ylim(-1.05, 1.75)
ax.add_patch(Rectangle((0, 0), 4, 0.5, fc='0.88', ec='k', lw=0.8))
for x in np.linspace(0.25, 3.75, 8): arrow(ax, (x, 1.05), (x, 0.56), col='#D95319')
ax.text(2, 1.18, r"imposed heat flux $q''$", ha='center', va='bottom', fontsize=TICK_PT, color='#D95319')
for x0 in (0.0, 0.2): pass
ax.plot([0, 4], [-0.05, -0.05], color='k', lw=0.8); [ax.plot([x, x-0.12], [-0.05, -0.2], color='k', lw=0.5) for x in np.linspace(0.1, 4, 27)]
ax.text(2, -0.32, 'insulated face', ha='center', va='top', fontsize=TICK_PT)
for xc in (0.7, 3.3):
    ax.add_patch(Circle((xc, 0.25), 0.09, fc='#0072BD', ec='k', lw=0.6, zorder=5))
ax.text(0.7, -0.72, 'channel\n(line sink)', ha='center', va='center', fontsize=TICK_PT, color='#0072BD'); ax.plot([0.7, 0.7], [-0.5, 0.14], color='#0072BD', lw=0.5)
for xa, xb in ((1.9, 0.86), (2.1, 3.14)): arrow(ax, (xa, 0.25), (xb, 0.25), col='k', lw=1.0, ms=8)
ax.text(2.0, 0.25, r"$q'_x$", ha='center', va='center', fontsize=TICK_PT, bbox=dict(fc='0.88', ec='none', pad=0.6))
ax.annotate('', (4.12, 0.5), (4.12, 0.0), arrowprops=dict(arrowstyle='<->', lw=0.6)); ax.text(4.18, 0.25, '$t$', fontsize=TICK_PT, va='center')
ax.annotate('', (0.7, 0.72), (3.3, 0.72), arrowprops=dict(arrowstyle='<->', lw=0.6)); ax.text(2.0, 0.74, '$s$', fontsize=TICK_PT, ha='center', va='bottom')
fig.savefig(OUT + 'N1a_cross_section.pdf'); plt.close(fig)
# ---------- B1b: disc, tree and computational domain ----------
b, p, n0 = 2, 2, 3; geo = geometry(b, p, n0)
fig, ax = blank(W48, 0.92*W48); ax.set_xlim(-1.08, 1.78); ax.set_ylim(-1.3, 1.3)
ax.add_patch(Circle((0, 0), 1, fc='0.93', ec='k', lw=0.8)); ax.add_patch(Wedge((0, 0), 1, 0, 180/n0, fc='#fff2b3', ec='#b8860b', lw=0.8, zorder=2))
for (lev, xa, ya, xb, yb) in segments_full(b, p, n0): ax.plot([xa, xb], [ya, yb], color=LEVC[lev], lw=1.4 - 0.3*lev, solid_capstyle='round', zorder=3)
ax.plot(0, 0, 'o', ms=3, color='k', zorder=4); ax.annotate('inlet', (0, 0), xytext=(-0.45, -0.12), fontsize=TICK_PT, ha='center', va='center', arrowprops=dict(arrowstyle='-', lw=0.5))
ax.annotate('computational\ndomain', (0.62, 0.42), xytext=(1.25, 1.02), fontsize=TICK_PT, ha='center', va='center', arrowprops=dict(arrowstyle='-', lw=0.5))
ax.annotate(r'$\theta=\pi/n_0$', (0.5*np.cos(np.pi/3), 0.5*np.sin(np.pi/3)), xytext=(-0.35, 1.13), fontsize=TICK_PT, ha='center', arrowprops=dict(arrowstyle='-', lw=0.5))
ax.annotate(r'$\theta=0$', (0.75, 0.0), xytext=(1.25, -0.35), fontsize=TICK_PT, ha='center', arrowprops=dict(arrowstyle='-', lw=0.5))
ax.text(0, -1.05, 'insulated rim', fontsize=TICK_PT, ha='center', va='top')
for lev in range(p+1): ax.plot([1.08, 1.22], [0.42-0.17*lev]*2, color=LEVC[lev], lw=1.4-0.3*lev); ax.text(1.26, 0.42-0.17*lev, f'level {lev}', fontsize=TICK_PT-1, va='center')
fig.savefig(OUT + 'N1b_domain.pdf'); plt.close(fig)
# ---------- B2a: mesh of the half-sector ----------
hyd = design(geo, BASE); r = solve(b, p, n0, hyd, BASE, field=True); m = r['mesh']; X = m['X']
fig, ax = blank(W48, 0.92*W48); ax.set_xlim(-0.06, 1.14); ax.set_ylim(-0.14, 1.0)
ax.triplot(X[:, 0], X[:, 1], m['tri'], color='0.55', lw=0.3)
lev = m['lev'][m['cid']]
for (a_, b_), l in zip(m['ea'], lev): ax.plot(X[[a_, b_], 0], X[[a_, b_], 1], color=LEVC[l], lw=1.6, solid_capstyle='round')
ch = np.unique(m['ea']); ax.plot(X[ch, 0], X[ch, 1], 'o', ms=1.6, color='k', zorder=5)
ax.text(0.55, -0.035, 'symmetry: half of the level-0 channel', fontsize=TICK_PT-1, ha='center', va='top')
ax.text(0.2, 0.52, 'symmetry', fontsize=TICK_PT-1, ha='center', va='center', rotation=60)
ax.text(0.925, 0.535, 'insulated rim', fontsize=TICK_PT-1, ha='center', va='center', rotation=-60)
ax.text(0.03, 0.9, f'{len(X)} nodes\n{len(m["tri"])} elements\n{len(m["ea"])} channel edges', fontsize=TICK_PT-1, ha='left', va='top')
fig.savefig(OUT + 'N2a_mesh.pdf'); plt.close(fig)
# ---------- B2b: energy balance on a channel edge ----------
fig, ax = blank(W48, 0.92*W48); ax.set_xlim(-0.55, 4.6); ax.set_ylim(-2.35, 3.5)
pa, pb = np.array([0.6, 0.5]), np.array([3.4, 0.5])
for q_ in ((2.0, 2.4), (2.0, -1.4)): ax.add_patch(plt.Polygon([pa, pb, q_], fc='0.93', ec='0.55', lw=0.5))
ax.plot([pa[0], pb[0]], [0.5, 0.5], color=LEVC[0], lw=3, solid_capstyle='butt', zorder=3)
for pt, nm in ((pa, 'a'), (pb, 'b')): ax.plot(*pt, 'o', ms=4.5, color='k', zorder=5)
ax.text(pa[0]-0.1, 0.72, r'$T_a$', fontsize=TEXT_PT, ha='right', va='bottom'); ax.text(pb[0]+0.1, 0.72, r'$T_b$', fontsize=TEXT_PT, ha='left', va='bottom')
arrow(ax, (-0.45, 0.5), (0.45, 0.5), col=LEVC[0], lw=1.2, ms=9); arrow(ax, (3.55, 0.5), (4.45, 0.5), col=LEVC[0], lw=1.2, ms=9)
ax.text(0.0, 0.22, r'$T_{f,a}$', fontsize=TEXT_PT, ha='center', va='top', color=LEVC[0]); ax.text(4.0, 0.22, r'$T_{f,b}$', fontsize=TEXT_PT, ha='center', va='top', color=LEVC[0])
for x in (1.3, 2.0, 2.7): arrow(ax, (x, 1.25), (x, 0.62), col='#D95319'); arrow(ax, (x, -0.25), (x, 0.38), col='#D95319')
ax.text(2.0, 1.45, r'$G\,(\bar T_w-T_{f,a})$', fontsize=TEXT_PT, ha='center', va='bottom', color='#D95319')
ax.annotate('', (pa[0], -1.65), (pb[0], -1.65), arrowprops=dict(arrowstyle='<->', lw=0.6)); ax.text(2.0, -1.75, r'edge length $\ell$', fontsize=TICK_PT, ha='center', va='top')
ax.text(2.0, 2.6, r'$\bar T_w=\frac{1}{2}(T_a+T_b)$', fontsize=TEXT_PT, ha='center', va='bottom')
fig.savefig(OUT + 'N2b_edge.pdf'); plt.close(fig)
# ---------- B3: temperature fields on the whole disc ----------
def field(b, p, n0, fn):
    geo = geometry(b, p, n0); hyd = design(geo, BASE); r = solve(b, p, n0, hyd, BASE, field=True); m = r['mesh']; X = m['X']; T = r['T']
    fig, ax = plt.subplots(figsize=(W48, 0.86*W48), layout='constrained'); ax.set_aspect('equal'); ax.axis('off')
    lev = np.linspace(0, T.max(), 21)
    for k in range(n0):
        for sgn in (1, -1):
            c, s_ = np.cos(2*np.pi*k/n0), np.sin(2*np.pi*k/n0); x = X[:, 0]*c - sgn*X[:, 1]*s_; y = X[:, 0]*s_ + sgn*X[:, 1]*c
            cs = ax.tricontourf(mtri.Triangulation(x, y, m['tri']), T, lev, cmap=PARULA)
    for (l, xa, ya, xb, yb) in segments_full(b, p, n0): ax.plot([xa, xb], [ya, yb], color='w', lw=0.9 - 0.15*min(l, 3), solid_capstyle='round')
    i = int(np.argmax(T)); rh, th = np.hypot(*X[i]), np.arctan2(X[i, 1], X[i, 0])
    for k in range(n0):
        for sgn in (1, -1): ax.plot(rh*np.cos(sgn*th + 2*np.pi*k/n0), rh*np.sin(sgn*th + 2*np.pi*k/n0), 'x', color='k', ms=4, mew=0.9)
    ax.add_patch(Circle((0, 0), 1, fc='none', ec='k', lw=0.8))
    from matplotlib.ticker import MaxNLocator
    cb = fig.colorbar(cs, ax=ax, pad=0.02, fraction=0.06); cb.set_label(r'$\tilde T$', fontsize=TEXT_PT); cb.ax.tick_params(labelsize=TICK_PT, length=2.5, width=0.5); cb.locator = MaxNLocator(4); cb.update_ticks(); cb.outline.set_linewidth(0.6)
    fig.savefig(OUT + fn); plt.close(fig); return r, hyd
r1, _ = field(2, 1, 3, 'N3a_field_p1.pdf'); r3, hyd3 = field(2, 3, 3, 'N3b_field_p3.pdf')
# ---------- B4: wall and stream temperature and Nusselt number along one flow path (b = 2, p = 3, n0 = 3) ----------
m = r3['mesh']; X = m['X']; loc = {n: j for j, n in enumerate(r3['chn'])}; nxt = {}
for i, (a_, b_) in enumerate(m['ea']): nxt.setdefault(a_, []).append((b_, i))
node = m['inlet']; s = [0.0]; Tw = [r3['T'][node]]; Tf = [r3['Tf'][loc[node]]]; levs = [0]; Nu = [np.nan]
cls = {(c['level'], c['kind']): c for c in hyd3['classes']}; Pr = BASE['mu']*BASE['cp']/BASE['kf']
while node in nxt:
    b_, i = sorted(nxt[node], key=lambda t: -X[t[0], 1])[0]; c = cls[(m['lev'][m['cid'][i]], 'o')]
    s.append(s[-1] + np.hypot(*(X[b_]-X[node]))); Tw.append(r3['T'][b_]); Tf.append(r3['Tf'][loc[b_]]); levs.append(m['lev'][m['cid'][i]])
    Nu.append(float(nu_developing(m['sb'][i]*BASE['R']/(c['d']*c['Re']*Pr), Pr))); node = b_
s = np.array(s); levs = np.array(levs)
fig, ax = print_figure(1.0, 0.42); Tw = 1e3*np.array(Tw); Tf = 1e3*np.array(Tf); ax.plot(s, Tw, '-', color='k', lw=1.2, label=r'wall, $\tilde T_w$'); ax.plot(s, Tf, '-', color=LEVC[0], lw=1.2, label=r'stream, $\tilde T_f$')
ax.set_xlabel(r'Distance along the flow path, $s/R$'); ax.set_ylabel(r'$\tilde T\times 10^{3}$'); ax.set_xlim(0, s[-1]); ax.set_ylim(0, None)
for l in range(1, 4): ax.axvline(s[np.argmax(levs == l)-1], color='0.6', lw=0.5, ls=(0, (3, 2)))
ax2 = ax.twinx(); ax2.plot(s[1:], Nu[1:], '-', color='#D95319', lw=0.9); ax2.set_ylabel('Nu', fontsize=TEXT_PT, color='#D95319'); ax2.tick_params(labelsize=TICK_PT, colors='#D95319', width=0.6, length=3); print('Nu along the path:', np.round(Nu[1:8], 1), 'max', np.nanmax(Nu[1:])); ax2.set_ylim(0, 1.06*np.nanmax(Nu[1:])); ax.set_ylim(0, 1.3*max(Tw))
ax.legend(loc='lower center', fontsize=TICK_PT, frameon=False, ncol=2, handlelength=1.6, borderaxespad=0.2, columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
fig.savefig(OUT + 'N4_path.pdf'); plt.close(fig)
print('appendix figures written; nodes p=2 mesh:', len(r['mesh']['X']), ' Tm p1, p3:', round(r1['Tm'], 4), round(r3['Tm'], 4), ' hot spot r p3:', round(r3['r_hot'], 2))
