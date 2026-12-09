"""Figures of Section 5 (figures/laminar): Efficacy maps, its two factors (thermal gain and pumping ratio) and Efficacy against Svelteness."""
import sys, numpy as np, pandas as pd
from figstyle import *
sys.path.insert(0, '.')
from treedraw import draw_tree
OUT = sys.argv[1] if len(sys.argv) > 1 else '../figures/laminar/'
from stats_feasibility import tag
D = tag(pd.concat([pd.read_csv(f'results/deterministic_b{b}.csv') for b in (2, 3)], ignore_index=True)); D = D[D.n0 <= 30]
def pmax_feasible(b):
    """Deepest feasible branching level for each n0 = 3..30 (geometric limit, L/d >= 1 in every channel)."""
    return np.array([D[(D.b == b) & (D.n0 == n) & D.feas].p.max() for n in range(3, 31)])
def mark_infeasible(ax, b, top):
    """Hatch the cells beyond the geometric limit and draw the limit as a stepped white line."""
    n = np.arange(3, 31); pm = pmax_feasible(b) + 0.5; xs = np.repeat(np.r_[n - 0.5, n[-1] + 0.5], 2)[1:-1]; ys = np.repeat(pm, 2)
    ax.fill_between(xs, ys, top, facecolor='none', edgecolor='w', hatch='////', lw=0, alpha=0.55, zorder=4); ax.plot(xs, ys, color='w', lw=1.1, zorder=5)
PMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 10
def grid(b, m, pv):
    n0v = np.arange(3, 31); Z = np.array([[D[(D.b == b) & (D.p == p) & (D.n0 == n)][m].values[0] for n in n0v] for p in pv]); return n0v, Z
# --- metric against Svelteness (thesis style) ---
def sv_scatter(m, fn, ylab):
    FT, FL, FA = 10, 12, 10                       # printed sizes: tick labels, axis labels, annotations (canvas = printed size)
    fig, ax = figure('single'); style(ax, 'single', 'in'); ax.tick_params(top=True, right=True, which='both', labelsize=FT)
    import matplotlib.colors as mc
    fill = lambda col, p: tuple(1 - (1 - np.array(mc.to_rgb(col)))*(1 - (max(p, 1) - 1)/9.0))    # full colour at p <= 1, white at p = 10
    for b, col, mk in ((3, 'r', '^'), (2, 'k', 'o')):
        for p in range(0, 11):
            g = D[(D.b == b) & (D.p == p) & D.feas].sort_values('n0')
            if not len(g): continue
            ax.plot(g.Sv, g[m], '-', color=col, lw=0.4, marker=mk, ms=2.6, mfc=fill(col, p), mec=col, mew=0.4, label=f'$b={b}$' if p == 0 else None, zorder=3 if b == 2 else 2)
    LOG = m in ('zeta', 'psi')                    # logarithmic axis only where the metric spans orders of magnitude
    if LOG: ax.set_yscale('log')
    ax.set_xlabel(LAB['Sv'], fontsize=FL); ax.set_ylabel(ylab.replace('Scaled Svelteness', 'Scaled\nSvelteness'), fontsize=FL)
    x0, x1 = ax.get_xlim(); ax.set_xlim(x0 - 0.12*(x1-x0), x1 + 0.15*(x1-x0)); y0, y1 = ax.get_ylim()
    if LOG: ax.set_ylim(y0/(y1/y0)**(0.62 if m == 'zeta' else 0.85), y1*(y1/y0)**0.22); plain_log_ticks(ax)
    else: ax.set_ylim(0, y1 + 0.08*(y1-y0))
    if m != 'zeta': ax.set_xlim(x0 - 0.55*(x1-x0), x1 + 0.10*(x1-x0))     # same Svelteness range in the three panels of the metrics figure
    g0 = D[(D.b == 2) & (D.p == 0)]; ax.annotate('$p=0$', (g0.Sv.iloc[0], g0[m].max()), xytext=(0, 5) if LOG else (0, -11), textcoords='offset points', ha='center', fontsize=FA)
    # key (replaces the legend): rows = branching number, columns = branching level; fill fades from full colour (p = 1) to white (p = 10)
    key = ax.inset_axes(([0.33, 0.035, 0.65, 0.31] if m == 'zeta' else [0.39, 0.03, 0.59, 0.28]) if LOG else [0.02, 0.67, 0.58, 0.31]); key.set_xlim(-4.6, 11.6); key.set_ylim(-0.75, 2.75); key.set_xticks([]); key.set_yticks([]); key.set_zorder(8)
    for sp in key.spines.values(): sp.set_linewidth(0.6)
    for k, (b, col, mk) in enumerate(((2, 'k', 'o'), (3, 'r', '^'))):
        y = 1 - k; key.plot(range(1, 11), [y]*10, '-', color=col, lw=0.4, zorder=1)
        for p in range(1, 11): key.plot(p, y, mk, ms=3.6, mfc=fill(col, p), mec=col, mew=0.5, zorder=2)
        key.text(-4.2, y, f'$b={b}$', fontsize=FA-1, ha='left', va='center')
    for p in (1, 4, 7, 10): key.text(p, 1.55, f'{p}', fontsize=FA-1, ha='center', va='bottom')
    key.text(-4.2, 1.55, '$p$', fontsize=FA-1, ha='left', va='bottom')
    xa = (2.75 if m == 'zeta' else 1.9) if LOG else float(D[D.feas & (D.p > 0)].Sv.min()) - 0.25;  ya = ax.get_ylim()[0]*(y1/y0)**0.12 if LOG else 0.09*ax.get_ylim()[1]
    ax.annotate('', (xa-0.5, ya), xytext=(xa, ya), arrowprops=dict(arrowstyle='->', lw=0.6)); ax.text(xa-0.25, ya*(y1/y0)**0.03 if LOG else ya + 0.02*ax.get_ylim()[1], '$n_0$', fontsize=FA, ha='center', va='bottom')
    save(fig, OUT+fn)
sv_scatter('eff', 'Efficacy_vs_Sv_Re1000.pdf', LAB['eff'])
# --- filled contour maps over (n0, p) ---
def cmap_fig(b, m, fn, lab, pv, kind='thesis', iso=False):
    n0v, Z = grid(b, m, pv); fig, ax = figure(kind)
    lev = np.linspace(Z.min(), Z.max(), 21); cs = ax.contourf(n0v, pv, Z, lev, cmap=PARULA)
    for c in cs.collections if hasattr(cs, 'collections') else []: c.set_edgecolor('face')
    if iso:
        Zl = Z.copy().astype(float); Zl[0, :] = np.nan
        if np.nanmin(Zl) < 1 < np.nanmax(Zl):
            c1 = ax.contour(n0v, pv, Zl, [1.0], colors='k', linewidths=1.0); ax.clabel(c1, fmt='%g', fontsize=9)
    mark_infeasible(ax, b, pv[-1])
    if iso:
        # inset: drawing of the feasible tree with the highest Branching Efficacy of the map
        f = D[(D.b == b) & D.feas & (D.p > 0)]; bp, bn = int(f.p[f.eff.idxmax()]), int(f.n0[f.eff.idxmax()])
        ins = ax.inset_axes([0.54, 0.50, 0.44, 0.48]); ins.set_facecolor('#3b2a9c'); ins.patch.set_alpha(1.0); ins.set_zorder(6)
        tr = ins.inset_axes([0.06, 0.0, 0.88, 0.80]); draw_tree(tr, b, bp, bn, color='w', lw=0.9, rim_lw=0.7); ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values(): sp.set_color('w'); sp.set_linewidth(0.6)
        ins.text(0.5, 0.90, r'$p=%d$, $n_0=%d$' % (bp, bn), transform=ins.transAxes, color='w', fontsize=8, ha='center', va='center')
    from matplotlib.ticker import MaxNLocator
    cb = colorbar(fig, ax, cs, SYM[m], kind); cb.locator = MaxNLocator(5); cb.update_ticks()
    ax.set_xlabel('Initial channels, $n_0$'); ax.set_ylabel('Branching level, $p$'); ax.set_xlim(3, 30); ax.set_ylim(pv[0], pv[-1]); ax.set_yticks(pv[::2] if len(pv) > 7 else pv)
    ax.set_xticks([5, 10, 15, 20, 25, 30]); save(fig, OUT+fn)
D['gain'] = D.eff*D.Wt                         # thermal gain Theta/Theta_ref
for b in (2, 3):
    cmap_fig(b, 'eff', f'Efficacy_contour_b{b}_Re1000_iso.pdf', LAB['eff'], list(range(0, PMAX+1)), kind='iso', iso=True)
    cmap_fig(b, 'gain', f'ThermalGain_contour_b{b}_Re1000.pdf', '', list(range(0, PMAX+1)))
    cmap_fig(b, 'Wt', f'PumpingRatio_contour_b{b}_Re1000.pdf', '', list(range(0, PMAX+1)))
# --- the two factors and Branching Efficacy against the branching level (b = 2, n0 = 3): one axis, all are ratios to the reference ---
g = D[(D.b == 2) & (D.n0 == 3)].sort_values('p'); fig, ax = print_figure(0.75, 0.62); gf = g[g.feas]; gi = g[g.p >= gf.p.max()]
for m, lab, col, mk in (('gain', r'thermal gain, $\Theta/\Theta_{\mathrm{ref}}$', LINES[0], 'o'), ('Wt', r'pumping-power ratio, $\tilde{W}$', LINES[1], 's'), ('eff', r'Branching Efficacy, $\tilde{\zeta}$', 'k', '^')):
    ax.plot(gi.p, gi[m], ':', color=col, marker=mk, mfc='w', mew=0.6, ms=3.6, lw=0.9, alpha=0.55); ax.plot(gf.p, gf[m], '-', color=col, marker=mk, mfc='w', mew=0.9, ms=4.5, lw=1.3, label=lab)
ax.axvline(gf.p.max() + 0.5, color='0.4', lw=0.7, ls=(0, (1, 2))); ax.text(gf.p.max() + 0.62, 11.3, 'not feasible', fontsize=TICK_PT, color='0.3', va='center', ha='left')
ax.axhline(1, color='0.35', ls=(0, (4, 3)), lw=0.8, zorder=1); ax.set_xticks(range(0, 11)); ax.set_xlim(-0.3, 10.3); ax.set_ylim(0, 12); ax.set_xlabel('Branching level, $p$'); ax.set_ylabel('Ratio to the reference')
ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.58), fontsize=TICK_PT, frameon=False, handlelength=1.8, borderaxespad=0.4, labelspacing=0.3)
save(fig, OUT + 'Factors_vs_p_b2_n03.pdf')
print('laminar figures written to', OUT)
