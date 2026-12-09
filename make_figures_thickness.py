"""Figures of Section 5 (figures/thickness) and supplementary curves (supplementary/thickness_vs_n0), original design.
Levels beyond the geometric limit (tree or reference cannot be built) are dotted on a grey band."""
import os, numpy as np, pandas as pd
from figstyle import *
A = pd.read_csv('results/thickness_paper.csv'); Dn = pd.read_csv('results/thickness_dense.csv')
OUT = '../figures/thickness/'; SUP = '../supplementary/thickness_vs_n0/'; os.makedirs(SUP, exist_ok=True)
show = [1e-6, 1e-5, 1e-4, 1e-3]; msz = [12, 24, 48, 96]; names = [('eff', 'Efficacy')]
lab_t = lambda t: r'$%g\,\mu$m' % (t*1e6)
# Fig. 7: drawn at the printed size (0.48 of the text width) with labels of the size of the main text.
# Thickness is an ordered quantity: one hue from light (thin) to dark (thick), plus a different marker per thickness.
SEQ = ['#9ecae1', '#4f9bcb', '#1f6fb2', '#08306b']; MK = ['o', 's', '^', 'D']
SHORT = dict(psi=r'$\Psi$', eff='Branching\n' r'Efficacy, $\tilde{\zeta}$', psit=r'$\tilde{\Psi}$')
def unity(ax):
    ax.axhline(1, color='0.35', ls=(0, (4, 3)), lw=0.8, zorder=1)
for m, fn in names:
    fig, ax = print_figure(0.75, 0.62); ax.set_yscale('log')
    if m != 'psi': unity(ax)
    for k, t in enumerate(show):
        g = A[(np.isclose(A.t, t)) & (A.n0 == 3)].sort_values('p'); pm = int(g[(g.feasible > 0) & (g.ref_ok > 0)].p.max())
        ax.plot(g.p[g.p <= pm], g[m][g.p <= pm], '-', color=SEQ[k], lw=1.3, marker=MK[k], ms=4.6, mfc=SEQ[k], mec='w', mew=0.5, label=lab_t(t), zorder=3)
        ax.plot(g.p[g.p >= pm], g[m][g.p >= pm], ':', color=SEQ[k], lw=0.9, marker=MK[k], ms=3.0, mfc='w', mec=SEQ[k], mew=0.5, alpha=0.6, zorder=2)   # cannot be built
        yl = g[m].iloc[-1]*(1.12 if t > 5e-4 else (0.93 if 5e-5 < t <= 5e-4 else 1.0))                      # the two thickest curves end close together
        ax.text(10.45, yl, lab_t(t), fontsize=TICK_PT, color='k', ha='left', va='center')     # direct label instead of a legend
    ax.axvspan(pm + 0.5, 10.5, color='0.92', zorder=0); ax.text((pm + 10.5)/2 + 0.25, 0.66, 'cannot be built', transform=ax.get_xaxis_transform(), fontsize=TICK_PT, va='center', ha='center')
    ax.set_xlim(-0.3, 14.6); ax.set_xticks(range(0, 11, 2)); ax.set_xlabel('Branching level, $p$'); ax.set_ylabel(SHORT[m]); plain_log_ticks(ax)
    save(fig, OUT + f'{fn}_vs_p_b2_n03_v2.pdf')
# Efficacy against thickness on the dense grid: linear axis (the range is one order of magnitude at most)
fig, ax = print_figure(0.75, 0.62); ax.set_xscale('log'); unity(ax)
PC = ['#0072BD', '#D95319', '#EDB120']
for p, mk in zip((1, 2, 3), ('o', 's', '^')):
    g = Dn[Dn.p == p].sort_values('t'); ax.plot(g.t*1e6, g.eff, '-', marker=mk, color=PC[p-1], mfc='w', mew=0.9, ms=4.2, lw=1.3, markevery=2, label=f'$p={p}$')
ax.set_ylim(0, None); ax.set_xlabel(r'Disk thickness, $t$ [$\mu$m]'); ax.set_ylabel(SHORT['eff'])
for p in (1, 2, 3):
    g = Dn[Dn.p == p].sort_values('t'); ax.text(1500, g.eff.iloc[-1], f'$p={p}$', fontsize=TICK_PT, ha='left', va='center')
ax.text(1500, 0.86, '$p=0$', fontsize=TICK_PT, ha='left', va='center')     # the dashed unity line is the unbranched layout
ax.set_xlim(1, 6500); ax.set_xticks([1, 10, 100, 1000])
save(fig, OUT + 'Efficacy_vs_t_b2_n03_v2.pdf')
# supplementary: metric against n0 for every p
for m, fn in names:
    for p in range(0, 11):
        fig, ax = figure('new'); ax.set_xscale('log'); ax.set_yscale('log')
        if m != 'psi': ax.axhline(1, color='k', ls=':', lw=1)
        for k, t in enumerate(show):
            g = A[(np.isclose(A.t, t)) & (A.p == p)].sort_values('n0'); ax.plot(g.n0, g[m], '-', color=LINES[k], lw=1.5, label=lab_t(t))
        ax.set_xlim(3, 360); ax.set_title(f'$p={p}$', fontsize=15); ax.set_xlabel('Initial Channels, $n_0$'); ax.set_ylabel(LAB[m]); plain_log_ticks(ax)
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
        ax.xaxis.set_major_locator(FixedLocator([3, 10, 30, 100, 360])); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); ax.xaxis.set_minor_formatter(NullFormatter())
        if p == 0: ax.legend(loc='best', fontsize=11).get_frame().set_linewidth(1)
        save(fig, SUP + f'{fn}_vs_n0_b2_p{p}_v2.pdf')
print('thickness figures written')
