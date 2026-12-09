"""Branching Efficacy under the three operating conditions of Section 4.3 (bifurcations, baseline).
(a) against the branching level for three initial channels (dotted beyond the geometric limit); (b) cells of the (n0, p) map where
branching pays off under each condition, with the cells that cannot be built hatched (counts are over the feasible cells).
Input: results/operating_conditions.csv (alt_constraints.py). Output: ../figures/laminar/Operating_*.pdf"""
import numpy as np, pandas as pd
from matplotlib.patches import Patch
from figstyle import *
D = pd.read_csv('results/operating_conditions.csv'); D = D[D.b == 2]; OUT = '../figures/laminar/'; N0EX = 3
COND = (('eW', 'equal pumping power', LINES[0], 'o'), ('eRe', 'equal inlet Reynolds number', 'k', '^'), ('eM', 'equal mass flow rate', LINES[1], 's'))
g = D[D.n0 == N0EX].sort_values('p'); pm = int(g[g.feasible].p.max()); fig, ax = print_figure(0.75, 0.62)
for k, lab, col, mk in COND:
    ax.plot([0] + list(g.p[g.p <= pm]), [1] + list(g[k][g.p <= pm]), '-', color=col, marker=mk, mfc='w', mew=0.9, ms=4.5, lw=1.3, label=lab)
    ax.plot(g.p[g.p >= pm], g[k][g.p >= pm], ':', color=col, marker=mk, mfc='w', mec=col, mew=0.5, ms=3.2, lw=0.9, alpha=0.6)
ax.axvspan(pm + 0.5, 10.5, color='0.92', zorder=0); ax.text((pm + 10.5)/2 + 0.25, 0.6, 'cannot be built', transform=ax.get_xaxis_transform(), fontsize=TICK_PT, va='center', ha='center')
ax.axhline(1, color='0.35', ls=(0, (4, 3)), lw=0.8, zorder=1); ax.set_xticks(range(0, 11)); ax.set_xlim(-0.3, 10.3); ax.set_ylim(0, None)
ax.set_xlabel('Branching level, $p$'); ax.set_ylabel(LAB['eff']); ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.55), fontsize=TICK_PT, frameon=False, handlelength=1.8, labelspacing=0.3)
save(fig, OUT + f'Operating_Efficacy_vs_p_b2_n0{N0EX}.pdf')
n0v = np.arange(3, 31); pv = np.arange(1, 11); Z = np.zeros((len(pv), len(n0v))); OK = np.zeros_like(Z, bool)
for _, r in D.iterrows():
    Z[int(r.p)-1, int(r.n0)-3] = int(r.eW > 1) + int(r.eRe > 1) + int(r.eM > 1); OK[int(r.p)-1, int(r.n0)-3] = bool(r.feasible)
F = D[D.feasible]
print('nested on the feasible cells:', all((r.eM <= 1) or (r.eRe > 1) for _, r in F.iterrows()), ' equal pumping power pays off everywhere:', bool((F.eW > 1).all()))
from matplotlib.colors import ListedColormap
col = ['#c6dbef', '#6baed6', '#08519c']; fig, ax = print_figure(0.75, 0.74)
ax.imshow(np.where(Z > 0, Z, np.nan), origin='lower', extent=[2.5, 30.5, 0.5, 10.5], aspect='auto', cmap=ListedColormap(col), vmin=0.5, vmax=3.5, interpolation='nearest')
hatch_infeasible(ax, n0v, pv, OK)
ax.set_xlabel('Initial channels, $n_0$'); ax.set_ylabel('Branching level, $p$'); ax.set_xticks([5, 10, 15, 20, 25, 30]); ax.set_yticks(range(1, 11))
n = [int(((Z >= k) & OK).sum()) for k in (1, 2, 3)]; nf = int(OK.sum())
ax.legend(handles=[Patch(fc=col[0], ec='0.4', lw=0.4, label=f'at equal pumping power ({n[0]} of {nf} feasible cells)'), Patch(fc=col[1], ec='0.4', lw=0.4, label=f'at equal inlet Reynolds number ({n[1]} cells)'),
                   Patch(fc=col[2], ec='0.4', lw=0.4, label=f'at equal mass flow rate ({n[2]} cells)'), Patch(fc='w', ec='0.25', hatch='////', lw=0.4, label='cannot be built')],
          loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=TICK_PT, frameon=False, handlelength=1.2, labelspacing=0.25, borderaxespad=0.2)
save(fig, OUT + 'Operating_payoff_map_b2.pdf'); print('written', n, 'of', nf)
