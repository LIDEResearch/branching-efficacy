"""Branching Efficacy under the three operating conditions of Section 4.3 (bifurcations, baseline).
(a) against the branching level for three initial channels; (b) cells of the (n0, p) map where branching pays off under each condition.
Input: results/operating_conditions.csv (alt_constraints.py). Output: ../figures/laminar/Operating_*.pdf"""
import numpy as np, pandas as pd
from matplotlib.patches import Patch
from figstyle import *
D = pd.read_csv('results/operating_conditions.csv'); D = D[D.b == 2]; OUT = '../figures/laminar/'
COND = (('eW', 'equal pumping power', LINES[0], 'o'), ('eRe', 'equal inlet Reynolds number', 'k', '^'), ('eM', 'equal mass flow rate', LINES[1], 's'))
g = D[D.n0 == 3].sort_values('p'); fig, ax = print_figure(0.75, 0.62)
for k, lab, col, mk in COND: ax.plot([0] + list(g.p), [1] + list(g[k]), '-', color=col, marker=mk, mfc='w', mew=0.9, ms=4.5, lw=1.3, label=lab)
ax.axhline(1, color='0.35', ls=(0, (4, 3)), lw=0.8, zorder=1); ax.set_xticks(range(0, 11)); ax.set_xlim(-0.3, 10.3); ax.set_ylim(0, 11.5)
ax.set_xlabel('Branching level, $p$'); ax.set_ylabel(LAB['eff']); ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.55), fontsize=TICK_PT, frameon=False, handlelength=1.8, labelspacing=0.3)
save(fig, OUT + 'Operating_Efficacy_vs_p_b2_n03.pdf')
n0v = np.arange(3, 31); pv = np.arange(1, 11); Z = np.zeros((len(pv), len(n0v)))
for _, r in D.iterrows(): Z[int(r.p)-1, int(r.n0)-3] = int(r.eW > 1) + int(r.eRe > 1) + int(r.eM > 1)
assert all((r.eM <= 1) or (r.eRe > 1) for _, r in D.iterrows()) and (D.eW > 1).all()      # the three regions are nested
from matplotlib.colors import ListedColormap
col = ['#c6dbef', '#6baed6', '#08519c']; fig, ax = print_figure(0.75, 0.74)
ax.imshow(Z, origin='lower', extent=[2.5, 30.5, 0.5, 10.5], aspect='auto', cmap=ListedColormap(col), vmin=0.5, vmax=3.5, interpolation='nearest')
ax.set_xlabel('Initial channels, $n_0$'); ax.set_ylabel('Branching level, $p$'); ax.set_xticks([5, 10, 15, 20, 25, 30]); ax.set_yticks(range(1, 11))
n = [(Z >= k).sum() for k in (1, 2, 3)]
ax.legend(handles=[Patch(fc=col[0], ec='0.4', lw=0.4, label=f'at equal pumping power (all {n[0]} cells)'), Patch(fc=col[1], ec='0.4', lw=0.4, label=f'at equal inlet Reynolds number ({n[1]} cells)'),
                   Patch(fc=col[2], ec='0.4', lw=0.4, label=f'at equal mass flow rate ({n[2]} cells)')], loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=TICK_PT, frameon=False, handlelength=1.2, labelspacing=0.25, borderaxespad=0.2)
save(fig, OUT + 'Operating_payoff_map_b2.pdf'); print('written', n)
