"""Branching Efficacy under the three operating conditions of Section 4.3 (bifurcations, baseline).
(a) against the branching level for three initial channels; (b) cells of the (n0, p) map where branching pays off under each condition.
Input: results/operating_conditions.csv (alt_constraints.py). Output: ../figures/laminar/Operating_*.pdf"""
import numpy as np, pandas as pd
from matplotlib.patches import Patch
from figstyle import *
from stats_feasibility import load_det
D = pd.read_csv('results/operating_conditions.csv'); D = D[D.b == 2]; OUT = '../figures/laminar/'
F = load_det(); F = F[(F.b == 2) & (F.n0 <= 30) & (F.p > 0)][['p', 'n0', 'feas']]; D = D.merge(F, on=['p', 'n0'])      # feasibility is geometric: the same under the three conditions
COND = (('eW', 'equal pumping power', LINES[0], 'o'), ('eRe', 'equal inlet Reynolds number', 'k', '^'), ('eM', 'equal mass flow rate', LINES[1], 's'))
g = D[D.n0 == 3].sort_values('p'); gf = g[g.feas]; gi = g[g.p >= gf.p.max()]; fig, ax = print_figure(0.75, 0.62)
for k, lab, col, mk in COND:
    ax.plot(gi.p, gi[k], ':', color=col, marker=mk, mfc='w', mew=0.6, ms=3.6, lw=0.9, alpha=0.55); ax.plot([0] + list(gf.p), [1] + list(gf[k]), '-', color=col, marker=mk, mfc='w', mew=0.9, ms=4.5, lw=1.3, label=lab)
ax.axvline(gf.p.max() + 0.5, color='0.4', lw=0.7, ls=(0, (1, 2))); ax.text(gf.p.max() + 0.62, 10.9, 'not feasible', fontsize=TICK_PT, color='0.3', va='center', ha='left')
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
Fz = np.zeros_like(Z, dtype=bool)
for _, r in D.iterrows(): Fz[int(r.p)-1, int(r.n0)-3] = bool(r.feas)
n = [int(((Z >= k) & Fz).sum()) for k in (1, 2, 3)]; pm = np.array([Fz[:, j].sum() for j in range(Z.shape[1])]) + 0.5; xs = np.repeat(np.r_[n0v - 0.5, n0v[-1] + 0.5], 2)[1:-1]; ys = np.repeat(pm, 2)
ax.fill_between(xs, ys, 10.5, facecolor='none', edgecolor='w', hatch='////', lw=0, alpha=0.8, zorder=4); ax.plot(xs, ys, color='k', lw=1.0, zorder=5)
print('feasible cells', int(Fz.sum()), '; pays off (feasible): equal W', n[0], ', equal Re', n[1], ', equal mdot', n[2], '; all cells:', [int((Z >= k).sum()) for k in (1, 2, 3)])
fm = D[D.feas]; print('feasible, equal mdot: eff range %.2f..%.2f; p = 1: %.2f..%.2f; best level per n0:' % (fm.eM.min(), fm.eM.max(), fm[fm.p == 1].eM.min(), fm[fm.p == 1].eM.max()), {int(k): int(v.loc[v.eM.idxmax()].p) for k, v in fm.groupby('n0')}); print('feasible, equal W: eff range %.2f..%.2f; ReM max %.0f; ReW min %.0f' % (fm.eW.min(), fm.eW.max(), fm.ReM.max(), fm.ReW.min()))
print(g[['p', 'gRe', 'wRe', 'eRe', 'ReM', 'gM', 'wM', 'eM', 'ReW', 'eW', 'feas']].round(2).to_string(index=False))
ax.legend(handles=[Patch(fc=col[0], ec='0.4', lw=0.4, label=f'at equal pumping power ({n[0]} cells)'), Patch(fc=col[1], ec='0.4', lw=0.4, label=f'at equal inlet Reynolds number ({n[1]} cells)'),
                   Patch(fc=col[2], ec='0.4', lw=0.4, label=f'at equal mass flow rate ({n[2]} cells)')], loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=TICK_PT, frameon=False, handlelength=1.2, labelspacing=0.25, borderaxespad=0.2, title='feasible cells where branching pays off', title_fontsize=TICK_PT)
save(fig, OUT + 'Operating_payoff_map_b2.pdf'); print('written', n)
