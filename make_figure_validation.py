"""Figure of the comparison with Reddy et al. (2008): maximum disc temperature against the capacity rate of the coolant.
Symbols: their three-dimensional conjugate simulations (markers of their Fig. 3a). Lines: present model with their geometry and grooves
(variant H of verify_reddy2008.py). Output: ../figures/numerical/N5_validation_reddy.pdf"""
import numpy as np, json
from figstyle import *
import verify_reddy2008 as V
COL = ['k', LINES[0], LINES[1], LINES[4], LINES[3]]; MK = ['v', '^', 'o', 's', '*']
Ms = np.geomspace(4.5, 56, 28); curves = {k: [V.run(k, M, 'H') for M in Ms] for k in range(5)}
json.dump(dict(M=Ms.tolist(), **{str(k): v for k, v in curves.items()}), open('results/validation_reddy_curves.json', 'w'))
fig, ax = print_figure(0.8, 0.62)
for k in range(5):
    ax.plot(Ms, curves[k], '-', color=COL[k], lw=1.2)
    M, T = np.array(V.FIG3A[k]).T; ax.plot(M, T, MK[k], color=COL[k], mfc='w', mew=1.0, ms=7 if k == 4 else 5.5, ls='none')
    ax.text(57, [0.27, 0.16, 0.105, 0.072, 0.04][k], r'$%d$' % k, color=COL[k], fontsize=TEXT_PT, va='center', ha='left', clip_on=False)
ax.text(57, 0.34, r'$p$', fontsize=TEXT_PT, ha='left', va='center', clip_on=False)
ax.set_xlim(0, 56); ax.set_ylim(0, 0.40); ax.set_xticks(range(0, 57, 8)); ax.set_yticks(np.arange(0, 0.41, 0.1))
ax.set_xlabel(r'Capacity rate, $M$'); ax.set_ylabel(r'$\tilde T_m$')
ax.plot([], [], 'o', color='0.3', mfc='w', ms=5.5, label='3-D simulation'); ax.plot([], [], '-', color='0.3', lw=1.2, label='present model')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=TICK_PT, frameon=False, handlelength=1.6, columnspacing=1.2, borderaxespad=0.2)
save(fig, '../figures/numerical/N5_validation_reddy.pdf'); print('written')
