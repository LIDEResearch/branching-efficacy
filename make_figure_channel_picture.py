"""Physical picture of a channel wider than the disk is thick (Section 2.4): a tube bonded to a thin conducting plate,
which collects the imposed heat flux and conducts it in its plane to the line where the tube is attached.
Output: ../figures/geometry/protruding_channel.pdf"""
import numpy as np
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from figstyle import *
W = 0.7*TEXT_WIDTH_PT/72
fig = plt.figure(figsize=(W, 0.44*W)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_aspect('equal'); ax.axis('off')
ax.set_xlim(-4.6, 4.6); ax.set_ylim(-1.75, 2.3)
def arrow(a, b, col='k', lw=0.8, ms=7):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=ms, color=col, lw=lw, shrinkA=0, shrinkB=0, zorder=6))
t = 0.16; r = 0.95
ax.add_patch(Rectangle((-4, -t/2), 8, t, fc='0.80', ec='k', lw=0.7, zorder=2))                         # disk
ax.add_patch(Circle((0, 0), r, fc='0.80', ec='k', lw=0.7, zorder=3)); ax.add_patch(Circle((0, 0), r - 0.11, fc='#cfe3f3', ec='k', lw=0.6, zorder=4))   # tube and coolant
for x in list(np.linspace(-3.7, -1.5, 5)) + list(np.linspace(1.5, 3.7, 5)): arrow((x, 0.85), (x, t/2 + 0.07), col='#D95319')
ax.text(-2.6, 0.98, r"imposed heat flux $q''$", ha='center', va='bottom', fontsize=TICK_PT, color='#D95319')
for sgn in (-1, 1): arrow((sgn*3.3, -0.45), (sgn*1.25, -0.45), lw=1.0, ms=8); ax.text(sgn*2.3, -0.58, 'conduction', ha='center', va='top', fontsize=TICK_PT)
ax.text(0, 0, 'coolant', ha='center', va='center', fontsize=TICK_PT, color='#0072BD', zorder=7)
ax.annotate('', (-r, 1.35), (r, 1.35), arrowprops=dict(arrowstyle='<->', lw=0.6)); ax.text(0, 1.42, r'$d_0\gg t$', ha='center', va='bottom', fontsize=TEXT_PT)
for sgn in (-1, 1): ax.plot([sgn*r, sgn*r], [0.3, 1.45], color='k', lw=0.4, ls=(0, (2, 2)))
ax.annotate('', (4.25, t/2), (4.25, 0.62), arrowprops=dict(arrowstyle='<-', lw=0.6)); ax.annotate('', (4.25, -t/2), (4.25, -0.62), arrowprops=dict(arrowstyle='<-', lw=0.6))
ax.text(4.38, 0, '$t$', fontsize=TEXT_PT, va='center', ha='left')
ax.text(2.9, 1.75, 'disk', fontsize=TICK_PT, ha='center', va='center'); ax.plot([2.9, 2.9], [1.58, t/2 + 0.02], color='k', lw=0.4, zorder=1)
ax.text(-1.9, -1.35, 'channel', fontsize=TICK_PT, ha='center', va='center'); ax.plot([-1.45, -0.72], [-1.25, -0.68], color='k', lw=0.4)
fig.savefig('../figures/geometry/protruding_channel.pdf'); plt.close(fig); print('written')
