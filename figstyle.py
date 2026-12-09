"""Figure style of the original MATLAB figures of the paper (thesis scripts and analysis/pending_runs.m):
LaTeX (Computer Modern) text, boxed axes of line width 2, ticks out, parula colour map, MATLAB line colours."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
                     'axes.unicode_minus': False, 'pdf.fonttype': 42, 'savefig.pad_inches': 0.02, 'legend.fancybox': False,
                     'legend.edgecolor': 'k', 'legend.framealpha': 1.0, 'hatch.linewidth': 0.5})
LINES = ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F']      # MATLAB lines()
_par = [(0.2422, 0.1504, 0.6603), (0.2783, 0.2559, 0.8990), (0.2810, 0.3228, 0.9579), (0.2440, 0.4358, 0.9988), (0.1786, 0.5289, 0.9682),
        (0.1217, 0.6129, 0.9020), (0.0689, 0.6948, 0.8394), (0.0399, 0.7405, 0.7446), (0.2161, 0.7843, 0.5923), (0.4420, 0.8002, 0.4040),
        (0.6720, 0.7793, 0.2227), (0.8680, 0.7480, 0.1650), (0.9970, 0.7659, 0.2199), (0.9930, 0.8650, 0.1700), (0.9769, 0.9839, 0.0805)]
_pos = [0, 0.07, 0.143, 0.215, 0.286, 0.357, 0.429, 0.5, 0.571, 0.643, 0.714, 0.786, 0.857, 0.93, 1.0]
PARULA = LinearSegmentedColormap.from_list('parula', list(zip(_pos, _par)))
# Canvases are drawn at the PRINTED size (text width 390 pt) so that labels come out at the size of the main text (12 pt; ticks 10 pt).
# 'thesis' and 'iso': panels at 0.48 of the text width; 'new': panels at 0.32 of the text width.
SIZES = {'thesis': (187, 140, 10, 12, 0.8), 'iso': (187, 140, 10, 12, 0.8), 'new': (125, 100, 10, 12, 0.8), 'wide': (215, 150, 10, 12, 0.8), 'single': (292, 195, 10, 12, 0.8)}   # width, height (pt), tick, label, axes lw

def figure(kind='new'):
    w, h, ft, fl, lw = SIZES[kind]; fig, ax = plt.subplots(figsize=(w/72, h/72), layout='constrained')
    style(ax, kind); return fig, ax

def style(ax, kind='new', tickdir='out'):
    w, h, ft, fl, lw = SIZES[kind]
    for s in ax.spines.values(): s.set_linewidth(lw)
    ax.tick_params(which='both', direction=tickdir, width=lw*0.6, labelsize=ft, top=False, right=False)
    ax.tick_params(which='major', length=3, pad=2); ax.tick_params(which='minor', length=1.5)
    ax.xaxis.label.set_size(fl); ax.yaxis.label.set_size(fl); ax._fl = fl; ax._ft = ft; ax._lw = lw

def colorbar(fig, ax, mappable, label, kind='new', ticks=None):
    w, h, ft, fl, lw = SIZES[kind]; cb = fig.colorbar(mappable, ax=ax, pad=0.03, fraction=0.07, ticks=ticks)
    cb.set_label(label, fontsize=fl); cb.ax.tick_params(direction='out', width=lw*0.6, labelsize=ft, length=2.5, pad=1.5); cb.outline.set_linewidth(lw); return cb

def save(fig, path):
    fig.savefig(path); plt.close(fig)

LAB = dict(zeta=r'Performance, $\zeta$', Sv=r'Svelteness, Sv', W=r'Pumping Power, $\dot{W}$ [W]', Tm=r'Thermal Resistance, $\tilde{T}_m$',
           psi=r'Performance-Scaled Svelteness, $\Psi$', eff='Branching\n' r'Efficacy, $\tilde{\zeta}$', psit=r'Efficacy-Scaled Svelteness, $\tilde{\Psi}$')
FNAME = dict(gain='ThermalGain', Wt='PumpingRatio', zeta='Performance', Sv='Svelteness', W='PumpingPower', Tm='ThermalResistance', psi='PerformanceScaledSv', eff='Efficacy',
             psit='ScaledEfficacy')

def plain_log_ticks(ax, axis='y'):
    """Log axis spanning less than about 1.5 decades: plain tick labels at round values (as MATLAB does)."""
    from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter
    lo, hi = (ax.get_ylim() if axis == 'y' else ax.get_xlim())
    if hi/lo > 40: return
    cand = [v*10.0**e for e in range(-6, 7) for v in (1, 2, 3, 5)] if hi/lo > 4 else [v*10.0**e for e in range(-6, 7) for v in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8)]
    t = [c for c in cand if lo <= c <= hi]; a = ax.yaxis if axis == 'y' else ax.xaxis
    a.set_major_locator(FixedLocator(t)); a.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); a.set_minor_formatter(NullFormatter())


# ---- Figures drawn at their printed size (rule of the authors, 2026-11-27): after a figure is scaled to its width in the
# manuscript, its labels must have the size of the main text. Draw the canvas at the printed width and use these sizes.
TEXT_WIDTH_PT = 390.0     # \linewidth of elsarticle, preprint, 12pt
TEXT_PT = 12.0            # main text size: axis labels and legends
TICK_PT = 10.0            # tick labels (one size below the text, as \footnotesize)

def print_figure(frac, aspect=0.74):
    """Axes on a canvas whose width is frac times the line width, so that font sizes in points are the printed ones."""
    w = frac*TEXT_WIDTH_PT; fig, ax = plt.subplots(figsize=(w/72, aspect*w/72), layout='constrained')
    for sp in ax.spines.values(): sp.set_linewidth(0.8)
    ax.tick_params(which='both', direction='out', width=0.6, labelsize=TICK_PT, top=False, right=False)
    ax.tick_params(which='major', length=3.5); ax.tick_params(which='minor', length=2)
    ax.xaxis.label.set_size(TEXT_PT); ax.yaxis.label.set_size(TEXT_PT); return fig, ax

# symbols only: for narrow panels and colour bars, where a full name at text size does not fit (the captions name the quantities)
SYM = dict(gain=r'$\Theta/\Theta_\mathrm{ref}$', Wt=r'$\tilde{W}$', zeta=r'$\zeta$', Sv=r'Sv', W=r'$\dot{W}$ [W]', Tm=r'$\tilde{T}_m$', psi=r'$\Psi$', eff=r'$\tilde{\zeta}$', psit=r'$\tilde{\Psi}$')
def hatch_infeasible(ax, n0v, pv, OK, color='0.25', boundary=True):
    """Hatches the (n0, p) cells (unit width, centred on the grid points) where OK[j, i] (p = pv[j], n0 = n0v[i]) is False, and draws
    the boundary between feasible and infeasible cells (the geometric limit on branching)."""
    from matplotlib.patches import Rectangle
    from matplotlib.collections import LineCollection
    OK = np.asarray(OK, bool); segs = []
    for j, p in enumerate(pv):
        for i, n in enumerate(n0v):
            if not OK[j, i]: ax.add_patch(Rectangle((n-0.5, p-0.5), 1, 1, fc=(1, 1, 1, 0.45), ec=color, hatch='////', lw=0, zorder=4))
            if j+1 < len(pv) and OK[j, i] != OK[j+1, i]: segs.append([(n-0.5, p+0.5), (n+0.5, p+0.5)])
            if i+1 < len(n0v) and OK[j, i] != OK[j, i+1]: segs.append([(n+0.5, p-0.5), (n+0.5, p+0.5)])
    if boundary and segs: ax.add_collection(LineCollection(segs, colors='k', linewidths=1.3, zorder=5))
