"""Figures of Section 6 (figures/montecarlo), same file names and design as the originals."""
import numpy as np, pandas as pd
from scipy.stats import gaussian_kde
from figstyle import *
import sys; sys.path.insert(0, '.')
from treedraw import draw_tree
OUT = '../figures/montecarlo/'
def load(N):
    z = np.load(f'results/mc_N{N}.npz', allow_pickle=True); return pd.DataFrame(z['outputs'], columns=list(z['output_names']))
TT = {N: load(N) for N in (1000, 10000, 100000)}
for d_ in TT.values(): d_['gain'] = d_.eff*d_.Wt
T = TT[100000]; O8 = ['Tm', 'W', 'Sv', 'gain', 'Wt', 'eff']
def boxplot(ax, data, pos):
    """MATLAB classic boxplot: blue boxes, red median, dashed whiskers to the last point within 1.5 IQR, blue '+' outliers."""
    blue, red = '#0072BD', '#D95319'
    bp = ax.boxplot(data, positions=pos, widths=0.5, whis=1.5, boxprops=dict(color=blue, lw=0.7), medianprops=dict(color=red, lw=0.9),
                    whiskerprops=dict(color='k', ls='--', lw=0.5), capprops=dict(color='k', lw=0.5),
                    flierprops=dict(marker='+', mec=blue, ms=1.6, mew=0.3, ls='none'), manage_ticks=False)
    for f in bp['fliers']: f.set_rasterized(True)
    return bp
for m in (O8 if "--quick" not in sys.argv else []):
    fig, ax = figure('thesis'); log = m in ('W', 'Tm') or (T[m].max()/max(T[m].quantile(0.01), 1e-300) > 300)
    boxplot(ax, [T[T.p == p][m].values for p in range(0, 7)], list(range(0, 7)))
    if log: ax.set_yscale('log')
    ax.set_xticks(range(0, 7)); ax.set_xlim(-0.6, 6.6); ax.set_xlabel('$p$'); ax.set_ylabel(SYM[m])
    if log: plain_log_ticks(ax)
    fig.savefig(OUT + f'boxplot_{FNAME[m]}_vs_p_v2.pdf', dpi=300); plt.close(fig)
for m in (O8 if "--quick" not in sys.argv else []):
    fig, ax = figure('thesis'); lin = m in ('gain', 'Wt', 'eff')
    for f, (N, d) in enumerate(TT.items(), start=1):
        lx = d[m].values if lin else np.log10(d[m][d[m] > 0].values); xi = np.linspace(lx.min(), lx.max(), 300); dn = gaussian_kde(lx)(xi); dn = 0.4*dn/dn.max()
        ax.fill_betweenx(xi, f-dn, f+dn, facecolor=(0.3, 0.5, 0.8, 0.6), edgecolor='k', lw=0.5); ax.plot([f-0.15, f+0.15], [np.median(lx)]*2, 'k-', lw=1)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(['$10^3$', '$10^4$', '$10^5$']); ax.set_xlim(0.4, 3.6)
    ax.set_xlabel('$N$'); ax.set_ylabel(SYM[m] if lin else r'$\log_{10}$ ' + SYM[m].replace(' [W]', '')); save(fig, OUT + f'violin_{FNAME[m]}_vs_N_v2.pdf')
# Efficacy over the (n0, p) cells of the branched designs: median, and share of designs above unity
br = T[T.p > 0]; med = np.full((6, 28), np.nan); shr = np.full((6, 28), np.nan)
for (p, n0), g_ in br.groupby(['p', 'n0']): med[int(p)-1, int(n0)-3] = g_.eff.median(); shr[int(p)-1, int(n0)-3] = 100*(g_.eff > 1).mean()
for Z, fn, lab in ((med, 'cellmap_medianEfficacy_v2.pdf', r'median $\tilde{\zeta}$'), (shr, 'cellmap_shareAboveOne_v2.pdf', r'designs with $\tilde{\zeta}>1$ [%]')):
    fig, ax = figure('thesis'); im = ax.imshow(Z, origin='lower', extent=[2.5, 30.5, 0.5, 6.5], aspect='auto', cmap=PARULA, interpolation='nearest')
    hatch_infeasible(ax, np.arange(3, 31), np.arange(1, 7), np.isfinite(Z), boundary=False)          # cells without any feasible design
    colorbar(fig, ax, im, lab, 'thesis'); ax.set_xlabel('Initial channels, $n_0$'); ax.set_ylabel('Branching level, $p$'); ax.set_xticks([5, 10, 15, 20, 25, 30]); ax.set_yticks(range(1, 7))
    save(fig, OUT + fn)
# Share of the drawn candidates that can be built, per (n0, p) cell: the geometric limit seen by the sampling
zc = np.load('results/mc_N100000.npz', allow_pickle=True); Cn = pd.DataFrame(zc['candidates'], columns=list(zc['candidate_names']))
fz = np.full((6, 28), np.nan)
for (p, n0), g_ in Cn[Cn.p > 0].groupby(['p', 'n0']): fz[int(p)-1, int(n0)-3] = 100*g_.feasible.mean()
fig, ax = figure('thesis'); im = ax.imshow(fz, origin='lower', extent=[2.5, 30.5, 0.5, 6.5], aspect='auto', cmap=PARULA, vmin=0, vmax=100, interpolation='nearest')
colorbar(fig, ax, im, r'feasible candidates [%]', 'thesis'); ax.set_xlabel('Initial channels, $n_0$'); ax.set_ylabel('Branching level, $p$'); ax.set_xticks([5, 10, 15, 20, 25, 30]); ax.set_yticks(range(1, 7))
save(fig, OUT + 'cellmap_feasibleShare.pdf')
# Efficacy of the branched designs against Svelteness: median and quartiles per bin of width 2
ed = np.arange(0, 21, 2); bi = np.digitize(br.Sv, ed); ks = [k for k in range(1, len(ed)) if (bi == k).sum() > 50]
q = np.array([br.eff[bi == k].quantile([.25, .5, .75]).values for k in ks]); xc = np.array([ed[k-1]+1 for k in ks])
fig, ax = figure('single'); ax.errorbar(xc, q[:, 1], [q[:, 1]-q[:, 0], q[:, 2]-q[:, 1]], fmt='o', color='k', mfc='w', ms=4.5, lw=1.0, capsize=3, mew=0.9)
ax.axhline(1, color='0.35', ls=(0, (4, 3)), lw=0.8); ax.set_xlabel('Svelteness, Sv'); ax.set_ylabel(LAB['eff']); ax.set_ylim(0.8, None); save(fig, OUT + 'Efficacy_by_SveltenessBin_v2.pdf')
# Key of the box plots: what each element of a box means (schematic sample)
fig = plt.figure(figsize=(0.9*TEXT_WIDTH_PT/72, 0.36*TEXT_WIDTH_PT/72)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0.3, 9.9)
smp = np.concatenate([np.linspace(1.2, 3.2, 26), np.linspace(3.2, 4.0, 25), np.linspace(4.0, 4.8, 25), np.linspace(4.8, 6.8, 26), [8.2, 8.7, 9.2]])
bp = boxplot(ax, [smp], [1.2]); q1, md, q3 = np.quantile(smp, [.25, .5, .75]); wl = smp[smp >= q1 - 1.5*(q3-q1)].min(); wh = smp[smp <= q3 + 1.5*(q3-q1)].max()
for f in bp['fliers']: f.set_markersize(4); f.set_markeredgewidth(0.7)
for y, yt, txt in ((8.7, 8.7, 'outliers: values beyond the whiskers'), (wh, wh, 'whisker: last value within 1.5 IQR of the box'), (q3, q3 + 0.75, 'third quartile, Q3'),
                   (md, md, 'median'), (q1, q1 - 0.75, 'first quartile, Q1'), (wl, wl, 'whisker: last value within 1.5 IQR of the box')):
    ax.plot([1.55, 2.0, 2.3], [y, yt, yt], color='0.4', lw=0.5); ax.text(2.4, yt, txt, fontsize=TICK_PT, va='center', ha='left')
ax.annotate('', (0.72, q1), (0.72, q3), arrowprops=dict(arrowstyle='<->', lw=0.6)); ax.text(0.62, (q1+q3)/2, 'IQR', fontsize=TICK_PT, rotation=90, va='center', ha='right')
fig.savefig(OUT + 'boxplot_key.pdf', dpi=300); plt.close(fig)
# Branching Efficacy against the branching level for the fewest initial channels (median and inter-quartile range of the sample)
fig, ax = print_figure(0.75, 0.62)
for k, (n0, mk) in enumerate(((3, 'o'), (4, 's'), (5, '^'))):
    gq = br[br.n0 == n0].groupby('p').eff.quantile([.25, .5, .75]).unstack(); x = gq.index.values + 0.12*(k-1)
    ax.errorbar(x, gq[.5], [gq[.5]-gq[.25], gq[.75]-gq[.5]], fmt='-', marker=mk, color=LINES[k], mfc='w', ms=4.8, mew=0.9, lw=1.1, capsize=2.5, label=f'$n_0={n0}$')
ax.axhline(1, color='0.35', ls=(0, (4, 3)), lw=0.8, zorder=1); ax.set_xticks(range(1, 7)); ax.set_xlim(0.6, 6.4); ax.set_ylim(0, None)
ax.set_xlabel('Branching level, $p$'); ax.set_ylabel(LAB['eff']); ax.legend(loc='lower center', ncol=3, fontsize=TICK_PT, frameon=False, handlelength=1.8, borderaxespad=0.6, columnspacing=1.6)
save(fig, OUT + 'Efficacy_vs_p_n0_345.pdf')
# Distribution of the Branching Efficacy of the branched (feasible) designs, with the packing criterion as a secondary check, and the trees
# of the lowest and of the highest Efficacy of the sample
lo, hi = np.floor(10*br.eff.min())/10, np.ceil(10*br.eff.max())/10
fig, ax = print_figure(0.9, 0.56); bins = np.linspace(lo, hi, 59); fe = br[br.A0 <= 0.1]
ax.hist(br.eff, bins, color='0.75', label=f'all branched designs, feasible ({100*(br.eff > 1).mean():.1f} % above unity)')
ax.hist(fe.eff, bins, histtype='step', color=LINES[0], lw=1.2, label=f'also $A_0/(\\pi R^2)\\leq0.1$ ({100*(fe.eff > 1).mean():.1f} % above unity)')
ax.axvline(1, color='k', ls=(0, (4, 3)), lw=0.9); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(0.8, None); ax.set_xlabel(LAB['eff'].replace('\n', ' ')); ax.set_ylabel('Number of designs')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=TICK_PT, frameon=False, handlelength=1.6, borderaxespad=0.2, labelspacing=0.2)
for (r_, x0, txt) in ((br.loc[br.eff.idxmin()], 0.36, r'lowest $\tilde{\zeta}$'), (br.loc[br.eff.idxmax()], 0.66, r'highest $\tilde{\zeta}$')):
    p_, n_ = int(r_.p), int(r_.n0)
    ins = ax.inset_axes([x0, 0.50, 0.24, 0.36]); draw_tree(ins, 2, p_, n_, color='k', lw=0.7, rim_lw=0.6); ins.set_title(f'$p={p_}$, $n_0={n_}$: ' + txt, fontsize=TICK_PT-1, pad=2)
save(fig, OUT + 'Efficacy_share_packing.pdf')
print('Monte Carlo figures written')
