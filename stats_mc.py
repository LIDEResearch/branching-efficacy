"""Statistics and tables of Section 7 and of the filter of Section 8 -> results/stats_mc.txt, ../tables/*.tex
Outputs analysed: T~m, pumping power W, Svelteness, thermal gain Theta/Theta_ref, pumping ratio W~, Efficacy.
Every design of the sample is feasible and valid (mbrsfs.montecarlo); the candidates rejected on the way are analysed in section A."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from scipy.stats import spearmanr, pearsonr, ttest_ind, mannwhitneyu
os.makedirs('../tables', exist_ok=True); out = open('results/stats_mc.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.write(s+'\n')
def load(N):
    z = np.load(f'results/mc_N{N}.npz', allow_pickle=True); d = pd.DataFrame(z['outputs'], columns=list(z['output_names']))
    for k, nm in enumerate(z['input_names']):
        if nm not in ('p', 'n0'): d[nm] = z['inputs'][:, k]
    d['gain'] = d.eff*d.Wt; return d
TT = {N: load(N) for N in (1000, 10000, 100000)}; T = TT[100000]; OUTS = ['Tm', 'W', 'Sv', 'gain', 'Wt', 'eff']
TEX = dict(Sv=r'$\Sv$', W=r'$\dot W$', Tm=r'$\tilde T_m$', gain=r'$\Theta/\Theta_{\refz}$', Wt=r'$\tilde W$', eff=r'$\zt$')
def g(x, n=3):
    if x == 0 or not np.isfinite(x): return '0'
    e = int(np.floor(np.log10(abs(x))))
    return f'{x:.{max(n-1-e, 0)}f}' if -3 <= e < 5 else r'\num{%.*fe%d}' % (n-1, x/10**e, e)
pr('== A. sample, geometric feasibility and model validity =='); r = T.V/(np.pi*T.R**2*T.t); T['VR3'] = T.V/T.R**3
pr(f' V/R^3: {T.VR3.min():.3g}..{T.VR3.max():.3g}; V/(pi R^2 t): {r.min():.3g}..{r.max():.3g}, median {r.median():.4g}; d0 > t in {100*(T.d0 > T.t).mean():.1f} %')
pr(f' M: min {T.M.min():.3g}, median {T.M.median():.3g};  unbranched W/W_hp: median {(T.W/T.W_hp)[T.p == 0].median():.2f} (Q1 {(T.W/T.W_hp)[T.p == 0].quantile(.25):.2f}, Q3 {(T.W/T.W_hp)[T.p == 0].quantile(.75):.2f})')
pr(f' packing A0/(pi R^2) > 0.1 (secondary check) in {int((T.A0 > 0.1).sum())} designs ({100*(T.A0 > 0.1).mean():.1f} %), of which branched {int(((T.A0 > 0.1) & (T.p > 0)).sum())}')
zc = np.load('results/mc_N100000.npz', allow_pickle=True); Cn = pd.DataFrame(zc['candidates'], columns=list(zc['candidate_names']))
Cn['kept'] = (Cn.feasible > 0) & (Cn.valid > 0)
pr(f' candidates drawn: {len(Cn)}, feasible {int(Cn.feasible.sum())} ({100*Cn.feasible.mean():.1f} %); valid among feasible {100*Cn[Cn.feasible > 0].valid.mean():.1f} %; kept {int(Cn.kept.sum())} ({100*Cn.kept.mean():.1f} %); branched candidates feasible: {100*Cn[Cn.p > 0].feasible.mean():.1f} %')
pr(' invalid (thin disk) share of the feasible candidates by p:', '  '.join(f'{int(k)}:{100*(1-v):.1f}%' for k, v in Cn[Cn.feasible > 0].groupby('p').valid.mean().items()))
from mbrsfs.feasible import thin as _thin
th = _thin(2, T.p.values, T.n0.values, T.R.values, T.t.values); pr(f' 4(t/s_p)^2 in the sample: median {np.median(th):.2g}, max {th.max():.3g}')
pr(' feasible share of the candidates by p:', '  '.join(f'{int(k)}:{100*v:.0f}%' for k, v in Cn.groupby('p').feasible.mean().items()))
pr(' feasible share by n0:', '  '.join(f'{iv}:{100*v:.0f}%' for iv, v in Cn[Cn.p > 0].groupby(pd.cut(Cn[Cn.p > 0].n0, [2, 5, 10, 20, 30]), observed=True).feasible.mean().items()))
pr(' feasible share by V/R^3 (branched):', '  '.join(f'{iv}:{100*v:.0f}%' for iv, v in Cn[Cn.p > 0].groupby(pd.cut(Cn[Cn.p > 0].V_R3, [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]), observed=True).feasible.mean().items()))
pcell = Cn[Cn.p > 0].groupby(['p', 'n0']).feasible.mean()
pr(f' (p, n0) cells with no feasible candidate: {int((pcell == 0).sum())} of {len(pcell)}; with every candidate feasible: {int((pcell == 1).sum())}')
pr(' designs in the sample by p:', T.p.value_counts().sort_index().astype(int).to_dict())
pr(' designs in the sample by V/R^3:', '  '.join(f'{iv}:{n}' for iv, n in T.groupby(pd.cut(T.VR3, [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]), observed=True).size().items()))
pr('== B. convergence =='); L = []
for m in OUTS:
    sc = 1.0; lab = TEX[m]
    if m == 'W': e = int(np.floor(np.log10(T.W.mean()))); sc = 10.0**e; lab = r'$\dot W$ ($\times10^{%d}$\,\si{\watt})' % e
    q = T[m].quantile([.25, .5, .75]).values/sc
    L.append(f'{lab} & ' + ' & '.join(f'${g(d[m].mean()/sc)}\\pm{g(d[m].std()/sc)}$' for d in TT.values()) + f' & {g(q[1])} [{g(q[0])}, {g(q[2])}]\\\\')
    pr(f' {m}: mean ' + ' | '.join(f'{d[m].mean():.4g}' for d in TT.values()) + '  median ' + ' | '.join(f'{d[m].median():.4g}' for d in TT.values()) + f'  sd/mean {T[m].std()/T[m].mean():.2f}')
open('../tables/tab_mc_meanstd.tex', 'w').write('\n'.join(L)+'\n')
dm = [abs(TT[10000][m].mean()/T[m].mean()-1) for m in OUTS]; dmed = [abs(TT[10000][m].median()/T[m].median()-1) for m in OUTS]; d3 = [abs(TT[1000][m].mean()/T[m].mean()-1) for m in OUTS]
pr(f' 1e4 vs 1e5: means max {100*max(dm):.1f} % ({OUTS[int(np.argmax(dm))]}), medians {100*max(dmed):.1f} %; 1e3: {100*max(d3):.1f} % ({OUTS[int(np.argmax(d3))]})')
pr('== C. unbranched vs branched ==')
def grouped(d, tag, write=None):
    a, b_ = d[d.p == 0], d[d.p > 0]; L = []
    for m in ('Tm', 'W', 'Sv'):
        gain = 100*(b_[m].mean()/a[m].mean()-1); pr(f' {tag} {m}: mean0 {a[m].mean():.4g} mean+ {b_[m].mean():.4g} median0 {a[m].median():.4g} median+ {b_[m].median():.4g} change {gain:+.1f} % t-test p={ttest_ind(a[m], b_[m], equal_var=False).pvalue:.1g} U p={mannwhitneyu(a[m], b_[m]).pvalue:.1g}')
        L.append(f'{TEX[m]}' + (r' (\si{\watt})' if m == 'W' else '') + f' & {g(a[m].mean())} & {g(b_[m].mean())} & ${gain:+.0f}$ & {g(a[m].median())} & {g(b_[m].median())}\\\\')
    for m in ('gain', 'Wt', 'eff'):
        pr(f' {tag} {m} (branched): mean {b_[m].mean():.3f} median {b_[m].median():.3f} Q1 {b_[m].quantile(.25):.3f} Q3 {b_[m].quantile(.75):.3f} min {b_[m].min():.3f} max {b_[m].max():.3f}')
        L.append(f'{TEX[m]} & 1 & {g(b_[m].mean())} & ${100*(b_[m].mean()-1):+.0f}$ & 1 & {g(b_[m].median())}\\\\')
    pr(f' {tag}: eff > 1: {100*(b_.eff > 1).mean():.1f} %; eff > 2: {100*(b_.eff > 2).mean():.1f} %; eff < 0.5: {100*(b_.eff < .5).mean():.1f} %; gain > 1: {100*(b_.gain > 1).mean():.1f} %; n = {len(d)}')
    if write: open(write, 'w').write('\n'.join(L)+'\n')
grouped(T, 'all', '../tables/tab_mc_grouped.tex'); grouped(T[T.A0 <= 0.1], 'A0 <= 0.1')
pr('== D. by branching level ==')
for m in OUTS:
    gb = T.groupby('p')[m]; pr(f' {m}: median {[float("%.3g" % v) for v in gb.median()]}  Q3 {[float("%.3g" % v) for v in gb.quantile(.75)]}  max {[float("%.3g" % v) for v in gb.max()]}')
pr(' share eff > 1 by p:', [round(float((T[T.p == p].eff > 1).mean()), 3) for p in range(1, 7)])
br = T[T.p > 0]; cell = br.groupby(['p', 'n0']).eff
pr(f' per (p, n0) cell: median eff {cell.median().min():.2f}..{cell.median().max():.2f}; share > 1: {(cell.apply(lambda x: (x > 1).mean())).min():.2f}..1; cells with share > 0.9: {(cell.apply(lambda x: (x > 1).mean()) > 0.9).sum()} of {cell.ngroups}; cells with median > 1.5: {(cell.median() > 1.5).sum()}, largest n0 there {max(i[1] for i, v in cell.median().items() if v > 1.5):.0f}')
for lo, hi in [(3, 5), (6, 10), (11, 20), (21, 30)]:
    s = br[(br.n0 >= lo) & (br.n0 <= hi)]; pr(f' n0 {lo}-{hi}: share eff > 1 {100*(s.eff > 1).mean():.0f} %, median {s.eff.median():.2f}')
tp = br[br.eff >= br.eff.quantile(.99)]; pr(f' top 1 % by eff: p {tp.p.value_counts().sort_index().astype(int).to_dict()}; n0 {sorted(tp.n0.unique().astype(int))}; eff min {tp.eff.min():.2f}; median t {tp.t.median()*1e6:.3g} um; median Re {tp.Re.median():.0f}')
pr('== E. correlations =='); INS = [('p', '$p$'), ('n0', '$n_0$'), ('V', '$V$'), ('VR3', '$V/R^3$'), ('R', '$R$'), ('t', '$t$'), ('Re', r'$\Rey$')]; L = []
for nm, lab in INS:
    cells = []; line = f' {nm}:'
    for m in OUTS:
        r_ = pearsonr(T[nm], T[m]); s_ = spearmanr(T[nm], T[m]); cells += [f'${r_.statistic:.2f}' + (r'^\dagger' if r_.pvalue > 0.01 else '') + '$', f'${s_.statistic:.2f}' + (r'^\dagger' if s_.pvalue > 0.01 else '') + '$']; line += f' {m} r={r_.statistic:.2f} rho={s_.statistic:.2f};'
    L.append(f'{lab:6s} & ' + ' & '.join(cells) + r'\\'); pr(line)
open('../tables/tab_mc_corr.tex', 'w').write('\n'.join(L)+'\n')
pr('== F. Svelteness and Efficacy (branched designs) ==')
pr(f' Spearman eff-Sv {spearmanr(br.eff, br.Sv).statistic:.2f}; Sv median of top 1 % by eff {tp.Sv.median():.2f} (IQR {tp.Sv.quantile(.25):.2f}-{tp.Sv.quantile(.75):.2f}) vs branched {br.Sv.median():.2f} ({br.Sv.quantile(.25):.2f}-{br.Sv.quantile(.75):.2f})')
ed = 10**np.arange(0, 2.41, 0.2); bi = np.digitize(br.Sv, ed); pr(' median eff per Sv bin of 0.2 in log10 Sv (from Sv = 1):', [round(float(br.eff[bi == k].median()), 3) for k in range(1, len(ed)) if (bi == k).sum() > 50], ' share > 1:', [round(float((br.eff[bi == k] > 1).mean()), 2) for k in range(1, len(ed)) if (bi == k).sum() > 50])
for q in (.10, .25):
    cut = T.Sv.quantile(q); pr(f' discard least svelte {int(q*100)} % (Sv < {cut:.2f}): keeps {100*(tp.Sv >= cut).mean():.1f} % of the top 1 % by eff and {100*(br[br.eff > 1].Sv >= cut).mean():.1f} % of the designs with eff > 1')
pr(' Svelteness as a pre-screening filter (quantiles of the branched designs):')
for q in (.10, .25, .50):
    cut = br.Sv.quantile(q); pr(f'   discard least svelte {int(q*100)} % of the branched designs (Sv < {cut:.2f}): keeps {100*(br[br.eff > 1].Sv >= cut).mean():.1f} % of the designs with eff > 1 and {100*(tp.Sv >= cut).mean():.1f} % of the top 1 %')
m18 = [float(br.eff[bi == k].median()) for k in range(1, len(ed)) if (bi == k).sum() > 50]
pr(f'   median eff over the Sv bins: {min(m18):.2f}..{max(m18):.2f}')
pr(' Spearman among branched designs: eff-n0 %.2f, Sv-n0 %.2f, Sv-R %.2f, Sv-V %.2f, Sv-V/R^3 %.2f, Sv-p %.2f, eff-R %.2f, eff-V %.2f, eff-V/R^3 %.2f'
   % tuple(spearmanr(br[a], br[c]).statistic for a, c in (('eff', 'n0'), ('Sv', 'n0'), ('Sv', 'R'), ('Sv', 'V'), ('Sv', 'VR3'), ('Sv', 'p'), ('eff', 'R'), ('eff', 'V'), ('eff', 'VR3'))))
lo = br.loc[br.eff.idxmin()]; pr(f' lowest Efficacy {lo.eff:.3f}: p={int(lo.p)}, n0={int(lo.n0)}, V/R^3={lo.VR3:.3g}, t={lo.t:.3g} m, Re={lo.Re:.0f}, M={lo.M:.3g}, gain {lo.eff*lo.Wt:.2f}, W~ {lo.Wt:.2f};'
   f' designs below unity {int((br.eff < 1).sum())}, below 0.9 {int((br.eff < 0.9).sum())}; their median M {br[br.eff < 1].M.median():.3g}')
pr(f' M > 25 in {100*(T.M > 25).mean():.1f} % of the sample (min {T.M.min():.3g}, median {T.M.median():.3g}); M < 100 in {100*(T.M < 100).mean():.2f} %')
pr(' Svelteness and Efficacy within each order of magnitude of V/R^3 (branched):')
for lo_ in (-6, -5, -4, -3, -2, -1, 0):
    s_ = br[(br.VR3 >= 10.0**lo_) & (br.VR3 < 10.0**(lo_+1))]
    if len(s_) > 200:
        tq = s_[s_.eff >= s_.eff.quantile(.99)]; pr(f'   V/R^3 1e{lo_}..1e{lo_+1}: n={len(s_)}, Sv median {s_.Sv.median():.3g} (IQR {s_.Sv.quantile(.25):.3g}-{s_.Sv.quantile(.75):.3g}), Spearman eff-Sv {spearmanr(s_.eff, s_.Sv).statistic:.2f}, top 1 % Sv median {tq.Sv.median():.3g}, eff median {s_.eff.median():.3f}, eff > 1 {100*(s_.eff > 1).mean():.1f} %')
pr(f' eff vs Svt: Spearman {spearmanr(br.eff, br.Svt).statistic:.2f}; Svt range {br.Svt.min():.2f}..{br.Svt.max():.2f}; psit > 1 in {100*(br.psit > 1).mean():.1f} % of branched designs')
from mbrsfs.geometry import geometry, svelteness
from scipy.stats import mannwhitneyu as mw
Cb = Cn[Cn.p > 0].copy(); Cb['Sv'] = [svelteness(geometry(2, int(p), int(n)), R, v*R**3) for p, n, v, R in zip(Cb.p, Cb.n0, Cb.V_R3, Cb.R)]
y = Cb.feasible.values > 0; auc = lambda x: mw(x[y], x[~y]).statistic/(y.sum()*(~y).sum())
pr(f' Svelteness and feasibility (branched candidates): AUC of Sv {auc(Cb.Sv.values):.3f}, of -V/R^3 {auc(-Cb.V_R3.values):.3f};  median Sv feasible {Cb.Sv[y].median():.2f}, infeasible {Cb.Sv[~y].median():.2f}')
for p in (1, 3, 6):
    c = Cb[Cb.p == p]; yy = c.feasible.values > 0
    if yy.any() and (~yy).any(): pr(f'   p={p}: AUC of Sv {mw(c.Sv[yy], c.Sv[~yy]).statistic/(yy.sum()*(~yy).sum()):.3f}')
pr('== G. filter ==')
adm = br[br.eff > 1]; a = adm.eff/adm.eff.max(); pr(f' candidates {len(Cn)}, feasible and valid (the sample) {len(T)}, branched {len(br)}; admissible {len(adm)} = {100*len(adm)/len(T):.1f} % of the sample, cells {adm.groupby(["p","n0"]).ngroups}; bandwidth 5 %: {(a >= .95).sum()}, 20 %: {(a >= .8).sum()}; n0 {sorted(adm[a >= .8].n0.unique().astype(int))}, p {sorted(adm[a >= .8].p.unique().astype(int))}')
out.close()
