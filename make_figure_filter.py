"""Staged filter of Section 8.3: number of designs that survive each stage (geometric feasibility, Branching Efficacy above unity,
imperfection bandwidth), for sets of designs that share their constraints (baseline of Table 1, four thicknesses of Section 6) and
for the Monte Carlo sample, which holds feasible designs only. Output: ../figures/guidance/staged_filter.pdf, results/staged_filter.txt
With --without-mc the Monte Carlo sample is left out (deterministic paper): results/staged_filter_det.txt"""
import os, sys, numpy as np, pandas as pd
MC = '--without-mc' not in sys.argv
from figstyle import *
from stats_feasibility import tag, load_det, load_mc
os.makedirs('../figures/guidance', exist_ok=True); out = open('results/staged_filter.txt' if MC else 'results/staged_filter_det.txt', 'w')
D = load_det(); A = tag(pd.read_csv('results/thickness_paper.csv')); T = load_mc() if MC else None
sets = [('baseline\n(Table 1)', D[D.p > 0])]
for t in sorted(A.t.unique()): sets.append((r'$%g\,\mu$m' % (t*1e6), A[(np.isclose(A.t, t)) & (A.n0 <= 30) & (A.p > 0)]))
if MC: sets.append(('Monte Carlo\nsample', T[T.p > 0]))
BW = (0.20, 0.10); rows = []
for name, s in sets:
    f = s[s.feas]; adm = f[f.eff > 1]; r = adm.eff/adm.eff.max() if len(adm) else adm.eff; keep = [int((r >= 1-e).sum()) for e in BW]
    first = len(s) if 'Monte' not in name else None; rows.append((name, first, len(f), len(adm), *keep))
    line = f'{name!r}: branched {len(s)}, feasible {len(f)}, feasible with eff > 1 {len(adm)}, within 20/10 %: {keep}'
    for e in BW:
        k = adm[r >= 1-e]; line += f' | {int(e*100)} %: n0 {sorted(k.n0.unique().astype(int).tolist())}, p {sorted(k.p.unique().astype(int).tolist())}, b {sorted(k.b.unique().astype(int).tolist())}'
    print(line); out.write(line + '\n')
out.close()
fig, ax = print_figure(1.0, 0.5); lab = ['branched designs', 'stage 1: feasible, $L/d\\geq1$, no overlap', r'stage 2: $\tilde{\zeta}>1$', 'stage 3: within 20 %', 'stage 3: within 10 %']
col = ['0.80', '#c6dbef', '#6baed6', '#2171b5', '#08306b']; w = 0.16
for j in range(5):
    x = np.arange(len(rows)) + (j-2)*w; v = [np.nan if r[j+1] is None else max(r[j+1], 0.5) for r in rows]; ax.bar(x, v, w*0.92, color=col[j], label=lab[j])
    for xi, r in zip(x, rows):
        if r[j+1] is not None: ax.text(xi, max(r[j+1], 0.5)*1.12, f'{r[j+1]}', ha='center', va='bottom', fontsize=7.5, rotation=90)
ax.set_yscale('log'); ax.set_ylim(0.7, 6e6 if MC else 1e7); ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=TICK_PT); ax.set_ylabel('Number of designs')
ax.annotate('disk thickness (Section 6)', (2.5, -0.19), xycoords=('data', 'axes fraction'), ha='center', va='top', fontsize=TICK_PT)
ax.legend(loc='upper left', ncol=2, fontsize=TICK_PT-1, frameon=False, handlelength=1.2, columnspacing=1.2, labelspacing=0.25, borderaxespad=0.3)
save(fig, '../figures/guidance/staged_filter.pdf')
