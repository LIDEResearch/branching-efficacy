"""Staged filter of Section 8.3: number of designs that survive each stage, for sets of designs that share their constraints
(baseline of Table 1, three thicknesses of Section 6) and for the Monte Carlo sample. Output: ../figures/guidance/staged_filter.pdf
and results/staged_filter.txt"""
import os, numpy as np, pandas as pd
from figstyle import *
os.makedirs('../figures/guidance', exist_ok=True); out = open('results/staged_filter.txt', 'w')
D = pd.concat([pd.read_csv(f'results/deterministic_b{b}.csv') for b in (2, 3)], ignore_index=True)
A = pd.read_csv('results/thickness_paper.csv')
z = np.load('results/mc_N100000.npz', allow_pickle=True); T = pd.DataFrame(z['outputs'], columns=list(z['output_names']))
sets = [('baseline', D[D.p > 0])]
for t in sorted(A.t.unique()):
    a = A[(np.isclose(A.t, t)) & (A.n0 <= 30) & (A.p > 0)]; sets.append((r'$t=%g\,\mu$m' % (t*1e6), a))
sets.append(('Monte Carlo', T[T.p > 0]))
BW = (0.20, 0.10, 0.05); rows = []
for name, s in sets:
    adm = s[s.eff > 1]; r = adm.eff/adm.eff.max() if len(adm) else adm.eff; keep = [int((r >= 1-e).sum()) for e in BW]
    rows.append((name, len(s), len(adm), *keep)); line = f'{name}: branched designs {len(s)}, admissible {len(adm)}, kept by a bandwidth of 20/10/5 %: {keep}'
    for e in BW:
        k = adm[r >= 1-e]; line += f' | {int(e*100)} %: n0 {sorted(k.n0.unique().astype(int).tolist())}, p {sorted(k.p.unique().astype(int).tolist())}' + (f", b {sorted(k.b.unique().astype(int).tolist())}" if 'b' in k and k.b.nunique() > 1 else '')
    print(line); out.write(line + '\n')
out.close()
fig, ax = print_figure(1.0, 0.5); lab = ['branched designs', r'stage 1: $\tilde{\zeta}>1$', 'stage 2: within 20 %', 'stage 2: within 10 %', 'stage 2: within 5 %']
col = ['0.80', '#9ecae1', '#4f9bcb', '#1f6fb2', '#08306b']; w = 0.16
for j in range(5):
    v = [max(r[j+1], 0.5) for r in rows]; x = np.arange(len(rows)) + (j-2)*w; ax.bar(x, v, w*0.92, color=col[j], label=lab[j])
    for xi, r in zip(x, rows): ax.text(xi, max(r[j+1], 0.5)*1.12, f'{r[j+1]}', ha='center', va='bottom', fontsize=7.5, rotation=90)
ax.set_yscale('log'); ax.set_ylim(0.7, 3e6); ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0].replace('$t=', '$').replace('Monte Carlo', 'Monte Carlo\nsample').replace('baseline', 'baseline\n(Table 1)') for r in rows], fontsize=TICK_PT); ax.text(2.5, 0.0, 'disk thickness (Section 6)', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=TICK_PT, linespacing=3.2, y=-0.16) if False else None
ax.annotate('disk thickness (Section 6)', (2.5, -0.19), xycoords=('data', 'axes fraction'), ha='center', va='top', fontsize=TICK_PT); ax.set_ylabel('Number of designs')
ax.legend(loc='upper left', ncol=2, fontsize=TICK_PT-1, frameon=False, handlelength=1.2, columnspacing=1.2, labelspacing=0.25, borderaxespad=0.3)
save(fig, '../figures/guidance/staged_filter.pdf')
