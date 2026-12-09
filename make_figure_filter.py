"""Staged filter of Section 7.3: number of designs that survive each stage, for sets of designs that share their constraints
(baseline of Table 1, four thicknesses of Section 5) and for the Monte Carlo sample. Output: ../figures/guidance/staged_filter.pdf
and results/staged_filter.txt
Stages: (1) geometric feasibility (tree and reference can be built), (2) Branching Efficacy admissibility (Efficacy > 1),
(3) imperfection bandwidth on Branching Efficacy. For the Monte Carlo sample the designs before stage 1 are the candidates drawn
(the sample keeps only the feasible ones)."""
import os, numpy as np, pandas as pd
from figstyle import *
os.makedirs('../figures/guidance', exist_ok=True); out = open('results/staged_filter.txt', 'w')
D = pd.concat([pd.read_csv(f'results/deterministic_b{b}.csv') for b in (2, 3)], ignore_index=True)
A = pd.read_csv('results/thickness_paper.csv')
for X in (D, A): X['ok'] = (X.feasible > 0) & (X.ref_ok > 0)
z = np.load('results/mc_N100000.npz', allow_pickle=True); T = pd.DataFrame(z['outputs'], columns=list(z['output_names'])); T['ok'] = True
C = pd.DataFrame(z['candidates'], columns=list(z['candidate_names']))
sets = [('baseline', D[D.p > 0], None)]
for t in sorted(A.t.unique()):
    a = A[(np.isclose(A.t, t)) & (A.n0 <= 30) & (A.p > 0)]; sets.append((r'$t=%g\,\mu$m' % (t*1e6), a, None))
sets.append(('Monte Carlo', T[T.p > 0], int((C.p > 0).sum())))
BW = (0.20, 0.10, 0.05); rows = []
for name, s, ncand in sets:
    n0_ = ncand if ncand is not None else len(s); fe = s[s.ok]; adm = fe[fe.eff > 1]
    r = adm.eff/adm.eff.max() if len(adm) else adm.eff; keep = [int((r >= 1-e).sum()) for e in BW]
    rows.append((name, n0_, len(fe), len(adm), *keep))
    line = f'{name}: branched designs {n0_}, feasible {len(fe)}, admissible {len(adm)}, kept by a bandwidth of 20/10/5 %: {keep}'
    for e in BW:
        k = adm[r >= 1-e]; line += f' | {int(e*100)} %: n0 {sorted(k.n0.unique().astype(int).tolist())}, p {sorted(k.p.unique().astype(int).tolist())}' + (f", b {sorted(k.b.unique().astype(int).tolist())}" if 'b' in k and k.b.nunique() > 1 else '')
    print(line); out.write(line + '\n')
out.close()
fig, ax = print_figure(1.0, 0.5)
lab = ['branched designs', 'stage 1: feasible', r'stage 2: $\tilde{\zeta}>1$', 'stage 3: within 20 %', 'stage 3: within 10 %', 'stage 3: within 5 %']
col = ['0.80', '0.55', '#9ecae1', '#4f9bcb', '#1f6fb2', '#08306b']; w = 0.135
for j in range(6):
    v = [max(r[j+1], 0.5) for r in rows]; x = np.arange(len(rows)) + (j-2.5)*w; ax.bar(x, v, w*0.92, color=col[j], label=lab[j])
    for xi, r in zip(x, rows): ax.text(xi, max(r[j+1], 0.5)*1.12, f'{r[j+1]}', ha='center', va='bottom', fontsize=7, rotation=90)
ax.set_yscale('log'); ax.set_ylim(0.7, 3e6); ax.set_xticks(range(len(rows)))
ax.set_xticklabels([r[0].replace('$t=', '$').replace('Monte Carlo', 'Monte Carlo\nsample').replace('baseline', 'baseline\n(Table 1)') for r in rows], fontsize=TICK_PT)
ax.annotate('disk thickness (Section 5)', (2.5, -0.19), xycoords=('data', 'axes fraction'), ha='center', va='top', fontsize=TICK_PT); ax.set_ylabel('Number of designs')
ax.legend(loc='upper left', ncol=3, fontsize=TICK_PT-1, frameon=False, handlelength=1.2, columnspacing=1.0, labelspacing=0.25, borderaxespad=0.3)
save(fig, '../figures/guidance/staged_filter.pdf')
