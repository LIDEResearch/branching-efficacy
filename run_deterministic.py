"""Baseline sweep (Table 1): b, p = 0..10, n0 = 3..360.  Usage: python3 run_deterministic.py <b>
Columns: outputs of the present model, then Efficacy with fully developed flow on the same 2-D model (eff_fd: Nu = 4.36,
Hagen-Poiseuille friction), T~m/Efficacy of the earlier three-term estimate (Tm_old, eff_old) for n0 <= 30, and the geometric
feasibility of the design and of its reference (feasible, ref_ok, d_over_s, aspect_min, thin; mbrsfs.geometry.feasibility)."""
import sys, csv, time
sys.path.insert(0, '.')
from mbrsfs import BASE
from mbrsfs.metrics import evaluate, legacy, COLS, row, FEAS_COLS, frow
b = int(sys.argv[1]); t0 = time.time()
with open(f'results/deterministic_b{b}.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(COLS + ['Tm_fd', 'eff_fd', 'Tm_old', 'eff_old'] + FEAS_COLS)
    for n0 in range(3, 361):
        ref = evaluate(b, 0, n0, BASE); reff = evaluate(b, 0, n0, BASE, nu='fd', friction='hp') if n0 <= 30 else None
        for p in range(0, 11):
            o = ref if p == 0 else evaluate(b, p, n0, BASE, ref=ref); ex = [float('nan')]*4
            if n0 <= 30:
                o2 = reff if p == 0 else evaluate(b, p, n0, BASE, nu='fd', friction='hp', ref=reff); lg = legacy(b, p, n0, BASE)
                ex = [o2['Tm'], o2['eff'], lg['Tm'], lg['eff']]
            w.writerow(row(o) + ex + frow(o))
        f.flush(); print(n0, round(time.time()-t0), 's', flush=True)
