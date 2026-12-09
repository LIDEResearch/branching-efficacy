#!/bin/bash
# Regenerates every result file of the paper (about 2.5 h on two cores, with statistics and figures).
cd "$(dirname "$0")"; mkdir -p results logs
python3 run_deterministic.py 2 > logs/det2.log 2>&1 &
python3 run_deterministic.py 3 > logs/det3.log 2>&1 &
wait
python3 run_thickness.py paper > logs/thick_paper.log 2>&1 &
python3 run_thickness.py dense > logs/thick_dense.log 2>&1 &
wait
python3 run_mc.py 1e3 1003 2 > logs/mc3.log 2>&1
python3 run_mc.py 1e4 1004 2 > logs/mc4.log 2>&1
python3 run_mc.py 1e5 1005 2 > logs/mc5.log 2>&1
python3 alt_constraints.py > logs/alt_constraints.log 2>&1
for s in stats_feasibility stats_deterministic stats_thickness stats_mc verify_model verify_mesh_independence verify_nu_exponent worked_example; do python3 $s.py > logs/$s.out 2>&1; done
for f in make_figures_det make_figures_thickness make_figures_mc make_figures_numerical make_figure_validation make_figure_operating make_figure_filter make_figure_channel_picture; do python3 $f.py > logs/$f.out 2>&1; done
echo finished > logs/ALL_DONE
