#!/bin/bash
# Regenerates every result file of the paper (about 1.5 h on two cores).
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
echo finished > logs/ALL_DONE
