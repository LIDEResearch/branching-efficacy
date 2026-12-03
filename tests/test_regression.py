"""Regression tests: the model must reproduce the published result files (results/) on every platform.
Run with:  python -m pytest tests"""
import os, sys
import numpy as np, pandas as pd, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from mbrsfs import BASE
from mbrsfs.metrics import evaluate, COLS
from mbrsfs.montecarlo import sample, one, INPUT_NAMES
RES = os.path.join(ROOT, 'results')
RTOL = 2e-3          # meshes come from Triangle; its output may differ in the last digits between builds

@pytest.mark.parametrize('b, p, n0', [(2, 1, 3), (2, 3, 3), (2, 6, 7), (2, 10, 3), (3, 2, 5), (3, 6, 3), (2, 4, 120)])
def test_deterministic_rows(b, p, n0):
    D = pd.read_csv(os.path.join(RES, f'deterministic_b{b}.csv')); r = D[(D.b == b) & (D.p == p) & (D.n0 == n0)].iloc[0]
    o = evaluate(b, p, n0, BASE)
    for c in ('Tm', 'W', 'Wt', 'eff', 'Sv', 'd0', 'mdot'):
        assert o[c] == pytest.approx(r[c], rel=RTOL), c

def test_worked_example():
    o = evaluate(2, 3, 4, BASE)                # Section 9 of the annex
    assert o['feasible']
    assert o['eff'] == pytest.approx(2.488, abs=1e-3) and o['eff']*o['Wt'] == pytest.approx(6.090, abs=1e-3) and o['Wt'] == pytest.approx(2.448, abs=1e-3)

def test_monte_carlo_sample_and_rows():
    z = np.load(os.path.join(RES, 'mc_N1000.npz'), allow_pickle=True); X = sample(1000, int(z['seed']))
    assert list(z['input_names']) == INPUT_NAMES and list(z['output_names']) == COLS
    np.testing.assert_allclose(np.column_stack([X[k] for k in INPUT_NAMES]), z['inputs'], rtol=1e-12)
    for i in (0, 1, 2, 500):
        np.testing.assert_allclose(one(X, i), z['outputs'][i], rtol=RTOL, equal_nan=True)

def test_cli_evaluate_json():
    import json, subprocess
    out = subprocess.run([sys.executable, '-m', 'branching_efficacy', 'evaluate', '--p', '2', '--n0', '4', '--json'], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    o = json.loads(out); assert o['b'] == 2 and o['p'] == 2 and o['n0'] == 4 and o['eff'] > 0

@pytest.mark.parametrize('b, p, n0, ok, overlap, short', [
    (2, 1, 3, True, [], []),
    (2, 3, 4, True, [], []),                   # the worked example of the annex
    (2, 3, 3, False, [], [0]),                 # the former worked example: level 0 is shorter than wide (L/d = 0.72)
    (2, 6, 3, False, [6], [0, 5, 6]),
    (3, 2, 6, True, [], []),
    (2, 0, 300, True, [], []),
    (2, 0, 311, False, [0], []),               # unbranched reference: 311 channels of 20 mm no longer fit on the rim
])
def test_feasibility(b, p, n0, ok, overlap, short):
    from mbrsfs.geometry import geometry, feasibility
    from mbrsfs.hydraulics import design
    g = geometry(b, p, n0); f = feasibility(g, design(g, BASE)['d0'], BASE['R'], BASE['t'])
    assert f['ok'] == ok and list(np.flatnonzero(f['overlap'])) == overlap and list(np.flatnonzero(f['short'])) == short
    assert f['ok'] == (f['d_over_s_max'] <= 1 and f['aspect_min'] >= 1)
