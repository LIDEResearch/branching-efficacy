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
RTOL_MC = 1e-2       # Monte Carlo rows span extreme geometries, where a different Triangle build (e.g. on Apple silicon)
                     # can move the peak temperature by up to the mesh error (row 500: 0.43 %; the converged value is reached
                     # by the other mesh); the published deterministic rows above stay at 0.2 %

@pytest.mark.parametrize('b, p, n0', [(2, 1, 3), (2, 3, 3), (2, 6, 7), (2, 10, 3), (3, 2, 5), (3, 6, 3), (2, 4, 120)])
def test_deterministic_rows(b, p, n0):
    D = pd.read_csv(os.path.join(RES, f'deterministic_b{b}.csv')); r = D[(D.b == b) & (D.p == p) & (D.n0 == n0)].iloc[0]
    o = evaluate(b, p, n0, BASE)
    for c in ('Tm', 'W', 'Wt', 'eff', 'Sv', 'd0', 'mdot'):
        assert o[c] == pytest.approx(r[c], rel=RTOL), c

def test_worked_example():
    o = evaluate(2, 3, 3, BASE)                # Section 9 of the annex (baseline V/R^3 = 0.01)
    assert o['feasible'] and o['ref_ok']
    assert o['eff'] == pytest.approx(3.312, abs=1e-3) and o['eff']*o['Wt'] == pytest.approx(8.346, abs=1e-3) and o['Wt'] == pytest.approx(2.520, abs=1e-3)

def test_monte_carlo_sample_and_rows():
    z = np.load(os.path.join(RES, 'mc_N1000.npz'), allow_pickle=True); X = sample(1000, int(z['seed']))
    assert list(z['input_names']) == INPUT_NAMES and list(z['output_names']) == COLS
    np.testing.assert_allclose(np.column_stack([X[k] for k in INPUT_NAMES]), z['inputs'], rtol=1e-12)
    h = COLS.index('r_hot')                    # hot-spot radius: a mesh node on a flat temperature profile, so it moves by
    for i in (0, 1, 2, 500):                   # a few element sizes between meshes (row 500: 0.956-0.992 R as the mesh is refined)
        o, r = np.array(one(X, i), float), np.array(z['outputs'][i], float)
        np.testing.assert_allclose(np.delete(o, h), np.delete(r, h), rtol=RTOL_MC, equal_nan=True)
        assert abs(o[h] - r[h]) <= 0.05 or (np.isnan(o[h]) and np.isnan(r[h]))

def test_cli_evaluate_json():
    import json, subprocess
    out = subprocess.run([sys.executable, '-m', 'branching_efficacy', 'evaluate', '--p', '2', '--n0', '4', '--json'], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    o = json.loads(out); assert o['b'] == 2 and o['p'] == 2 and o['n0'] == 4 and o['eff'] > 0

@pytest.mark.parametrize('V, b, p, n0, ok, overlap, short', [
    (0.01, 2, 1, 3, True, [], []),             # baseline, V/R^3 = 0.01
    (0.01, 2, 6, 3, True, [], []),
    (0.01, 2, 7, 3, False, [], [7]),           # the last level is shorter than wide (L/d = 0.95)
    (0.01, 3, 3, 3, True, [], []),
    (0.01, 3, 4, 3, False, [], [4]),
    (0.01, 2, 0, 360, True, [], []),
    (0.1, 2, 3, 4, True, [], []),              # former baseline, V/R^3 = 0.1
    (0.1, 2, 3, 3, False, [], [0]),            # level 0 shorter than wide (L/d = 0.72)
    (0.1, 2, 6, 3, False, [6], [0, 5, 6]),
    (0.1, 2, 0, 311, False, [0], []),          # unbranched reference: 311 channels of 20 mm no longer fit on the rim
])
def test_feasibility(V, b, p, n0, ok, overlap, short):
    from mbrsfs.geometry import geometry, feasibility
    from mbrsfs.hydraulics import design
    from mbrsfs.feasible import check
    P = dict(BASE, V=V); g = geometry(b, p, n0); f = feasibility(g, design(g, P)['d0'], P['R'], P['t'])
    assert f['ok'] == ok and list(np.flatnonzero(f['overlap'])) == overlap and list(np.flatnonzero(f['short'])) == short
    assert f['ok'] == (f['d_over_s_max'] <= 1 and f['aspect_min'] >= 1)
    assert check(b, p, n0, P)['ok'] == ok                                      # the shared helper gives the same verdict

def test_feasibility_depends_on_V_over_R3_only():
    from mbrsfs.feasible import check
    for b, p, n0 in [(2, 5, 4), (2, 6, 3), (3, 3, 5)]:
        v = [check(b, p, n0, dict(BASE, V=0.01*R**3, R=R, t=t))['ok'] for R, t in ((1.0, 1e-3), (0.2, 1e-5), (5.0, 1e-2))]
        assert len(set(v)) == 1

def test_monte_carlo_sample_feasible_and_valid():
    from mbrsfs.feasible import ok, valid
    from mbrsfs.montecarlo import CANDIDATE_NAMES
    X = sample(1000, 1003); C = X['candidates']; f, v = CANDIDATE_NAMES.index('feasible'), CANDIDATE_NAMES.index('valid')
    kept = (C[:, f] > 0) & (C[:, v] > 0)
    assert len(X['p']) == 1000 and int(kept.sum()) == 1000 and kept[-1]
    for i in (0, 10, 999):
        assert ok(2, int(X['p'][i]), int(X['n0'][i]), dict(BASE, V=X['V'][i], R=X['R'][i], t=X['t'][i]))
        assert valid(2, int(X['p'][i]), int(X['n0'][i]), X['R'][i], X['t'][i])
