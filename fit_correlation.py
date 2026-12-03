"""Design correlation for Branching Efficacy from the Monte Carlo sample (Section 7.5), by genetic programming (symbolic regression).
Inputs are groups known before any solution: p, n0, x0 = R/(d0_ref Re) (dimensionless length of the unbranched channel, d0_ref from the volume
constraint), tau = t/R and M0 (heat-capacity rate of the unbranched layout). Target: Branching Efficacy of the branched designs (b = 2).
Usage: python3 fit_correlation.py [generations] -> results/correlation_gp.txt"""
import sys, numpy as np, pandas as pd
from gplearn.genetic import SymbolicRegressor
from gplearn.functions import make_function
from mbrsfs import BASE
def load():
    z = np.load('results/mc_N100000.npz', allow_pickle=True)
    T = pd.DataFrame(z['outputs'], columns=list(z['output_names'])); I = pd.DataFrame(z['inputs'], columns=list(z['input_names']))
    for c in ('V', 'R', 't', 'Re'): T[c] = I[c].values
    T['gain'] = T.eff*T.Wt; T = T[T.p > 0].copy()
    d0r = np.sqrt(4*T.V/(np.pi*T.n0*T.R)); T['x0'] = T.R/(d0r*T.Re); T['tau'] = T.t/T.R
    T['M0'] = (np.pi/4*T.n0*BASE['mu']*d0r*T.Re)*BASE['cp']/(BASE['k']*T.t); return T
if __name__ == '__main__':
    gen = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    T = load(); rng = np.random.default_rng(1); idx = rng.permutation(len(T)); tr, te = idx[:20000], idx[20000:]
    X = np.column_stack([T.p, T.n0, np.log10(T.x0), np.log10(T.tau), np.log10(T.M0)]); names = ['p', 'n0', 'lx', 'ltau', 'lM']
    pexp = make_function(function=lambda a: np.exp(-np.clip(np.abs(a), 0, 50)), name='dexp', arity=1)
    out = open('results/correlation_gp.txt', 'w')
    for target in ('eff', 'gain', 'Wt'):
        y = T[target].values
        est = SymbolicRegressor(population_size=2000, generations=gen, tournament_size=20, function_set=('add', 'sub', 'mul', 'div', 'sqrt', 'log', 'inv', pexp),
                                metric='mse', parsimony_coefficient=2e-4, const_range=(-5, 5), init_depth=(2, 5), p_crossover=0.7, p_subtree_mutation=0.1,
                                p_hoist_mutation=0.05, p_point_mutation=0.1, max_samples=0.9, feature_names=names, n_jobs=1, random_state=3, verbose=0)
        est.fit(X[tr], y[tr]); yp = est.predict(X[te]); r2 = 1 - ((y[te]-yp)**2).sum()/((y[te]-y[te].mean())**2).sum(); rel = np.abs(yp/y[te]-1)
        s = f'{target}: R2 = {r2:.4f}; relative error: mean {100*rel.mean():.1f} %, 90th percentile {100*np.quantile(rel, .9):.1f} %, max {100*rel.max():.0f} %; length {est._program.length_}\n   {est._program}\n'
        print(s); out.write(s); out.flush()
