"""Genetic programming (symbolic regression) on the cell medians of the Monte Carlo sample: Branching Efficacy as a function of the
branching level p and the number of initial channels n0 (b = 2), then checked against every branched design of the sample.
Usage: python3 fit_correlation_cells.py seed parsimony -> appended to results/correlation_gp_cells.txt"""
import sys, numpy as np, pandas as pd
from gplearn.genetic import SymbolicRegressor
from fit_correlation import load
seed = int(sys.argv[1]); pars = float(sys.argv[2]); T = load()
C = T.groupby(['p', 'n0']).eff.median().reset_index(); X = C[['p', 'n0']].values.astype(float); y = C.eff.values
est = SymbolicRegressor(population_size=5000, generations=60, tournament_size=20, function_set=('add', 'sub', 'mul', 'div', 'sqrt', 'log', 'inv'),
                        metric='mse', parsimony_coefficient=pars, const_range=(-3, 3), init_depth=(2, 5), p_crossover=0.7, p_subtree_mutation=0.1,
                        p_hoist_mutation=0.05, p_point_mutation=0.1, feature_names=['p', 'n0'], n_jobs=1, random_state=seed, verbose=0)
est.fit(X, y); yc = est.predict(X); ya = est.predict(T[['p', 'n0']].values.astype(float)); e = T.eff.values
r2c = 1 - ((y-yc)**2).sum()/((y-y.mean())**2).sum(); r2 = 1 - ((e-ya)**2).sum()/((e-e.mean())**2).sum(); rel = np.abs(ya/e-1)
s = (f'seed {seed} parsimony {pars}: length {est._program.length_}; cells: R2 {r2c:.4f}, max rel. error {100*np.abs(yc/y-1).max():.1f} %; all designs: R2 {r2:.4f}, '
     f'mean rel. error {100*rel.mean():.1f} %, 90th pct {100*np.quantile(rel, .9):.1f} %, share right side of unity {100*((ya > 1) == (e > 1)).mean():.1f} %\n   {est._program}\n')
print(s); open('results/correlation_gp_cells.txt', 'a').write(s)
