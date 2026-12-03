"""Monte Carlo exploration (Section 6, b = 2): sampling and evaluation in chunks.

Inputs: p in {0..6}, n0 in {3..30} (discrete uniform); V in [1e-3, 1] m3 and t in [1e-6, 1e-2] m (log-uniform);
R in [0.1, 1] m and Re in [100, 2300] (uniform); numpy.random.default_rng(seed), drawn in this order.
The functions live in the package (not in run_mc.py) so that worker processes can import them, also from the
frozen executables."""
import os
import numpy as np
from functools import lru_cache
from . import BASE
from .metrics import evaluate, COLS, row

CH = 1000                                           # samples per chunk file
INPUT_NAMES = ['p', 'n0', 'V', 'R', 't', 'Re']

@lru_cache(maxsize=4)
def sample(N, seed):
    rng = np.random.default_rng(seed)
    return dict(p=rng.integers(0, 7, N), n0=rng.integers(3, 31, N), V=10**rng.uniform(-3, 0, N), R=rng.uniform(0.1, 1, N),
                t=10**rng.uniform(-6, -2, N), Re=rng.uniform(100, 2300, N))

def one(X, i):
    P = dict(BASE, V=X['V'][i], R=X['R'][i], t=X['t'][i], Re=X['Re'][i])
    try:
        return row(evaluate(2, int(X['p'][i]), int(X['n0'][i]), P))
    except Exception:
        return [float('nan')]*len(COLS)

def chunk_file(N, seed, k):
    return f'results/mc/N{N}_s{seed}_{k:04d}.npy'

def chunk(args):
    """Evaluates chunk k of the sample (N, seed) into results/mc/; skipped when the file exists."""
    N, seed, k = args; fn = chunk_file(N, seed, k)
    if os.path.exists(fn): return
    X = sample(N, seed); idx = range(k*CH, min((k+1)*CH, N)); np.save(fn, np.array([one(X, i) for i in idx]))

def run(N, seed, workers=2):
    """Evaluates the whole sample and writes results/mc_N{N}.npz. Returns the number of failed evaluations."""
    from multiprocessing import Pool
    os.makedirs('results/mc', exist_ok=True); nk = (N + CH - 1)//CH; X = sample(N, seed)
    with Pool(workers) as pool:
        for j, _ in enumerate(pool.imap_unordered(chunk, [(N, seed, k) for k in range(nk)])): print(N, j+1, '/', nk, flush=True)
    Y = np.vstack([np.load(chunk_file(N, seed, k)) for k in range(nk)])
    np.savez_compressed(f'results/mc_N{N}.npz', inputs=np.column_stack([X[k] for k in INPUT_NAMES]), outputs=Y,
                        input_names=INPUT_NAMES, output_names=COLS, seed=seed)
    return int(np.isnan(Y[:, 3]).sum())
