"""Monte Carlo exploration (Section 6, b = 2): sampling and evaluation in chunks.

Inputs: p in {0..6}, n0 in {3..30} (discrete uniform); V in [1e-6, 1] m3 and t in [1e-6, 1e-2] m (log-uniform);
R in [0.1, 1] m and Re in [100, 2300] (uniform); V and R independent. numpy.random.default_rng(seed), drawn in blocks, in this order.
A candidate is kept when it is
  - feasible: the tree and its unbranched reference can be built (mbrsfs.feasible.ok: no overlap, L >= d). The verdict depends on
    V/R^3 only, and is a threshold, V/R^3 <= c(p, n0), with c from about 1e-3 (deep trees, many channels) to about 5 (b = 2); and
  - valid: the thin-disk model describes it, 4 (t/s_p)^2 <= THIN_MAX at the rim (mbrsfs.feasible.valid).
The V range reaches three orders of magnitude below the smallest threshold, so the sampled bounds cut no feasible cell short.
Candidates are drawn until N are kept, and every candidate is recorded (array `candidates`: p, n0, V/R^3, R, t, feasible, valid).
The functions live in the package (not in run_mc.py) so that worker processes can import them, also from the frozen executables."""
import os
import numpy as np
from functools import lru_cache
from . import BASE
from .metrics import evaluate, COLS, row
from .feasible import ok_vr3, valid

CH = 1000                                           # samples per chunk file
INPUT_NAMES = ['p', 'n0', 'V', 'R', 't', 'Re']
CANDIDATE_NAMES = ['p', 'n0', 'V_R3', 'R', 't', 'feasible', 'valid']
LOGV = (-6.0, 0.0)                                  # log10 range of V (m3)
BLOCK = 10000                                       # candidates drawn at a time

@lru_cache(maxsize=None)
def _ok(p, n0, vr3):
    return ok_vr3(2, p, n0, vr3)

def draw(rng, m):
    X = dict(p=rng.integers(0, 7, m), n0=rng.integers(3, 31, m), V=10**rng.uniform(*LOGV, m), R=rng.uniform(0.1, 1, m),
             t=10**rng.uniform(-6, -2, m), Re=rng.uniform(100, 2300, m))
    X['vr3'] = X['V']/X['R']**3
    X['feasible'] = np.array([_ok(int(p), int(n), float(v)) for p, n, v in zip(X['p'], X['n0'], X['vr3'])])
    X['valid'] = valid(2, X['p'], X['n0'], X['R'], X['t'])
    X['ok'] = X['feasible'] & X['valid']
    return X

@lru_cache(maxsize=4)
def sample(N, seed):
    """The first N kept (feasible and valid) candidates of the stream drawn with `seed`, and the record of every candidate drawn
    up to the N-th."""
    rng = np.random.default_rng(seed); acc = []; cand = []; n = 0
    while n < N:
        X = draw(rng, BLOCK); idx = np.flatnonzero(X['ok'])
        if n + len(idx) >= N:                                       # stop at the N-th kept candidate
            last = idx[N - n - 1] + 1; X = {k: v[:last] for k, v in X.items()}; idx = np.flatnonzero(X['ok'])
        acc.append({k: X[k][idx] for k in INPUT_NAMES})
        cand.append(np.column_stack([X['p'], X['n0'], X['vr3'], X['R'], X['t'], X['feasible'], X['valid']]))
        n += len(idx)
    out = {k: np.concatenate([a[k] for a in acc]) for k in INPUT_NAMES}
    out['candidates'] = np.vstack(cand); return out

def one(X, i):
    P = dict(BASE, V=X['V'][i], R=X['R'][i], t=X['t'][i], Re=X['Re'][i])
    try:
        return row(evaluate(2, int(X['p'][i]), int(X['n0'][i]), P))
    except Exception:
        return [float('nan')]*len(COLS)

def chunk_file(N, seed, k):
    return f'results/mc/F_N{N}_s{seed}_{k:04d}.npy'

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
                        input_names=INPUT_NAMES, output_names=COLS, seed=seed, candidates=X['candidates'],
                        candidate_names=CANDIDATE_NAMES, logV_range=np.array(LOGV))
    return int(np.isnan(Y[:, 3]).sum())
