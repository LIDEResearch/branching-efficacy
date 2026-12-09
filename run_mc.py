"""Monte Carlo exploration (Section 6, b = 2).  Usage: python3 run_mc.py <N> <seed> [workers]
Inputs: p in {0..6}, n0 in {3..30} (discrete uniform); V/R^3 in [1e-3, 1e-1] and t in [1e-6, 1e-2] m (log-uniform);
R in [0.1, 1] m and Re in [100, 2300] (uniform); V = (V/R^3) R^3; only feasible designs are kept. Chunks are saved in results/mc and skipped when they exist.
The sampling and the evaluation are in mbrsfs/montecarlo.py."""
import sys
sys.path.insert(0, '.')
from mbrsfs.montecarlo import run

if __name__ == '__main__':
    N = int(float(sys.argv[1])); seed = int(sys.argv[2]); nw = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    print('done', N, 'failed:', run(N, seed, nw))
