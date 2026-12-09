"""Multi-branching radial symmetric flow structures (MBRSFS): geometry, hydraulics, conjugate thermal model, metrics."""
__version__ = '1.0.0'
# Baseline: water at 300 K (rho = 997 kg/m3, cp = 4179 J/kg K, mu = 8.55e-4 Pa s, kf = 0.613 W/m K; Pr = 5.83) and a silicon disk at 300 K
# (k = 148 W/m K). Values of Incropera et al., Fundamentals of Heat and Mass Transfer, Tables A.6 and A.1.
# Until 2026-11-27 the baseline was a model fluid with round values (k = 100, kf = 0.1, cp = 4180, mu = 1e-4, rho = 1e3; Pr = 4.18);
# the results obtained with it are kept in results_modelfluid_2026-11-27/.
# Until 2026-12-04 the channel volume was V = 0.1 m3 (V/R^3 = 0.1). At that volume only 3 % of the branched designs of the map can be
# built (mbrsfs.geometry.feasibility, which depends on V/R^3, b, p and n0 only), so the baseline moved to V/R^3 = 0.01.
BASE = dict(R=1.0, V=0.01, t=1e-3, Re=1000.0, k=148.0, kf=0.613, cp=4179.0, mu=8.55e-4, rho=997.0)
