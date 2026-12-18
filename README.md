# Branching Efficacy — model of multi-branching radial flow structures

Software and reproduction package of

> M. R. Clemente and M. R. O. Panão, *Branching Efficacy of radial flow structures: when is branching worth its cost?*
> submitted to the *International Journal of Heat and Mass Transfer*.

It computes the geometry, the hydraulics with developing flow, the conjugate thermal field and the **Branching Efficacy** of
multi-branching radial symmetric flow structures (MBRSFS) cooling a disk, and it regenerates every result file, table and figure of the paper.
**All algorithms of the simulation are in this repository.** `TechnicalAnnex/TechnicalAnnex.pdf` explains them in detail (equations,
derivations, numerical choices, checks, a worked example and the source of the model); start there.

[![tests](https://github.com/LIDEResearch/branching-efficacy/actions/workflows/tests.yml/badge.svg)](https://github.com/LIDEResearch/branching-efficacy/actions/workflows/tests.yml)
[![build](https://github.com/LIDEResearch/branching-efficacy/actions/workflows/build.yml/badge.svg)](https://github.com/LIDEResearch/branching-efficacy/actions/workflows/build.yml)
<!-- TODO after the first Zenodo release: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

## Download (no Python needed)

Ready-to-run programs are attached to every [release](https://github.com/LIDEResearch/branching-efficacy/releases):

| System | File | How to start it |
|---|---|---|
| Windows 10/11 (64-bit) | `BranchingEfficacy-<version>-windows-x64.zip` | Unzip, open the folder, double-click `BranchingEfficacy.exe` |
| macOS 11+ Apple silicon (M1–M4) | `BranchingEfficacy-<version>-macos-arm64.dmg` | Open the dmg, drag *BranchingEfficacy* to *Applications* |
| macOS 11+ Intel | `BranchingEfficacy-<version>-macos-x86_64.dmg` | as above |

The programs are not signed with a commercial certificate, so the operating system warns on the first start:
- **Windows** (SmartScreen, "Windows protected your PC"): *More info* → *Run anyway*.
- **macOS** ("cannot be opened because the developer cannot be verified"): right-click the app → *Open* → *Open*; or once, in a terminal,
  `xattr -dr com.apple.quarantine /Applications/BranchingEfficacy.app`.

### The design calculator

Double-clicking opens a window where one design is defined — branching number `b`, levels `p`, initial channels `n0`, disk radius,
channel volume, thickness, inlet Reynolds number and the properties of the disk and the fluid (defaults: the baseline of the paper,
water and a silicon disk at 300 K). *Evaluate* solves the design and its unbranched reference and shows the Branching Efficacy, its two
factors (thermal gain and pumping-power ratio), the dimensionless thermal resistance `T~m`, pumping power, Svelteness, `d0`, the mass flow rate, the packing
`A0/(pi R^2)` and the hot spot, together with the channel layout and the disk temperature field. Results can be saved as JSON and the figure as
PDF/PNG/SVG. *Help* opens the technical annex.

### The command line

The same program runs the model and the reproduction scripts from a terminal. The command is

- Windows: `branching-efficacy-cli.exe` (in the unzipped folder)
- macOS: `/Applications/BranchingEfficacy.app/Contents/MacOS/BranchingEfficacy`
- from the Python source: `python -m branching_efficacy` (or `branching-efficacy` after `pip install .`)

```
branching-efficacy evaluate --b 2 --p 3 --n0 4            # one design (all inputs: evaluate --help); --json for JSON
branching-efficacy list                                   # the reproduction scripts and what they produce
branching-efficacy reproduce --stage verify               # verification and validation (a few minutes)
branching-efficacy reproduce                              # everything: results (about 1.5 h on two cores), verification, statistics, figures
branching-efficacy run worked_example.py                  # one script
branching-efficacy cite                                   # how to cite
```
Outputs are written to `./branching-efficacy-output` (option `--workdir`): the scripts run in `<workdir>/python` (result files in
`python/results`), and figures and tables go to `<workdir>/figures`, `<workdir>/tables` and `<workdir>/supplementary`, as in the
manuscript folder. `fit_correlation*.py` need the optional package `gplearn` and are run from the Python source only.

## Running from the Python source

Requirements: Python 3.10+, `numpy`, `scipy`, `pandas`, `matplotlib`, `triangle`. The exact versions used for the released programs are in
`requirements.txt`.

```bash
python -m pip install -r requirements.txt     # or: python -m pip install -e .
python -m pytest                              # regression tests against the published result files (seconds)
python -m branching_efficacy                  # design calculator
```

The scripts can also be run directly, as when the paper was prepared:

```bash
./run_all.sh                      # all result files (about 1.5 h on two cores) -> results/
python3 verify_model.py           # verification of the solver -> results/verification.txt
python3 stats_deterministic.py    # numbers of Section 4      -> results/stats_deterministic.txt
python3 stats_thickness.py        # numbers of Section 5      -> results/stats_thickness.txt
python3 stats_mc.py               # Monte Carlo study (companion paper, in preparation) -> results/stats_mc.txt
python3 stats_compare.py          # old against new on the same designs -> results/stats_compare.txt
python3 make_figures_det.py       # ../figures/laminar/*.pdf
python3 make_figures_thickness.py # ../figures/thickness/*.pdf, ../supplementary/thickness_vs_n0/*.pdf
python3 make_figures_numerical.py # ../figures/numerical/*.pdf (temperature fields, flow path, method sketches)
python3 make_figure_operating.py  # ../figures/laminar/Operating_*.pdf (three operating conditions)
python3 make_figure_filter.py --without-mc  # ../figures/guidance/staged_filter.pdf
python3 make_graphical_abstract.py # ../figures/graphical_abstract.{pdf,png}
python3 make_figures_mc.py        # Monte Carlo figures (companion paper) -> ../figures/montecarlo/*.pdf
```

Monte Carlo seeds: 1003 (N = 1e3), 1004 (N = 1e4), 1005 (N = 1e5), `numpy.random.default_rng` (sampling in `mbrsfs/montecarlo.py`).
Figures keep the file names and the design of the original MATLAB figures (`figstyle.py`).

## Model (Section 2 of the paper and Section S1 of its Supplementary Material)

Python implementation of the MBRSFS model used in the paper after the correction of the thermal model.

| Part | What is computed | File |
|---|---|---|
| Geometry | branching angles from the Hagen–Poiseuille objective (2023 paper), radii, lengths, diameter ratios, Svelteness | `mbrsfs/geometry.py` |
| Hydraulics | `d0` from the volume constraint, mass flow rate from the inlet Reynolds number, pumping power with the apparent friction factor of the entrance region (Shah 1978) | `mbrsfs/hydraulics.py` |
| Thermal | plate with a uniform heat flux imposed on one face (other face and rim insulated), in-plane conduction; channels as lines with `q' = pi Nu kf (Tw - Tf)`; energy balance of every stream; local Nu of simultaneously developing flow (Churchill & Ozoe 1973). Linear finite elements on half a sector, exact (exponential) stream balance per channel edge | `mbrsfs/thermal.py` |
| Metrics | thermal gain, pumping-power ratio and Efficacy (the paper's metrics); `zeta`, `Psi`, `Psi~` are still computed but no longer reported; `legacy()` evaluates the earlier three-term estimate (used only by the internal comparison report, not by the paper) | `mbrsfs/metrics.py` |
| Monte Carlo | sampling of the inputs and evaluation in chunks (companion paper, in preparation) | `mbrsfs/montecarlo.py` |

The desktop and command-line front end is in `branching_efficacy/`; it calls the model above and does not change it.

## Result files

- `results/deterministic_b{2,3}.csv` — baseline sweep, p = 0–10, n0 = 3–360. Columns of the present model, plus `Tm_fd`, `eff_fd`
  (2-D model with fully developed flow) and `Tm_old`, `eff_old` (three-term estimate) for n0 ≤ 30.
- `results/thickness_{paper,dense}.csv` — coupled scaling of Section 5.
- `results/mc_N{1000,10000,100000}.npz` — Monte Carlo inputs and outputs (companion paper); `results/mc_legacy_N100000.npz` — the same samples
  evaluated with the three-term estimate.
- `results/verification.txt`, `results/stats_*.txt` — text outputs quoted in the paper.

## Validation against a three-dimensional conjugate simulation

```
python3 rectduct.py               # entrance solution of a rectangular duct with one adiabatic wall; check against Shah & London, Table 44
python3 verify_reddy2008.py       # variants A-H against Reddy et al. (2008), Fig. 3(a), Table 3 and Mcr -> results/verify_reddy2008.json
python3 make_figure_validation.py # ../figures/numerical/N5_validation_reddy.pdf (variant H)
```
The digitised points of Reddy et al. are in `verify_reddy2008.py` (`FIG3A`).

## Technical annex

```
python3 worked_example.py                        # numbers of Section 9 of the annex -> results/worked_example.txt
cd TechnicalAnnex && pdflatex TechnicalAnnex && pdflatex TechnicalAnnex
```
`TechnicalAnnex/figures/` holds copies of the figures it uses, so the folder compiles on its own (the listings read `../mbrsfs/*.py`).

## Building the programs

The GitHub Actions workflow `.github/workflows/build.yml` runs the tests on Windows and macOS, builds the programs with PyInstaller
(`packaging/branching_efficacy.spec`) and, for a tag `v*`, attaches them to a GitHub release. Locally:

```bash
python -m pip install -r requirements-build.txt
pyinstaller --noconfirm packaging/branching_efficacy.spec   # -> dist/BranchingEfficacy/ (Windows) or dist/BranchingEfficacy.app (macOS)
```
A macOS build has to be made on macOS.

## How to cite

Please cite the paper above and the archived release of this software (`CITATION.cff`; GitHub shows it under *Cite this repository*).

## License

MIT — see `LICENSE`.
