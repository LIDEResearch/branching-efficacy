"""The reproduction scripts of the paper (run_*.py, verify_*.py, stats_*.py, make_figure*.py, ...) and how to run them.

The scripts read and write paths relative to the folder they run in: results/ and logs/ there, and ../figures, ../tables,
../supplementary one level up. They are therefore run inside <workdir>/python, so that all outputs stay under <workdir>.
In the frozen executables the scripts are bundled in <bundle>/scripts; from a source checkout they are the top-level .py files."""
import os, sys, runpy, shutil

# What each script needs before it can run (other than the package itself)
NEEDS_RESULTS = {
    'stats_deterministic.py': ['deterministic_b2.csv', 'deterministic_b3.csv'],
    'stats_thickness.py': ['thickness_paper.csv', 'thickness_dense.csv'],
    'stats_mc.py': ['mc_N1000.npz', 'mc_N10000.npz', 'mc_N100000.npz'],
    'stats_feasibility.py': ['deterministic_b2.csv', 'deterministic_b3.csv', 'thickness_paper.csv', 'mc_N100000.npz'],
    'stats_compare.py': ['deterministic_b2.csv', 'deterministic_b3.csv', 'mc_N100000.npz'],
    'verify_mesh_independence.py': ['mc_N10000.npz'],
    'make_figure_filter.py': ['deterministic_b2.csv', 'deterministic_b3.csv', 'thickness_paper.csv', 'mc_N100000.npz'],
    'make_figures_det.py': ['deterministic_b2.csv', 'deterministic_b3.csv'],
    'make_figures_thickness.py': ['thickness_paper.csv', 'thickness_dense.csv'],
    'make_figures_mc.py': ['mc_N1000.npz', 'mc_N10000.npz', 'mc_N100000.npz'],
    'make_figure_operating.py': ['operating_conditions.csv'],
    'fit_correlation.py': ['mc_N100000.npz'],
    'fit_correlation_cells.py': ['mc_N100000.npz'],
}
SOURCE_ONLY = {'fit_correlation.py': 'gplearn', 'fit_correlation_cells.py': 'gplearn'}   # optional dependency, not in the executables
HELPERS = {'figstyle.py', 'treedraw.py'}                                                  # imported by the scripts, not run on their own
OUT_DIRS = ['python/results/mc', 'python/logs', 'figures/laminar', 'figures/thickness', 'figures/montecarlo', 'figures/numerical',
            'figures/guidance', 'figures/geometry', 'tables', 'supplementary/thickness_vs_n0']

def frozen():
    return bool(getattr(sys, 'frozen', False))

def bundle_dir():
    """Folder of the bundled data files (frozen) or the repository root (source checkout)."""
    if frozen(): return getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def scripts_dir():
    d = os.path.join(bundle_dir(), 'scripts') if frozen() else bundle_dir()
    if not os.path.exists(os.path.join(d, 'run_deterministic.py')):
        raise SystemExit('The reproduction scripts were not found. Run from a clone of the repository (python -m branching_efficacy ...) '
                         'or from the released executable.')
    return d

def shipped_results_dir():
    """results/ of the repository (source checkout only; the executables do not carry the 20 MB of result files)."""
    d = os.path.join(bundle_dir(), 'results')
    return d if (not frozen() and os.path.isdir(d)) else None

def annex_pdf():
    for p in (os.path.join(bundle_dir(), 'docs', 'TechnicalAnnex.pdf'), os.path.join(bundle_dir(), 'TechnicalAnnex', 'TechnicalAnnex.pdf')):
        if os.path.exists(p): return p
    return None

def available():
    """(name, first line of the docstring) of every runnable script."""
    import ast
    d = scripts_dir(); out = []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith('.py') or fn in HELPERS or fn == 'setup.py': continue
        try:
            doc = ast.get_docstring(ast.parse(open(os.path.join(d, fn), encoding='utf-8').read())) or ''
        except SyntaxError:
            doc = ''
        out.append((fn, doc.strip().splitlines()[0] if doc.strip() else ''))
    return out

def prepare_workdir(workdir):
    workdir = os.path.abspath(workdir)
    for sub in OUT_DIRS: os.makedirs(os.path.join(workdir, sub), exist_ok=True)
    return workdir

def missing_inputs(script, workdir):
    res = os.path.join(workdir, 'python', 'results')
    return [f for f in NEEDS_RESULTS.get(script, []) if not os.path.exists(os.path.join(res, f))]

def copy_shipped_results(workdir):
    """Copies the result files of the repository into <workdir>/python/results (existing files are kept)."""
    src = shipped_results_dir()
    if src is None: return 0
    dst = os.path.join(workdir, 'python', 'results'); n = 0
    for fn in os.listdir(src):
        s = os.path.join(src, fn)
        if os.path.isfile(s) and not os.path.exists(os.path.join(dst, fn)): shutil.copy2(s, dst); n += 1
    return n

def run_script(script, args, workdir):
    """Runs one script in this process, in <workdir>/python, as if called with `python <script> <args>`."""
    if not script.endswith('.py'): script += '.py'
    path = os.path.join(scripts_dir(), script)
    if not os.path.exists(path) or script in HELPERS:
        raise SystemExit(f'Unknown script: {script}. See the list with: branching-efficacy list')
    workdir = prepare_workdir(workdir); miss = missing_inputs(script, workdir)
    if miss:
        raise SystemExit(f'{script} needs result files that are not in {os.path.join(workdir, "python", "results")}: {", ".join(miss)}.\n'
                         'Produce them first (branching-efficacy reproduce --stage results) or copy the published result files there.')
    os.chdir(os.path.join(workdir, 'python'))
    d = scripts_dir()
    for p in (d, os.getcwd()):
        if p not in sys.path: sys.path.insert(0, p)
    sys.argv = [path] + list(args)
    import logging; logging.getLogger('fontTools').setLevel(logging.ERROR)     # harmless font-timestamp warnings when embedding cmr10 in PDFs
    try:
        runpy.run_path(path, run_name='__main__')
    except ModuleNotFoundError as e:
        if script in SOURCE_ONLY:
            raise SystemExit(f'{script} needs the optional package {SOURCE_ONLY[script]} (pip install {SOURCE_ONLY[script]}); '
                             'it is run from the Python source, not from the executables.')
        raise
