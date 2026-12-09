"""Command-line interface.

  branching-efficacy                      opens the design calculator (GUI)
  branching-efficacy evaluate ...         Efficacy and the other outputs of one design
  branching-efficacy list                 the reproduction scripts of the paper
  branching-efficacy run SCRIPT [ARGS]    runs one of them in the work folder
  branching-efficacy reproduce            runs them in order (results, verification, statistics, figures)
  branching-efficacy cite | license | version"""
import argparse, json, os, subprocess, sys, time
from . import __version__, APP_NAME, PAPER
from . import scripts as S

UNITS = dict(R='m', V='m^3', t='m', Re='-', k='W/(m K)', kf='W/(m K)', cp='J/(kg K)', mu='Pa s', rho='kg/m^3')
HELP = dict(R='disk radius', V='channel (configuration) volume', t='disk thickness', Re='Reynolds number in the initial channels',
            k='conductivity of the disk', kf='conductivity of the fluid', cp='specific heat of the fluid', mu='viscosity of the fluid',
            rho='density of the fluid')
DEFAULT_WORKDIR = 'branching-efficacy-output'

# ---------------------------------------------------------------- one design
REPORT = [('eff', 'Branching Efficacy (zeta~)', '.4f'), ('gain', 'thermal gain Theta/Theta_ref', '.4f'), ('Wt', 'pumping-power ratio W~', '.4f'),
          ('Tm', 'thermal resistance T~m', '.6g'), ('Tm_ref', 'thermal resistance T~m,ref', '.6g'), ('W', 'pumping power W [W]', '.6g'),
          ('W_ref', 'pumping power W_ref [W]', '.6g'), ('Sv', 'Svelteness Sv', '.4f'), ('Svt', 'relative Svelteness Sv~', '.4f'),
          ('d0', 'initial channel diameter d0 [m]', '.6g'), ('mdot', 'mass flow rate [kg/s]', '.6g'), ('M', 'heat-capacity rate M = mdot cp/(k t)', '.6g'),
          ('A0', 'packing A0/(pi R^2)', '.4f'),
          ('feasible_txt', 'feasible (d <= s, L >= d)', 's'), ('d_over_s', 'largest d/s (overlap if > 1)', '.3f'),
          ('aspect_min', 'shortest channel L/d (>= 1)', '.3f'), ('thin', 'thin disk 4(t/s)^2 at the rim', '.3g'), ('r_hot', 'hot spot r/R', '.3f'), ('level_hot', 'hot spot level', 'd')]

def evaluate_design(b, p, n0, P, nu='developing', friction='developing'):
    """Outputs of one design and of its unbranched reference (same n0 and constraints), as plain floats."""
    from mbrsfs.metrics import evaluate
    if b not in (2, 3): raise ValueError('b must be 2 or 3')
    if not 0 <= p <= 10: raise ValueError('p must be between 0 and 10')
    if not 2 <= n0 <= 1000: raise ValueError('n0 must be between 2 and 1000')
    for k, v in P.items():
        if not v > 0: raise ValueError(f'{k} must be positive')
    ref = evaluate(b, 0, n0, P, nu=nu, friction=friction)
    o = ref if p == 0 else evaluate(b, p, n0, P, nu=nu, friction=friction, ref=ref)
    out = {k: (bool(v) if k in ('resolved', 'feasible') else float(v)) for k, v in o.items() if k not in ('b', 'p', 'n0', 'infeasible_why')}
    out.update(b=b, p=p, n0=n0, level_hot=int(o['level_hot']), gain=float(o['eff']*o['Wt']), Tm_ref=float(ref['Tm']), W_ref=float(ref['W']),
               inputs=dict(P), nu=nu, friction=friction, infeasible_why=list(o['infeasible_why']), feasible_ref=bool(ref['feasible']))
    out['feasible_txt'] = 'yes' if out['feasible'] else 'NO'
    notes = []
    if not out['feasible']: notes.append('this tree cannot be built: ' + '; '.join(out['infeasible_why']))
    if p > 0 and not ref['feasible']: notes.append('the unbranched reference (p = 0, same n0) cannot be built: ' + '; '.join(ref['infeasible_why']) + '; Efficacy compares with a design that does not exist')
    if out['A0'] > 0.1: notes.append('the initial channels cover more than 10 % of the disk (A0/(pi R^2) > 0.1, the packing criterion of the paper): the line-channel model is outside its range')
    if not out['resolved']: notes.append('the hot spot lies in levels beyond the meshed ones; it is estimated with the strip closure (see verify_model.py, item 5)')
    out['notes'] = notes
    return out

def format_report(o):
    L = [f"b = {o['b']}, p = {o['p']}, n0 = {o['n0']}   (Nu: {o['nu']}, friction: {o['friction']})"]
    L += [f'  {lab:38s} {format(o[k], f)}' for k, lab, f in REPORT]
    L += [f'  note: {n}' for n in o['notes']]
    return '\n'.join(L)

def cmd_evaluate(a):
    from mbrsfs import BASE
    P = {k: float(getattr(a, k)) for k in BASE}
    o = evaluate_design(a.b, a.p, a.n0, P, nu=a.nu, friction=a.friction)
    print(json.dumps(o, indent=2) if a.json else format_report(o))

# ---------------------------------------------------------------- reproduction
def _self_cmd():
    """Command that starts this program again (frozen executable or `python -m branching_efficacy`)."""
    if S.frozen():
        exe = sys.executable
        if sys.platform == 'win32':                          # the GUI build has no console: use the console build next to it
            cli = os.path.join(os.path.dirname(exe), 'branching-efficacy-cli.exe')
            if os.path.exists(cli): exe = cli
        return [exe]
    return [sys.executable, '-m', 'branching_efficacy']

STAGES = {
    'results': [[('run_deterministic.py', '2'), ('run_deterministic.py', '3')],
                [('run_thickness.py', 'paper'), ('run_thickness.py', 'dense')],
                [('run_mc.py', '1e3', '1003', '{w}')], [('run_mc.py', '1e4', '1004', '{w}')], [('run_mc.py', '1e5', '1005', '{w}')],
                [('alt_constraints.py',)]],
    'verify': [[('verify_model.py',)], [('rectduct.py',)], [('verify_reddy2008.py',)], [('verify_mesh_independence.py',)], [('worked_example.py',)]],
    'stats': [[('stats_deterministic.py',)], [('stats_thickness.py',)], [('stats_mc.py',)], [('stats_compare.py',)], [('stats_feasibility.py',)]],
    'figures': [[('make_figures_det.py',)], [('make_figures_thickness.py',)], [('make_figures_mc.py',)], [('make_figures_numerical.py',)],
                [('make_figure_validation.py',)], [('make_figure_filter.py',)], [('make_figure_channel_picture.py',)], [('make_figure_operating.py',)]],
}
ORDER = ['results', 'verify', 'stats', 'figures']

def cmd_reproduce(a):
    workdir = S.prepare_workdir(a.workdir); stages = ORDER if a.stage == 'all' else [a.stage]
    if a.use_shipped_results:
        n = S.copy_shipped_results(workdir); print(f'{n} result files of the repository copied to {workdir}/python/results')
        stages = [s for s in stages if s != 'results']
    logs = os.path.join(workdir, 'python', 'logs'); t0 = time.time(); failed = []
    print(f'{APP_NAME} {__version__}: reproducing [{", ".join(stages)}] in {workdir}')
    if 'results' in stages: print('  the result stage takes about 1.5 h on two cores (most of it the Monte Carlo sample of 1e5 designs)')
    for st in stages:
        for group in STAGES[st]:
            procs = []
            for job in group:
                job = [x.format(w=a.workers) for x in job]; tag = '_'.join(x.replace('.py', '') for x in job)
                miss = S.missing_inputs(job[0], workdir)
                if miss:
                    failed.append(' '.join(job)); print(f'  SKIPPED {" ".join(job)}: needs {", ".join(miss)} (run the results stage first)'); continue
                log = open(os.path.join(logs, tag + '.log'), 'w')
                print(f'  [{time.time()-t0:7.0f} s] {st}: {" ".join(job)}  (log: python/logs/{tag}.log)', flush=True)
                procs.append((job, log, subprocess.Popen(_self_cmd() + ['run', '--workdir', workdir] + job, stdout=log, stderr=subprocess.STDOUT)))
            for job, log, pr in procs:
                rc = pr.wait(); log.close()
                if rc: failed.append(' '.join(job)); print(f'  FAILED ({rc}): {" ".join(job)}', flush=True)
    print(f'finished in {time.time()-t0:.0f} s; outputs in {workdir}' + (f'; failed: {failed}' if failed else ''))
    return 1 if failed else 0

def cmd_run(a):
    S.run_script(a.script, a.args, a.workdir)

def cmd_list(a):
    for fn, doc in S.available():
        tag = ' [Python source only]' if fn in S.SOURCE_ONLY else ''
        print(f'{fn:32s} {doc}{tag}')

# ---------------------------------------------------------------- misc
def _read_bundled(name):
    for p in (os.path.join(S.bundle_dir(), name),):
        if os.path.exists(p): return open(p, encoding='utf-8').read()
    return f'{name} not found.'

def cmd_cite(a):
    print(f'If you use this software, please cite:\n  {PAPER}\n\nCitation metadata (CITATION.cff):\n'); print(_read_bundled('CITATION.cff'))

def cmd_license(a):
    print(_read_bundled('LICENSE'))

def cmd_gui(a):
    from .gui import main
    main()

def parser():
    from mbrsfs import BASE
    ap = argparse.ArgumentParser(prog='branching-efficacy', description=f'{APP_NAME} {__version__}: model of multi-branching radial '
                                 'flow structures (geometry, developing-flow hydraulics, conjugate thermal model, Branching Efficacy). '
                                 'Without a command the design calculator opens.', formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--version', action='version', version=f'{APP_NAME} {__version__}')
    sub = ap.add_subparsers(dest='cmd', metavar='COMMAND')
    sub.add_parser('gui', help='open the design calculator').set_defaults(fn=cmd_gui)
    e = sub.add_parser('evaluate', help='Efficacy and the other outputs of one design',
                       description='One design (b, p, n0) and its unbranched reference (p = 0, same n0 and constraints). Defaults: the baseline '
                                   'of the paper (water and a silicon disk at 300 K).')
    e.add_argument('--b', type=int, default=2, choices=(2, 3), help='branching number (default 2)')
    e.add_argument('--p', type=int, default=3, help='branching levels, 0-10 (default 3)')
    e.add_argument('--n0', type=int, default=4, help='initial channels (default 4, the worked example)')
    for k, v in BASE.items(): e.add_argument(f'--{k}', type=float, default=v, help=f'{HELP[k]} [{UNITS[k]}] (default {v:g})')
    e.add_argument('--nu', default='developing', help="Nusselt number: 'developing' (default), 'fd' (4.364) or a number")
    e.add_argument('--friction', default='developing', choices=('developing', 'hp'), help="friction: 'developing' (default) or Hagen-Poiseuille 'hp'")
    e.add_argument('--json', action='store_true', help='print JSON')
    e.set_defaults(fn=cmd_evaluate)
    sub.add_parser('list', help='list the reproduction scripts').set_defaults(fn=cmd_list)
    r = sub.add_parser('run', help='run one reproduction script in the work folder')
    r.add_argument('--workdir', default=DEFAULT_WORKDIR, help=f'work folder (default ./{DEFAULT_WORKDIR}); scripts run in WORKDIR/python')
    r.add_argument('script'); r.add_argument('args', nargs=argparse.REMAINDER, help='arguments of the script')
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser('reproduce', help='run the reproduction scripts in order')
    p.add_argument('--workdir', default=DEFAULT_WORKDIR, help=f'work folder (default ./{DEFAULT_WORKDIR})')
    p.add_argument('--stage', default='all', choices=ORDER + ['all'], help='results (about 1.5 h), verify, stats, figures, or all (default)')
    p.add_argument('--workers', type=int, default=2, help='processes for the Monte Carlo sample (default 2)')
    p.add_argument('--use-shipped-results', action='store_true', help='source checkout only: start from the result files of the repository '
                   'instead of recomputing them')
    p.set_defaults(fn=cmd_reproduce)
    sub.add_parser('cite', help='how to cite').set_defaults(fn=cmd_cite)
    sub.add_parser('license', help='print the license').set_defaults(fn=cmd_license)
    return ap

def main(argv=None, default='gui'):
    argv = [x for x in (sys.argv[1:] if argv is None else argv) if not x.startswith('-psn_')]     # macOS Finder adds -psn_*
    ap = parser()
    if not argv:
        if default == 'gui': return cmd_gui(None)
        ap.print_help(); return 0
    a = ap.parse_args(argv)
    try:
        return a.fn(a) or 0
    except ValueError as err:
        ap.error(str(err))
