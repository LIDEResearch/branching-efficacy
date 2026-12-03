# PyInstaller spec: Windows folder with BranchingEfficacy.exe (GUI) and branching-efficacy-cli.exe (console);
# macOS BranchingEfficacy.app (its binary also takes the command-line arguments).
# Build from the repository root:  pyinstaller --noconfirm packaging/branching_efficacy.spec
import ast, glob, os, sys
ROOT = os.path.abspath(os.path.join(SPECPATH, '..'))
sys.path.insert(0, ROOT)
from mbrsfs import __version__

# The reproduction scripts are shipped as data and run with runpy; their imports are found here so that they are bundled.
SCRIPTS = sorted(glob.glob(os.path.join(ROOT, '*.py')))
LOCAL = {os.path.splitext(os.path.basename(s))[0] for s in SCRIPTS} | {'mbrsfs', 'branching_efficacy'}
OPTIONAL = {'gplearn', 'sklearn'}                    # fit_correlation*.py: Python source only
hidden = set()
for s in SCRIPTS:
    for node in ast.walk(ast.parse(open(s, encoding='utf-8').read())):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else ([node.module] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else [])
        for n in names:
            if n.split('.')[0] not in LOCAL | OPTIONAL: hidden.add(n)
hidden |= {'mbrsfs.montecarlo', 'matplotlib.backends.backend_pdf', 'matplotlib.backends.backend_agg', 'matplotlib.backends.backend_tkagg',
           'matplotlib.backends.backend_svg'}

datas = [(s, 'scripts') for s in SCRIPTS]
datas += [(os.path.join(ROOT, f), '.') for f in ('LICENSE', 'CITATION.cff', 'README.md')]
datas += [(os.path.join(ROOT, 'TechnicalAnnex', 'TechnicalAnnex.pdf'), 'docs')]
EXCLUDES = ['gplearn', 'sklearn', 'IPython', 'jupyter', 'notebook', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'pytest']

def analysis(entry):
    return Analysis([os.path.join(SPECPATH, entry)], pathex=[ROOT], datas=datas, hiddenimports=sorted(hidden), excludes=EXCLUDES, noarchive=False)

a_gui = analysis('entry_gui.py')
pyz_gui = PYZ(a_gui.pure)
exe_gui = EXE(pyz_gui, a_gui.scripts, [], exclude_binaries=True, name='BranchingEfficacy', console=False, upx=False,
              argv_emulation=False, icon=None)
if sys.platform == 'win32':
    a_cli = analysis('entry_cli.py')
    pyz_cli = PYZ(a_cli.pure)
    exe_cli = EXE(pyz_cli, a_cli.scripts, [], exclude_binaries=True, name='branching-efficacy-cli', console=True, upx=False)
    coll = COLLECT(exe_gui, a_gui.binaries, a_gui.datas, exe_cli, a_cli.binaries, a_cli.datas, name='BranchingEfficacy', upx=False)
else:
    coll = COLLECT(exe_gui, a_gui.binaries, a_gui.datas, name='BranchingEfficacy', upx=False)
    if sys.platform == 'darwin':
        app = BUNDLE(coll, name='BranchingEfficacy.app', icon=None, bundle_identifier='io.github.lideresearch.branchingefficacy',
                     version=__version__, info_plist={'CFBundleName': 'Branching Efficacy', 'CFBundleDisplayName': 'Branching Efficacy',
                                                      'CFBundleShortVersionString': __version__, 'NSHighResolutionCapable': True,
                                                      'LSMinimumSystemVersion': '11.0'})
