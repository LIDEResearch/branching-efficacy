"""Entry point of the GUI executable: without arguments the design calculator, with arguments the command line."""
import multiprocessing
if __name__ == '__main__':
    multiprocessing.freeze_support()
    import os, sys
    if sys.platform == 'win32' and sys.stdout is None:          # windowed build: no console streams
        sys.stdout = sys.stderr = open(os.devnull, 'w')
    from branching_efficacy.__main__ import main
    main(default='gui')
