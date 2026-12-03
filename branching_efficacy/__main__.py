"""python -m branching_efficacy [COMMAND ...]   (no command: the design calculator)"""
import multiprocessing, sys

def main(default='gui'):
    multiprocessing.freeze_support()          # worker processes of the Monte Carlo runs, frozen executables
    from .cli import main as cli_main
    sys.exit(cli_main(default=default))

def main_cli():
    main(default='help')

if __name__ == '__main__':
    main()
