"""Entry point of the console executable (Windows): without arguments it prints the help."""
import multiprocessing
if __name__ == '__main__':
    multiprocessing.freeze_support()
    from branching_efficacy.__main__ import main
    main(default='help')
