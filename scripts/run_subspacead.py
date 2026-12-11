"""Dispatch to the preserved SubspaceAD-S or multi-shot G study runner.

The numerical study implementations remain unchanged in the two private modules.
"""
import argparse
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--backbone', choices=['small', 'giant'], default='giant')
    args, rest = parser.parse_known_args()
    if args.backbone == 'small':
        target = '_run_subspacead_one_shot.py'
        rest = ['--backbone', 'small', *rest]
    else:
        target = '_run_subspacead_g_few_shot.py'
    path = Path(__file__).with_name(target)
    if '--help' in rest or '-h' in rest:
        print('Backbone selector: --backbone {small,giant}; default giant. Small supports the measured 1-shot setting.')
    sys.argv = [str(path), *rest]
    runpy.run_path(str(path), run_name='__main__')


if __name__ == '__main__':
    main()
