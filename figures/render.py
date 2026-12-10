"""Redraw figures from released panel data, with explicit paths."""
from pathlib import Path
import argparse
import os
import runpy

def main():
    here = Path(__file__).resolve().parent
    root = here.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=root / 'data/figure_source')
    parser.add_argument('--out', type=Path, default=root / 'results/figures')
    parser.add_argument('--which', choices=['main', 'supplementary', 'all'], default='all')
    args = parser.parse_args()
    data, out = args.data_dir.resolve(), args.out.resolve()
    if not data.is_dir():
        parser.error('Figure source directory not found.')
    if out == data or out.is_relative_to(data):
        parser.error('Output must be outside the immutable source-data directory.')
    os.environ['MEASUREMENT_AUDIT_FIGURE_DATA'] = str(data)
    os.environ['MEASUREMENT_AUDIT_FIGURE_OUT'] = str(out)
    os.environ.setdefault('MPLBACKEND', 'Agg')
    if args.which in ['main', 'all']:
        runpy.run_path(str(here / 'draw_main_figures.py'), run_name='__main__')
    if args.which in ['supplementary', 'all']:
        runpy.run_path(str(here / 'draw_supp_figures.py'), run_name='__main__')

if __name__ == '__main__':
    main()
