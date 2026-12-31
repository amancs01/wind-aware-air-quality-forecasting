"""Rebuild the GAT-GRU dataset using existing station metadata and weather.

The data phase downloads hourly PM2.5. The graph phase uses local inputs only.
"""
import argparse

from stage import run_pipeline

DATA_STEPS = ['02b', '02c', '02d', '04', '05', '07', '07b', '07c', '08',
              '07d', '09', '10', '11']
GRAPH_STEPS = ['graph/01', 'graph/02', 'graph/03', 'graph/04', 'graph/05',
               'graph/06', 'graph/07', '25', '26', '28']

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['all', 'data', 'graph'], nargs='?', default='all')
    phase = parser.parse_args().phase
    if phase in ('all', 'data'):
        run_pipeline(DATA_STEPS)
    if phase in ('all', 'graph'):
        run_pipeline(GRAPH_STEPS)
