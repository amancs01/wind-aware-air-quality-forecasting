"""Baseline pipeline. Remote data discovery and downloads are manual."""
from stage import run_pipeline

STEPS = ['02c', '02d', '03', '04', '05', '06', '07', '07b', '07c', '08',
         '07d', '09', '10', '11', '12', '13', '15', '16']

if __name__ == '__main__':
    run_pipeline(STEPS)
