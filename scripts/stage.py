"""List and run numbered stages from the project root or scripts directory."""
import argparse
from pathlib import Path
import runpy
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parent


def stages():
    paths = sorted((SCRIPTS / 'stages').glob('*/[0-9]*.py'), key=lambda p: p.name)
    # Allow unmigrated stages to run while each phase moves into its own folder.
    paths.extend(SCRIPTS.glob('[0-9]*.py'))
    registry = {p.name.split('_', 1)[0]: p for p in paths}
    if len(registry) != len(paths):
        raise ValueError('Duplicate stage number under scripts/stages')
    for p in sorted((SCRIPTS / 'graph').glob('[0-9]*.py')):
        key = 'graph/' + p.name.split('_', 1)[0]
        if key in registry:
            raise ValueError(f'Duplicate stage: {key}')
        registry[key] = p
    return registry


def run_pipeline(steps):
    registry = stages()
    for step in steps:
        print(f'=== Running {registry[step].name} ===', flush=True)
        subprocess.run([sys.executable, str(SCRIPTS / 'stage.py'), step],
                       cwd=SCRIPTS, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', nargs='?', help='e.g. 02b, 13, graph/05 or 29')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    registry = stages()
    if opts.stage is None:
        for key, path in registry.items():
            print(f'{key:10} {path.relative_to(SCRIPTS)}')
    elif opts.stage not in registry:
        parser.error('Unknown stage. Run without arguments to list stages.')
    else:
        path = registry[opts.stage]
        sys.argv = [str(path), *opts.args]
        runpy.run_path(str(path), run_name='__main__')
