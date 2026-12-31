"""Check stage discovery and imports without downloads or model training."""
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from run_gat_gru_pipeline import DATA_STEPS, GRAPH_STEPS
from run_pipeline import STEPS
from stage import stages


def test_pipeline_stages_resolve():
    registry = stages()
    for key in STEPS + DATA_STEPS + GRAPH_STEPS:
        assert registry[key].is_file()
    assert registry['05'] != registry['graph/05']


@pytest.mark.parametrize('key, option', [('01', '--with-grid'), ('02c', '--stations'),
                                         ('29', '--workers')])
def test_direct_and_launcher_help_from_unrelated_directory(tmp_path, key, option):
    outputs = []
    for command in ([stages()[key]], [SCRIPTS / 'stage.py', key]):
        result = subprocess.run([sys.executable, '-E', *command, '--help'], cwd=tmp_path,
                                capture_output=True, text=True, check=True)
        assert option in result.stdout
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1]
