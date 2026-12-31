"""GAT-GRU experiments: select | seeds | evaluate (development only).

Examples (run from scripts/):
    python stage.py 29 select --mode wind_dynamic
    python stage.py 29 seeds  --mode wind_dynamic
    python stage.py 29 evaluate
"""

import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gnn.experiment import main


if __name__ == "__main__":
    main()
