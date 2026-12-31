"""Build the multi-horizon Policy-B development dataset (T1 excluded)."""

import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gnn.dataset_builder import main


if __name__ == "__main__":
    main()
