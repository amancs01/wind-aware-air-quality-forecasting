import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocessing.splitter import DatasetSplitter


if __name__ == "__main__":

    splitter = DatasetSplitter()

    splitter.run()
