import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocessing.analyzer import MergedDataAnalyzer

if __name__ == "__main__":

    analyzer = MergedDataAnalyzer()

    analyzer.run()
