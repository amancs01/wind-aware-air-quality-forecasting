import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocessing.feature_engineer import FeatureEngineer

if __name__ == "__main__":

    engineer = FeatureEngineer()

    engineer.run()
