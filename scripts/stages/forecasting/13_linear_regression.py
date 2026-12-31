import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.linear_regression import LinearRegressionModel

if __name__ == "__main__":

    model = LinearRegressionModel()

    model.run()
