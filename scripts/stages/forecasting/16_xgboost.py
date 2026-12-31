import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.xgboost_model import XGBoostModel


if __name__ == "__main__":

    model = XGBoostModel()

    model.run()
