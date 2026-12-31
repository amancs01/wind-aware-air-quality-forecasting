import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from validation.wind_component_validator import WindComponentValidator


if __name__ == "__main__":

    validator = WindComponentValidator()

    validator.run()
