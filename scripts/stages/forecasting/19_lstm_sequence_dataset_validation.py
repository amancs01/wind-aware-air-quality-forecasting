import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.lstm_sequence_dataset_validation import main


if __name__ == "__main__":

    main()
