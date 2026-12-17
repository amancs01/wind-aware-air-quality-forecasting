"""GAT-GRU experiments: select | seeds | evaluate (development only).

Examples (run from scripts/):
    python 29_gat_gru_experiment.py select --mode wind_dynamic
    python 29_gat_gru_experiment.py seeds  --mode wind_dynamic
    python 29_gat_gru_experiment.py evaluate
"""

from gnn.experiment import main


if __name__ == "__main__":
    main()
