# Stage 1 GAT-GRU diagnostics

These two commands reproduce the original development diagnostics. Model selection, training and evaluation remain in [the Stage 1 pipeline](../../scripts/stages/graph_modeling/29_gat_gru_experiment.py). See the [protocol](../../docs/protocol_gat_gru.md) and [reported results](../../docs/technical_report_gat_gru.md).

From the repository root, use the environment with the project dependencies installed. Both commands require the multi-horizon development arrays built by `python scripts/stage.py 28`.

- `python experiments/stage1_gat_gru/advection_signal.py` prints fold 3 training correlations and incremental R². This preserves the original shuffled edge-weight control. [Experiment 01](../01_weather_grid/README.md) separately randomizes wind fields while holding observation masks fixed.
- `python experiments/stage1_gat_gru/edge_sensitivity.py` prints fold 3 validation RMSE after changing edge inputs. Requires the selected wind configuration and five trained `model.pt` files under `results/gat_gru/`.
