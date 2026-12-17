# Protocol: Wind-Dynamic GAT-GRU for Multi-Horizon PM2.5 Forecasting

Branch `feature/wind-dynamic-gat-gru`, based on `main` at `be2352e`.
This document records the protocol fixed before training.

## 1. Purpose and hypotheses
The primary model is a wind-dynamic GAT-GRU that forecasts PM2.5 at h = 6 h. The secondary horizons are 1, 12 and 24 h.

- **H1, graph learning.** The static-distance GAT-GRU beats the matched-backbone GRU, which has no graph.
- **H2, dynamic wind.** The wind-dynamic GAT-GRU beats the static-distance GAT-GRU.
- **Context.** The models are also compared with Persistence and Diurnal persistence. RF and XGB on the same masks are planned but not yet run.

## 2. Data
- **Data cutoff (`config.DATA_CUTOFF_LOCAL`): 2026-07-11 23:00, Asia/Kathmandu time.** It is enforced in four places:
  - the OpenAQ request cap (`api.fetch_all_hourly_measurements`)
  - the weather download cap (`01_download_weather.py`)
  - the canonical-AQ truncation (`hourly_air_quality_preparer.py`)
  - the merge truncation (`merger.py`)
- The raw local weather files run to 07-17/07-19. Those rows are never read past the cutoff.
- **Station registry.** The existing `data/metadata/stations_metadata.csv` is used (56 sensors, SHA-256 `92d0ff02…a7c`). Station discovery (stage 00) is not re-run.
- **Nodes.**
  - The Policy-B cohort has 41 context nodes.
  - 39 of these are supervised. The other two, Dhathutole and Phora, have zero h=1 training targets and act as context only.
  - The supervised set is recomputed and checked against the documented set.
- **Input features (11 per node and hour).**
  - PM2.5
  - Hour and month as sin/cos pairs
  - Temperature, humidity, pressure and dew point
  - The u and v wind components
- **Observed indicators.** Each feature has an indicator (11 in total), giving 22 inputs.
- **Quality rules for PM2.5 (`gnn/quality_rules.py`).** These are causal and data-independent: nothing is fitted, and a flag at time t uses only data at or before t.
  - A value is flagged if it is outside [0, 1000] µg/m³.
  - A value is flagged if it ends a run of at least 6 identical consecutive hourly readings.
  - Flagged values are set to missing.
- **Limitation.** Open-Meteo provides only 6 distinct wind series across the 54 station locations.

## 3. Time protocol
- **Development era.** This is Policy-B train plus validation: 2025-11-26 15:00 to 2026-06-07 19:00 (4,637 h).
- **T1 test.** The Policy-B test period (2026-06-07 20:00 → 2026-07-11 22:00) is physically excluded from the model-ready arrays.
- **T2 test.** The post-cutoff period is never downloaded.
- **Split specifications (expanding window).** Each validation block is 818 h long.

  | Spec | Train | Validation | Note |
  |---|---|---|---|
  | `fold_1` | first 2,183 h | next 818 h | |
  | `fold_2` | first 3,001 h | next 818 h | |
  | `fold_3` | first 3,819 h | 818 h | Exactly the frozen Policy-B train/validation split |

- **Model selection.** Configurations are compared on the mean 6 h validation RMSE over the three folds.
- **Final seeded models.** These are trained on `fold_3`.

## 4. Targets and masks
- **Residual target.** r_h(t) = pm(t+h) − pm(t) for h ∈ {1, 6, 12, 24}. The absolute forecast is reconstructed as ŷ = pm(t) + r̂_h.
- **Label convention.** A label is stored at the window's end index and refers to t + h hours.
- **Window.** The 24 input hours t−23 … t must all lie in one split.
- **When a (node, h) pair is a target.** All of the following must hold:
  - the node is supervised;
  - the node has complete inputs for all 24 hours;
  - pm(t) and pm(t+h) are both observed (after the quality rules);
  - t+h is in the same split as the window.
- **Window acceptance.** A window is kept if it has at least one target at any horizon. Each horizon is scored on its own mask.

## 5. Preprocessing
- **Input scaler.** A nan-aware StandardScaler is fitted on the unique training timestamps of each split specification, pooled across nodes.
  - This departs from the proposal's Min-Max scaling. Standardising is robust to the heavy right tail of PM2.5 and keeps context-only nodes on a comparable scale.
- **Target scalers.** There is one per horizon, fitted on the training targets.
- **Missing values.** After scaling, missing values are set to 0 and the observed flag is set to 0.

## 6. Graphs
- **Edges.** There are 204 directed candidate edges: the K=5 nearest-neighbour edges among the 41 context nodes. In-degree is checked so that no node is isolated.
- **Self-loops.** Each node has a self-loop with attribute 1.0.
- **Edge use per hour.** An edge is used at hour t only if both its endpoints have valid inputs at t.
- **Wind-dynamic edge attribute (stage 05).** Computed from the source station's wind at hour t:

  w_ij(t) = max(0, cos δ)·[δ < 90°] · v/(v + 5 km/h) · exp(−d_ij/λ)

  - δ is the angle between the wind's transport direction and the bearing from i to j.
  - The weight is 0 for calm or missing wind.
  - Only wind at or before t enters a window.
- **Static-distance edge attribute.** exp(−d_ij/λ), with λ = 1.93 km (the median candidate distance, the same value as in stage 05).

## 7. Models (`gnn/model.py`)
All variants share this backbone:

1. A Linear(22→d) input projection.
2. A spatial block applied at each hour, with weights shared across hours:
   - h ← LayerNorm(h + Dropout(ELU(GATv2(h, edges_t, attr_t))))
   - GATv2 has 4 heads and includes an edge-attribute term.
   - It is implemented densely in PyTorch (41 nodes), with no compiled graph library.
   - It was verified against a reference softmax over each node's incoming edges (max difference 1e-7).
3. A GRU(d → hidden) per node over the 24 hours, with shared weights.
4. A Linear(hidden → 4) output layer, one output per horizon.

The three variants differ only in the spatial block:

| Variant | Spatial block |
|---|---|
| `wind_dynamic` (primary) | w_ij(t) as the edge attribute |
| `static_distance` | exp(−d/λ) as the edge attribute |
| `no_graph` (matched GRU) | The GAT branch is removed; everything else is identical |

## 8. Training and selection
- **Loss.** Masked MSE on scaled residuals. Each horizon's loss is averaged over its targets, and the four horizons are weighted equally.
- **Optimisation.** Adam with weight decay 1e-5, gradient clipping at 1.0, batch size 32, at most 40 epochs.
- **Early stopping.** Patience is 6 epochs, judged on the 6 h validation RMSE of absolute PM2.5. The best weights are restored.
- **Hyper-parameter grid.** The same grid is used for every variant: d = hidden ∈ {32, 64}, learning rate ∈ {1e-3, 3e-4}, dropout 0.1, 4 heads. Each trial uses one seed.
- **Final runs.** Five seeds (0–4) with the selected configuration. Every source of randomness is seeded, including the DataLoader shuffle.

## 9. Evaluation (`gnn/metrics.py`)
- **Primary metric.** Pooled RMSE at 6 h on absolute PM2.5.
- **Secondary metrics.** MAE, bias, R², WAPE, median per-node RMSE, and skill against persistence.
- **References.** Persistence pm(t) and Diurnal persistence pm(t+h−24) are scored on exactly the same rows.
- **Paired comparisons.** A day-block bootstrap (2,000 resamples) of the RMSE difference, computed on the seed-ensemble predictions with identical keys.
- **Decision rule.** A hypothesis is supported only if the confidence interval excludes 0 on both T1 and T2, with Holm correction across H1 and H2.
- **Scope of the results so far.** All results are development-validation results. T1 and T2 have not been scored.

## 10. Provenance and freeze
- `results/gat_gru/` keeps the configuration, scalers, history, predictions and weights for every run.
- **T1 scoring.** A one-off scoring step is required after the freeze. It is not run during development.
- **T2.** T2 needs a post-freeze download that bypasses the cutoff. That download has to be a deliberate, logged team decision.
