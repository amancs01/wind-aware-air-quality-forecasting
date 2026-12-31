# Technical Report: Wind-Dynamic GAT-GRU for Multi-Horizon PM2.5 Forecasting (Kathmandu Valley)

**Branch:** `feature/wind-dynamic-gat-gru` (local only, not pushed), based on `main` at `be2352e`.
**Status (2026-12-14):** All results are **development-validation** results. The T1 and T2 test periods have **not** been loaded or scored. The protocol is in `docs/protocol_gat_gru.md`.

---

## 1. Objective
The goal is to forecast hourly PM2.5 at 39 supervised monitoring stations in the Kathmandu Valley.

- **Horizons.** h = 6 h is the primary horizon; 1, 12 and 24 h are secondary.
- **Input.** The previous 24 h of air-quality and weather data.
- **Model.** A graph neural network whose edges are weighted dynamically by the current wind (wind-dynamic GAT-GRU).
- **Target.** The model predicts the residual pm(t+h) − pm(t). Forecasts are rebuilt on the absolute µg/m³ scale.

## 2. Data pipeline and cutoff enforcement

| Item | Value |
|---|---|
| Data cutoff | 2026-07-11 23:00 Nepal time (17:15 UTC), enforced in the OpenAQ request, the weather download, canonical-AQ preparation and the merge |
| Station registry | 56 sensors (existing `stations_metadata.csv`, SHA-256 `92d0ff02…a7c`; discovery not re-run) |
| OpenAQ download (2026-12-14) | 56/56 stations, 114 station-year files, 0 failures, 304,520 raw rows, last timestamp 2026-07-11 17:15 UTC |
| Canonical hourly AQ | 232,819 rows, 0 duplicates, 0 off-hour timestamps |
| Merged dataset | 56 datasets, max timestamp 2026-07-11 23:00, 208,982 valid PM2.5 values |
| Model-usable datasets | 51; split rows 141,120 / 30,247 / 30,270 (identical to the August 2026 dataset) |
| Policy-B cohort | 41 context nodes, 39 supervised; 5,456 era hours |

The canonical layer has 232,819 rows here against 251,964 in August. **The difference comes entirely from rows after the cutoff.** All later counts (missing PM, merged and split rows) match August exactly.

## 3. Graph

| Property | Value |
|---|---|
| Nodes / supervised | 41 / 39 (Dhathutole and Phora are context only, with 0 training targets) |
| Directed candidate edges | 204 (102 undirected pairs, K = 5 nearest neighbours), plus 41 self-loops |
| In-degree min / median / max | 3 / 5 / 7; **0 isolated nodes**; 1 weakly and 1 strongly connected component |
| Edge length min / median / max | 0.30 / 2.19 / 5.01 km; λ = 1.93 km |
| Edge-hours with both endpoints valid | 33.6 % |
| Valid edges active under wind | 48.3 % (mean active weight 0.106) |
| Valid node-hours with no active incoming wind edge | 19.7 % |

**Wind edge weight:** w_ij(t) = max(0, cos δ)·[δ < 90°] · v/(v+5) · exp(−d/λ). It uses only the wind at the source node at time t.

**Static edge weight:** exp(−d/λ).

Figures: `results/gat_gru/figures/graph_map.png`, `graph_degree_and_weights.png` and `graph_active_edges_by_hour.png`.

## 4. Dataset (multi-horizon, development era only)
The development era runs from **2025-11-26 15:00 to 2026-06-07 19:00** (4,637 h). The T1 test period (from 2026-06-07 20:00) is physically left out of the arrays.

**Quality rules.** Two causal rules are applied: values outside [0, 1000] are flagged (0 flags), and runs of 6 or more identical values are flagged (3 flags).

**Validation checks.** The builder runs 28 automated checks, and all pass. They cover:
- the cutoff and the exclusion of T1
- the node and edge counts
- label alignment
- windows never crossing a split
- the supervised set

The folds use an expanding window:

| Spec | Validation period | Train windows | Val windows | Val targets h6 |
|---|---|---|---|---|
| fold_1 | 2026-02-25 → 03-31 | 2,097 | 794 | 14,478 |
| fold_2 | 2026-03-31 → 05-04 | 2,915 | 758 | 10,526 |
| fold_3 (= Policy-B) | 2026-05-04 18:00 → 06-07 19:00 | 3,697 | 721 | 4,453 |

`tests/test_gat_gru.py` contains 14 tests, and all pass. They cover:
- causal quality rules
- no split crossing
- exact labels
- scalers fitted on training data only
- no future leakage in any mode
- variants sharing the backbone
- invalid edges carrying no message
- seed reproducibility
- cutoff and T1 exclusion

## 5. Model
1. **Input projection.** Linear(22 → 64), applied to 11 features plus 11 observed flags.
2. **Spatial block** (shared over the 24 hours): LayerNorm(h + Dropout(ELU(GATv2))).
   - GATv2 has 4 heads and takes the edge attribute (the wind weight) into its attention score.
   - Self-loops are included, and invalid edges are masked out.
3. **Temporal block.** A GRU(64) per node.
4. **Output.** Linear(64 → 4), one residual output per horizon.

The selected model has 39,364 parameters.

**Loss.** Masked MSE on scaled residuals, with equal weight on each horizon.

**Training settings.**
- Adam, lr 3e-4, weight decay 1e-5, gradient clipping 1.0, batch 32.
- At most 40 epochs, with early stopping (patience 6) on 6 h validation RMSE.

## 6. Hyper-parameter selection (development folds only, seed 0)

| Configuration | Mean val RMSE @6 h over 3 folds | Std | Mean best epoch |
|---|---|---|---|
| **d64, lr 3e-4 (selected)** | **18.62** | 7.31 | 12.0 |
| d64, lr 1e-3 | 18.89 | 6.87 | 5.3 |
| d32, lr 1e-3 | 19.48 | 7.74 | 7.3 |
| d32, lr 3e-4 | 20.14 | 8.07 | 10.0 |

Selected per fold: fold_1 18.92, fold_2 25.77, fold_3 11.17.

- The folds differ much more from each other than the configurations do. Fold_2 (spring, high PM) is about 2.3× harder than fold_3 (pre-monsoon).
- Wall time was 2 h 06 min (4 parallel workers, CPU).

Source: `results/gat_gru/selection/wind_dynamic_selection.csv`.

## 7. Results: wind-dynamic GAT-GRU, fold_3 validation (2026-05-04 → 06-07)

### 7.1 Five seeds (mean ± std across seeds)

| h | RMSE | MAE | R² | Skill vs persistence | n |
|---|---|---|---|---|---|
| 1 | 6.16 ± 0.24 | 4.23 ± 0.22 | 0.79 | 0.04 | 4,763 |
| **6** | **11.41 ± 0.44** | 8.44 ± 0.35 | 0.29 | **0.19** | 4,453 |
| 12 | 13.16 ± 1.56 | 10.37 ± 1.52 | 0.09 | 0.05 | 4,124 |
| 24 | 12.38 ± 0.38 | 9.23 ± 0.35 | 0.18 | 0.02 | 3,495 |

Per-seed 6 h RMSE: 11.17, 11.27, 11.81, 11.93, 10.90.

Seed 0 reproduced its selection-run value (11.169) exactly, which confirms that training is deterministic.

### 7.2 Seed ensemble (mean of 5 seeds) against references on identical rows

| h | GAT-GRU | Persistence | Diurnal persistence | Bias | Median node RMSE |
|---|---|---|---|---|---|
| 1 | **5.88** | 6.41 | 11.85 | +0.04 | 5.55 |
| **6** | **10.83** | 14.16 | 11.80 | −1.21 | 10.51 |
| 12 | 12.36 | 13.85 | **12.10** | −3.83 | 12.00 |
| 24 | **12.12** | 12.61 | 12.61 | −2.06 | 12.83 |

All values are in µg/m³. At h = 24, diurnal persistence and persistence are the same forecast by definition.

### 7.3 Paired day-block bootstrap of the RMSE difference
The difference is GAT-GRU minus the reference, so a negative value means the GAT-GRU is better. There are 2,000 resamples and 33–34 day-blocks.

| h | vs Persistence: Δ [95 % CI] | vs Diurnal persistence: Δ [95 % CI] |
|---|---|---|
| 1 | −0.53 [−0.84, −0.14] ✔ | −5.96 [−7.14, −4.52] ✔ |
| **6** | **−3.33 [−5.13, −0.82] ✔** | −0.97 [−2.52, +0.78] |
| 12 | −1.49 [−3.71, +0.24] | +0.26 [−1.30, +1.54] |
| 24 | −0.49 [−2.34, +1.18] | (same as persistence) |

**What these results show:**
- **At 6 h**, the wind-dynamic GAT-GRU cuts RMSE by 23.5 % against persistence, and the CI excludes 0. Against diurnal persistence it is better by 0.97 µg/m³, but the CI includes 0.
- **At 12 h and 24 h**, the model's gain over the simple references is small and not significant.
- **The 12 h horizon is the least stable across seeds** (std 1.56), and several seeds have a negative bias there of −4.6 to −8.5. This suggests that the equal-weight multi-horizon loss and early stopping at 6 h under-fit the 12 h head.
- **On high-PM targets** (observed > 55.5 µg/m³, n = 801, 6 h) the RMSE is 14.9 against 17.9 for persistence.
- **Coverage.** 36 of the 39 supervised nodes have 6 h validation targets (median 120 per node).

Figures:
- `loss_curves_wind_dynamic.png`
- `actual_vs_predicted_scatter.png`
- `actual_vs_predicted_timeseries_h6.png`

Tables are in `results/gat_gru/evaluation/`.

### 7.4 Ablations (H1 and H2)
The static-distance GAT-GRU and the matched no-graph GRU use the same grid, the same 3 folds and the same 5 seeds. **Stage 1 finished on 2026-12-15.** All three models were scored on identical validation rows; the bootstrap checks that the keys are identical.

**Selection.** The selected configurations were:
- static: d64, lr 3e-4, mean over folds 18.60
- no-graph: d64, lr 1e-3, mean 18.85
- wind: d64, lr 3e-4, mean 18.62

**6 h RMSE per seed (µg/m³):**

| Seed | Wind-dynamic | Static-distance | No-graph |
|---|---|---|---|
| 0 | 11.169 | 11.167 | 11.163 |
| 1 | 11.267 | 11.251 | 11.865 |
| 2 | 11.813 | 11.850 | 11.699 |
| 3 | 11.929 | 11.931 | 11.263 |
| 4 | 10.897 | 10.876 | 10.921 |
| **Mean ± std** | **11.415 ± 0.440** | **11.415 ± 0.457** | **11.382 ± 0.390** |

**Seed-ensemble RMSE (µg/m³):**

| h | Wind | Static | No-graph | Persistence |
|---|---|---|---|---|
| 1 | 5.884 | 5.914 | 5.952 | 6.413 |
| **6** | **10.830** | **10.873** | **10.872** | 14.161 |
| 12 | 12.364 | 12.029 | 11.861 | 13.852 |
| 24 | 12.123 | 12.164 | 12.153 | 12.611 |

**Paired day-block bootstrap of the ensemble RMSE difference (2,000 resamples; a negative value favours the first model):**

| Comparison | h | Δ | 95 % CI | p (bootstrap) | Holm p |
|---|---|---|---|---|---|
| **H1:** static vs no-graph | 6 | +0.002 | [−0.294, +0.349] | 0.96 | 1.00 |
| **H2:** wind vs static | 6 | −0.044 | [−0.289, +0.161] | 0.73 | 1.00 |
| wind vs no-graph | 6 | −0.042 | [−0.201, +0.180] | 0.64 | — |
| wind vs static | 1 | −0.031 | [−0.047, −0.019] | < 0.001 | — |
| wind vs no-graph | 12 | +0.504 | [−0.044, +0.916] | 0.07 | — |
| Every model vs persistence | 6 | −3.29 to −3.33 | all CIs exclude 0 | 0.01–0.02 | — |
| Every model vs diurnal persistence | 6 | −0.93 to −0.97 | all CIs include 0 | 0.28–0.34 | — |

**Interpretation (development validation only; the formal decision rule applies to T1/T2):**
- **H1 is not supported on validation.** Adding a static-distance graph does not change 6 h RMSE (Δ = +0.002).
- **H2 is not supported on validation.** Wind-dynamic edges do not improve on static edges at 6 h (Δ = −0.04, CI includes 0).
- **The 1 h wind-vs-static difference is statistically clear but practically negligible.** It is 0.03 µg/m³ (0.5 %) on a secondary horizon outside the decision rule.
- **The wind and static models behave almost identically, seed by seed.** They share initialisation and data order, and the trained GAT effectively ignores the edge attribute, as the sensitivity check below shows.
- **All three neural models beat persistence at 6 h by about 23 %.** None beats diurnal persistence significantly. The skill comes from temporal modelling of each node's own history, not from the graph.
- These results agree with the training-data analysis in `docs/stage2_wind_message_passing_design.md`: neighbours add R² 0.0009 at 6 h beyond a station's own history, and wind direction adds 0.0001, the same as time-shuffled wind.

**Static-distance tuning compared with wind-dynamic tuning.**

The static-distance tuning scores match the wind-dynamic ones to within 0.05 µg/m³ on every configuration and fold. For the selected configuration (d64, lr 3e-4):

| Fold | Static | Wind |
|---|---|---|
| fold_1 | 18.88 | 18.92 |
| fold_2 | 25.76 | 25.77 |
| fold_3 | 11.17 | 11.17 |

**Edge sensitivity check (inference only, fold_3 validation; [script](../experiments/stage1_gat_gru/edge_sensitivity.py)).**

The five trained wind-dynamic models were re-scored after changing their edge inputs. The table shows 6 h RMSE.

| Seed | As trained | Static attribute | Attribute = 0 | Attribute = 1 | No neighbour edges (self-loop only) |
|---|---|---|---|---|---|
| 0 | 11.169 | 11.169 | 11.169 | 11.168 | 11.196 |
| 1 | 11.267 | 11.270 | 11.267 | 11.276 | 11.333 |
| 2 | 11.813 | 11.807 | 11.814 | 11.803 | 11.869 |
| 3 | 11.929 | 11.930 | 11.929 | 11.929 | 11.890 |
| 4 | 10.897 | 10.907 | 10.895 | 10.923 | 10.951 |

**What the check shows:**
- **The wind attribute is effectively ignored.** Replacing it changes 6 h RMSE by at most 0.03 µg/m³.
- **Messages from neighbours matter only a little.** Removing them changes 6 h RMSE by −0.04 to +0.07 µg/m³.
- **Most of the skill is temporal.** In this architecture it comes from the GRU over each node's own history.

**Why this probably happens.** The wind weight enters only as an additive term in the attention logits, through a learned linear map of a scalar that is usually small (mean active weight 0.106). In addition, only 33.6 % of edge-hours are valid.

**Consequence.** Under the current design, H2 (wind beats static) is expected to be null. The no-graph ablation is needed to quantify H1.

## 8. Deviations from the proposal and earlier plan

| Deviation | Why |
|---|---|
| StandardScaler instead of Min-Max | Robust to PM2.5's heavy tail. Fitted on training data only. |
| Dense GATv2 in pure PyTorch, not PyTorch Geometric | PyG was not installed, to avoid another large dependency download over a slow (about 60 KB/s) link. Verified exact against a reference implementation (difference of 1e-7). |
| No attention dropout (dropout kept on the residual path) | It cost about 30 % of CPU time per epoch. |
| At most 40 epochs, patience 6; small 2×2 grid | 3-day deadline on CPU only. Every run stopped early before reaching the cap. |
| Causal quality rules (range, stuck sensor) | No rule was fitted on data, so nothing leaks. |
| Python environment reuses system packages (torch 2.12.1+cpu) | The torch wheel download would have taken over an hour. |
| Shuffled- and reversed-wind controls removed | A team decision. The claim is therefore limited to "wind-conditioned dynamic edges". |
| RF, XGB and the correlation-edge secondary experiment not run | Deadline. Clearly listed as future work. |
| T1 and T2 not scored | The protocol requires a freeze and a deliberate one-time team decision. |

## 9. Limitations
- **Wind data.** Open-Meteo gives only **6 distinct wind series** for 54 locations, so wind-conditioned edges vary only at the regional scale.
- **Short validation period.** The fold_3 validation covers only about 34 days in the pre-monsoon season (May to June). It is shorter and less polluted than the winter peak, and absolute errors are about 2× higher in the folds that fall in the high-pollution season.
- **Data gaps.** Coverage is sparse: only 33.6 % of edge-hours have both endpoints valid.
- **Sensor values.** There are 41 exact-zero observed PM values in the validation targets. These are probably sensor artefacts, and the range rule keeps them.
- **No future weather.** Wind beyond t is not used, so the model is a pure nowcast-to-forecast and does not use numerical weather prediction.
- **Single main split.** The seeded models are trained only on fold_3; the folds are used only for selection.

## 10. Reproduction
These commands are run from `scripts/` with `PYTHONIOENCODING=utf-8`, using the worktree's `.venv`:

```
python run_gat_gru_pipeline.py data        # cutoff-limited download + preprocessing
python run_gat_gru_pipeline.py graph       # graph stages, Policy-B freeze, stage 28 dataset
python -m pytest ../tests/test_gat_gru.py
python -m gnn.experiment select --mode wind_dynamic --workers 4
python -m gnn.experiment seeds  --mode wind_dynamic --workers 5
python -m gnn.experiment evaluate
python -m gnn.diagnostics graph && python -m gnn.diagnostics figures && python -m gnn.diagnostics manifest
```

The SHA-256 hashes of every output are in `results/gat_gru/manifest.csv`.
