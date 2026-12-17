---
title: "Wind-Aware Air Quality Forecasting Using Graph Neural Networks and Temporal Learning"
subtitle: "Major Project Progress Report"
institution: "Tribhuvan University, Institute of Engineering, Thapathali Campus"
date: "16 December 2026"
status: "Development-validation results only; test periods T1 and T2 not accessed"
---

# Major Project Progress Report

**Wind-Aware Air Quality Forecasting Using Graph Neural Networks and Temporal Learning**

Tribhuvan University, Institute of Engineering, Thapathali Campus. Report date: 16 December 2026.

# About This Report

> **Scope statement.** This report documents work completed up to local commit `c7cd121` on branch `feature/wind-dynamic-gat-gru`, which branches from `main` at `be2352e`. **Every result below comes from development data (training and validation).** The held-out test periods T1 and T2 have not been loaded, inspected or scored. No result in this report is a final test-set conclusion.

**Status labels used in this report**

| Label | Meaning |
|---|---|
| **Completed and verified** | The work is complete, and its numbers were re-derived from saved artifacts during this audit (Appendix A). |
| **Completed, not independently re-verified** | The work is complete, but its numbers are taken from saved logs or earlier documents and were not recomputed here. |
| **Proposed** | A design or plan that has not been implemented. |
| **Not conducted** | Planned work that has not been started. |

---

# 1. Research Overview

## 1.1 Background and motivation

Fine particulate matter (PM2.5, particles with an aerodynamic diameter of 2.5 µm or less) is among the air pollutants most strongly linked to respiratory and cardiovascular harm. The Kathmandu Valley is a bowl-shaped basin enclosed by mountains. Emissions from vehicles, brick kilns, biomass and waste burning, and construction dust accumulate there, especially in the dry winter and pre-monsoon months, when nocturnal temperature inversions and weak ventilation limit dispersion.

Short-range forecasts of PM2.5, from one hour to one day ahead, could support public advisories, the scheduling of outdoor activity, and the evaluation of emission-control measures. A growing network of low-cost sensors, accessible through OpenAQ, now makes station-level forecasting across the valley possible.

## 1.2 Why temporal and spatial structure matter

PM2.5 at a station is strongly autocorrelated. It follows daily cycles driven by traffic, cooking and the boundary-layer height, and it changes slowly over synoptic periods. A temporal model that reads a station's recent history therefore captures much of the predictable variation.

Stations are also physically connected. They share regional pollution episodes, and pollution emitted near one station may be carried towards another. Graph neural networks (GNNs) represent stations as nodes and their relationships as edges, so a model can, in principle, combine a station's own history with information from its neighbours.

## 1.3 Why wind may matter

The direction and speed of transport between two stations depend on the wind. Air moving from station *j* towards station *i* could carry *j*'s pollution signal to *i*; air moving the other way should not. A **wind-aware graph** makes the strength of each directed edge depend on the current wind.

This is a physically motivated hypothesis, not an established result for this dataset. Whether wind-aware edges improve forecasts here depends on two things:

- the spatial and temporal resolution of the available wind data;
- whether the signal carried by transport at the scale of the station network (a few kilometres) is large enough to be learned.

**This report does not assume that the wind-aware architecture is superior. Testing that assumption is the purpose of the study.**

## 1.4 Research problem

The study asks whether combining temporal learning with spatial message passing over a wind-conditioned station graph improves short-range PM2.5 forecasts, compared with simpler temporal models and naive baselines, under a leakage-safe, pre-registered evaluation protocol.

## 1.5 Objectives

1. Build a reproducible, leakage-tested pipeline from the raw OpenAQ and Open-Meteo data to a multi-station, multi-horizon graph dataset for the Kathmandu Valley. The pipeline enforces a fixed data cutoff.
2. Implement a wind-dynamic graph attention network combined with a gated recurrent unit (GAT-GRU) that forecasts PM2.5 at 1, 6, 12 and 24 hours ahead, with 6 hours as the primary horizon.
3. Compare it under matched conditions with a static-distance GAT-GRU and a matched-backbone GRU that uses no graph, together with the persistence and diurnal-persistence baselines.
4. Use statistical procedures that separate real differences from noise: a paired block bootstrap and the Holm correction.
5. Identify the limitations and decide on the next research stage on the basis of evidence.

## 1.6 Research questions and hypotheses

The hypotheses were fixed in the protocol (`docs/protocol_gat_gru.md`) before any model was trained.

- **H1 (graph learning).** The static-distance GAT-GRU has a lower 6-hour pooled RMSE than the matched no-graph GRU.
- **H2 (dynamic wind).** The wind-dynamic GAT-GRU has a lower 6-hour pooled RMSE than the static-distance GAT-GRU.
- **Context.** Each model is also compared with persistence and diurnal persistence.

**Formal decision rule.** This rule applies only to the frozen test evaluation.

- A hypothesis is supported only if the 95% paired block-bootstrap confidence interval of the RMSE difference excludes zero, in favour of the more complex model, on **both** test periods T1 and T2.
- The Holm correction is applied across H1 and H2.
- If T1 and T2 disagree, the result is *inconclusive*.

**Validation results in this report are descriptive and cannot by themselves confirm or reject H1 or H2.**

![Figure 1.1. Research workflow. Green steps are completed and verified on development data. The amber step (protocol freeze, then a single scoring of T1 and T2) has not started.](Major_Project_Progress_Report_Assets/fig01_research_workflow.png)

---

# 2. Research Methodology and Data

## 2.1 Data sources and collection

**Table 2.1. Data sources**

| Source | Content | Access in this study |
|---|---|---|
| OpenAQ v3, `/sensors/{id}/hours` | Hourly PM2.5, labelled at the end of each interval | Re-downloaded on 2026-12-14 for 56 sensors with a request cap at the cutoff. **Completed and verified (logs).** |
| Open-Meteo historical archive | Hourly temperature (2 m), relative humidity (2 m), dew point (2 m), surface pressure, wind speed (10 m), wind direction (10 m), precipitation, for 54 locations | Raw files copied from the earlier project download, not re-downloaded in this phase. Rows after the cutoff are removed during the merge. **Completed, not independently re-verified (download date of the original files not recorded here).** |
| Station registry `data/metadata/stations_metadata.csv` | 56 PM2.5 sensors with coordinates | Reused unchanged (SHA-256 `92d0ff02…a7c`). Station discovery was not re-run. |

The OpenAQ download completed for all **56/56 sensors**. It produced **114 station-year files**, with **0 failures** and **304,520 raw rows**. The last interval requested ended at **2026-07-11 23:00 Nepal time (17:15 UTC)** (`logs/02b_download.log`, `logs/pipeline_data.log`).

## 2.2 Stations and geographic coverage

The registry holds 56 sensors located across the Kathmandu Valley, at roughly 27.61–27.76 °N and 85.27–85.38 °E for the graph cohort (Figure 2.3). Several sensors share a single weather grid location, so 54 weather locations serve the 56 sensors.

## 2.3 Temporal coverage and the data cutoff

**A data cutoff of 2026-07-11 23:00 Nepal time (UTC+5:45) is enforced in code** (`scripts/config.py: DATA_CUTOFF_LOCAL`). It is applied at four points:

1. the OpenAQ request cap;
2. the weather download cap;
3. truncation of the canonical PM2.5 layer;
4. truncation during the merge.

Observations after the cutoff are never used, even where local files contain them.

**Development era.** The modelling dataset covers **2025-11-26 15:00 to 2026-06-07 19:00 (4,637 hourly timestamps)**.

**Test periods.**

- **T1 = 2026-06-07 20:00 → 2026-07-11 22:00.** These are the frozen Policy-B test hours. They are physically excluded from the model arrays: the last timestamp in the arrays is 2026-06-07 19:00 (verified).
- **T2 = 2026-07-12 → late November 2026.** These data have not been downloaded.

![Figure 2.1. Time protocol: three expanding-window development folds with 818-hour validation blocks; fold_3 is exactly the frozen Policy-B train/validation split. T1 is untouched and T2 has not been downloaded.](Major_Project_Progress_Report_Assets/fig07_time_protocol.png)

## 2.4 Cleaning, preprocessing and alignment

**Table 2.2. Preprocessing stages and verified counts** (source: `logs/pipeline_data.log`; all 12 stages completed successfully)

| Stage | Result |
|---|---|
| Canonical hourly PM2.5 (interval end, local clock hour) | 232,819 rows; 71,701 non-clock-hour raw rows dropped; 0 duplicate timestamps; 0 invalid intervals; 23,837 missing PM2.5 values; 208,982 valid PM2.5 values |
| Weather profile | 54 locations, 324 files, 2,623,776 rows |
| Merge (AQ + weather on the local hourly clock) | 56 datasets × 48,432 hourly rows; truncated at the cutoff |
| Trim and timestamp validation | 56 stations, 0 invalid gaps |
| Temporal feature validation | Lag and rolling features 100% exact (for example, lag-1: 445,506/445,506) |
| Wind-component validation | 56 files, 445,562 rows; maximum error of the u/v magnitude 3.6 × 10⁻¹⁵ |
| Dataset preparation | 53 prepared datasets |
| Station-level split | 51 model-usable datasets |

**Exclusions.** Five of the 56 sensors were excluded from the 51 model-usable datasets:

- **No prepared rows:** Kathmandu University sensors 15286975 and 15286980, and Pulchowk (SC-15).
- **Fewer than 100 prepared rows:** Kathmandu University sensor 15286458 (2 rows) and Tarakeswor (SC-15) (19 rows).

**Comparison with the August 2026 dataset.** The canonical layer has 232,819 rows here against 251,964 in the August 2026 dataset. The difference is consistent with the rows after the cutoff that the earlier download contained. The later counts (missing PM2.5, merged and split rows) matched the August dataset exactly in the earlier comparison. *That comparison was made before this report and was not repeated here.*

**Quality rules applied in the GNN dataset.** These rules are causal (each flag uses only data at or before its own time) and data-independent (nothing is fitted). Flagged PM2.5 values are set to missing.

- A value outside [0, 1000] µg/m³ is flagged. **0 values were flagged.**
- A value that ends a run of 6 or more identical consecutive hourly readings is flagged as a stuck sensor. **3 values were flagged.**

**Missing values.** In the development arrays, PM2.5 is observed for **51.9% of node-hours**. Wind is observed for **100%** of node-hours in the development era.

- Missing inputs are set to 0 after scaling.
- A binary *observed* flag per feature tells the model which values are real.
- Target nodes must have complete PM2.5 inputs in their 24-hour window.

![Figure 2.2. Data preparation pipeline with verified counts. The cutoff is enforced in the download, the canonical layer and the merge.](Major_Project_Progress_Report_Assets/fig02_data_pipeline.png)

## 2.5 Input features and targets

**Inputs.** Each node and hour has **11 input features** (Table 2.3).

**Table 2.3. Input features per node and hour**

| Group | Features |
|---|---|
| Pollution | PM2.5 |
| Calendar | hour of day (sine, cosine), month (sine, cosine) |
| Weather | temperature, relative humidity, surface pressure, dew point |
| Wind | u and v components |

Each feature also has an observed flag, so the model receives **22 input channels**. The development array has shape **4,637 hours × 41 nodes × 11 features** (verified).

**Input window and horizons.** The model reads the 24 hours *t*−23 … *t* and forecasts at **h = 1, 6, 12 and 24 hours**. The 6-hour horizon is primary.

**Residual target.** The network predicts the change from the current value, not the absolute concentration:

r<sub>h</sub>(t) = PM2.5(t+h) − PM2.5(t)

**Reconstruction.** The absolute forecast is rebuilt as

PM2.5̂(t+h) = PM2.5(t) + r̂<sub>h</sub>(t)

All metrics are computed on absolute PM2.5 in µg/m³.

**Why a residual target?** It removes the station's current level, which a temporal model would otherwise have to reproduce. It makes persistence the natural zero point (r̂ = 0). The earlier residual LSTM experiment on `main` used the same formulation.

**When a (node, h) pair is a valid target.** All of the following must hold:

- the node is supervised;
- its 24-hour input window is complete;
- PM2.5(t) and PM2.5(t+h) both exist after the quality rules;
- t+h lies in the same split as the window.

**Masks.** Each horizon has its own target mask, and each horizon is scored on its own mask.

## 2.6 Policy-B station selection

The pipeline on `main` (graph stages 01–07, 25 and 26) defined the station cohort. This phase reproduced it.

1. **Registry:** 56 sensors.
2. **Model-usable:** 51 sensors.
3. **Policy-B core network:** **41 context nodes**. These are the nodes deployed within the earliest part of the timeline, giving a common era that starts on 2025-11-26 15:00.
4. **Supervised nodes:** **39** of the 41. *Dhathutole, Handigaun* and *Phora Durbar Kathman* have no training targets. They provide context, meaning their inputs pass messages, but they are never scored.

The frozen protocol stage (`26_freeze_policy_b_graph_protocol.py`) reported the h = 1 counts in Table 2.4.

**Table 2.4. Frozen Policy-B window and target counts (h = 1)**

| Split | Windows | Supervised targets |
|---|---|---|
| Train | 3,691 | 73,662 |
| Validation | 718 | 4,766 |
| Test | 795 | 14,542 |

These test-split numbers are **counts printed by the stage only**. No test observation was inspected.

**Why the multi-horizon builder's counts differ slightly.** It reports 3,697 / 721 windows and 4,763 h = 1 validation targets, for two documented reasons:

- it accepts a window if *any* horizon has a target;
- the stuck-sensor rule removed 3 values.

## 2.7 Graph construction

**Table 2.5. Policy-B graph properties (development era)**

| Property | Verified value |
|---|---|
| Nodes (context / supervised) | 41 / 39 |
| Directed candidate edges | **204** (102 undirected pairs). K = 5 nearest neighbours computed on the 56-node registry (376 directed edges), then restricted to the Policy-B nodes. |
| Self-loops (added in the model, attribute 1.0) | 41 |
| In-degree, minimum / median / maximum | 3 / 5 / 7 |
| Isolated nodes | 0 |
| Weakly / strongly connected components | 1 / 1 |
| Edge length, minimum / median / maximum | 0.30 / 2.19 / 5.01 km |
| Distance scale λ (median candidate distance) | 1.93 km |
| Edge-hours with both endpoints valid (development era) | 33.6% |
| Valid edge-hours with an active wind weight (> 0) | 48.3% |
| Mean wind weight on active edges | 0.106 |
| Valid node-hours with no active incoming wind edge | 19.7% |

![Figure 2.3. Policy-B graph: 41 nodes (39 supervised in blue, 2 context-only as orange squares) and 204 directed candidate edges.](Major_Project_Progress_Report_Assets/fig03_graph_map.png)

## 2.8 Wind weight: calculation, interpretation and assumptions

For a directed edge *j → i* at hour *t*, graph stage 05 computes a weight from the wind at the **source** station *j*:

w<sub>ji</sub>(t) = max(0, cos δ) · 𝟙[δ < 90°] · v / (v + 5 km/h) · exp(−d<sub>ji</sub> / λ)

**Table 2.6. Symbols in the wind-weight formula**

| Symbol | Meaning |
|---|---|
| δ | Angle between the wind's *transport* direction (the reported "from" direction + 180°) and the bearing from *j* to *i* |
| v | The 10 m wind speed at *j* |
| d<sub>ji</sub> | The edge length |
| λ | 1.93 km |

**Special cases.** The weight is set to 0 when the wind is calm (v < 0.5 km/h) or missing. Only wind at or before *t* is used; future wind is never used.

**Physical interpretation.** The weight is large when the wind blows from *j* towards *i*, when the wind is strong, and when the stations are close together. It is exactly zero when the wind blows away from *i*.

**Assumptions.**

- Straight-line transport between stations.
- The wind at the source station is representative of the whole edge.
- No travel-time lag is modelled within the hour.
- The Open-Meteo reanalysis wind represents station-scale flow.

The static-distance variant uses exp(−d<sub>ji</sub>/λ). This value is symmetric and constant in time.

![Figure 2.4. The three factors of the wind weight, using the implemented constants. The ticks on the right-hand panel mark the 204 Policy-B edges. The grey band in the centre panel marks the calm threshold (0.5 km/h).](Major_Project_Progress_Report_Assets/fig04_wind_weight_factors.png)

## 2.9 Separation of training, validation and test data

**Development folds.** Model selection uses three expanding-window folds inside the development era (Table 2.7). Each validation block is 818 hours long. Fold_3 is exactly the frozen Policy-B train/validation split, and it is used to train and evaluate the final five-seed models.

**Table 2.7. Development folds and target counts** (verified from `split_specs.csv` and `dataset_summary.csv`)

| Fold | Training period | Validation period | Train windows | Validation windows | Validation targets, h = 6 |
|---|---|---|---|---|---|
| fold_1 | 2025-11-26 15:00 → 2026-02-25 13:00 (2,183 h) | 2026-02-25 14:00 → 2026-03-31 15:00 | 2,097 | 794 | 14,478 |
| fold_2 | → 2026-03-31 15:00 (3,001 h) | 2026-03-31 16:00 → 2026-05-04 17:00 | 2,915 | 758 | 10,526 |
| fold_3 | → 2026-05-04 17:00 (3,819 h) | 2026-05-04 18:00 → 2026-06-07 19:00 | 3,697 | 721 | 4,453 |

**Table 2.8. Fold_3 validation targets by horizon**

| Horizon | Targets |
|---|---|
| h = 1 | 4,763 |
| h = 6 | 4,453 |
| h = 12 | 4,124 |
| h = 24 | 3,495 |

At h = 6, 36 of the 39 supervised nodes have at least one validation target.

**Leakage safeguards** (verified):

- Scalers are fitted only on the training timestamps of each fold.
- No input window or target crosses a split boundary.
- The T1 period is absent from the arrays.
- The dataset builder runs **28 automated checks, all passing**.
- A suite of **16 unit tests passes** (Section 4.1).

**Development data versus test data.** All numbers in Chapters 5 and 6 come from fold_3 **validation** data, which were also used for early stopping (Section 7.1). T1 and T2 are reserved for a single, final scoring after the protocol is frozen.

---

# 3. Implemented Model Architecture

This chapter describes the code as implemented in `scripts/gnn/model.py`. It does not describe an idealised version.

## 3.1 Overall data flow

![Figure 3.1. The implemented GAT-GRU. The three variants differ only in the edge attribute fed to the spatial block, or, for the no-graph variant, in removing that block.](Major_Project_Progress_Report_Assets/fig05_architecture.png)

**Table 3.1. Tensor shapes for one batch** (B = 32 samples)

| Stage | Shape |
|---|---|
| Input features and observed flags | (B, 24, 41, 22) |
| Edge attribute and edge validity mask | (B, 24, 204) each |
| After the input projection | (B, 24, 41, 64) |
| After the spatial block | (B, 24, 41, 64) |
| GRU input (each node treated as a sequence) | (B × 41, 24, 64) |
| Final hidden state | (B × 41, 64) |
| Output (scaled residuals for h = 1, 6, 12, 24) | (B, 41, 4) |

## 3.2 Graph attention component

The spatial block is a GATv2-style attention layer with an edge-attribute term. It is implemented densely in pure PyTorch, which is practical for 41 nodes. It was verified against a reference loop over each node's incoming edges, with a maximum difference of 1.2 × 10⁻⁷.

At each hour, for node *i* and incoming edge *j → i* (including the self-loop), with 4 heads:

**Attention logit.**

e<sub>ji</sub> = a<sup>T</sup> · LeakyReLU( W<sub>s</sub> h<sub>j</sub> + W<sub>d</sub> h<sub>i</sub> + W<sub>e</sub> · attr<sub>ji</sub>(t) )

**Masking and normalisation.**

- e<sub>ji</sub> = −∞ if either endpoint lacks valid inputs at that hour.
- α<sub>ji</sub> = softmax over *j* of e<sub>ji</sub>, taken over the valid incoming edges and the self-loop.

**Aggregation and update.**

h′<sub>i</sub> = W<sub>o</sub> Σ<sub>j</sub> α<sub>ji</sub> W<sub>s</sub> h<sub>j</sub>

h<sub>i</sub> ← LayerNorm( h<sub>i</sub> + Dropout( ELU( h′<sub>i</sub> ) ) )

The same weights are used for all 24 hours. Attention dropout is disabled. Feature dropout (0.1) is applied after the block and before the output heads.

## 3.3 How wind enters the attention calculation

In the wind-dynamic variant, attr<sub>ji</sub>(t) = w<sub>ji</sub>(t). The self-loop attribute is fixed at 1.0. **The wind weight enters in exactly one place:** as the rank-1 additive term W<sub>e</sub> · w inside the attention logit.

In the static variant, attr<sub>ji</sub> = exp(−d<sub>ji</sub>/λ). The no-graph variant removes the attention branch entirely and keeps h ← LayerNorm(h).

## 3.4 Wind as an attention feature versus wind as a message gate

The distinction matters for interpreting the results.

**Implemented: wind as an attention feature.**

- The wind weight can change *how attention is shared* among a node's valid neighbours.
- It **never removes a message**. An edge whose wind weight is 0 (wind blowing away from the target) still carries information.
- Because the attention coefficients sum to 1, stronger wind cannot increase the *total* amount of neighbour information arriving at a node.
- The network can learn W<sub>e</sub> ≈ 0 and ignore wind at no cost.

**Not implemented: wind as a gate.** A gated design would multiply each message by w<sub>ji</sub>(t), so a zero weight forces a zero message and the model is structurally required to respect wind. This alternative is discussed in Chapter 8 as a **proposal only**.

![Figure 3.2. Wind as an attention feature (implemented) compared with wind as a message gate (proposed, not implemented).](Major_Project_Progress_Report_Assets/fig06_feature_vs_gate.png)

## 3.5 Temporal component and multi-horizon heads

A single-layer GRU with 64 hidden units processes each node's 24 spatially-mixed vectors. The node's own history is the input sequence; neighbours' hidden states are not exchanged between time steps. The final hidden state passes through dropout and a Linear(64 → 4) head, giving one scaled residual per horizon.

## 3.6 Loss function and training procedure

**Loss.** Masked mean squared error on scaled residuals. Each horizon's loss is averaged over its valid targets, and the four horizons are weighted equally.

**Scaling.**

- The inputs use a NaN-aware StandardScaler fitted on the training timestamps of the fold, pooled across nodes.
- Each horizon's residual target has its own scaler, also fitted on training data only.

**Optimisation.**

- Adam, weight decay 1 × 10⁻⁵, gradient clipping at 1.0, batch size 32.
- At most 40 epochs.
- Early stopping with patience 6 on the **6-hour validation RMSE of absolute PM2.5**; the best weights are restored.

**Determinism.**

- All random sources are seeded, including the DataLoader shuffle.
- Each model's seed-0 final run reproduced its seed-0 selection run on fold_3 exactly: wind 11.169, static 11.167, no-graph 11.163 µg/m³.

**Parameters.** 39,364 for both GAT variants; 26,820 for the no-graph GRU.

## 3.7 Hyperparameter selection and seed strategy

**Grid.** The same 2 × 2 grid was used for every variant (Table 3.2).

**Table 3.2. Hyperparameter grid**

| Setting | Values |
|---|---|
| d = hidden size | {32, 64} |
| Learning rate | {1 × 10⁻³, 3 × 10⁻⁴} |
| Dropout | 0.1 |
| Attention heads | 4 |
| GRU layers | 1 |

**Selection.** Each configuration was trained once (seed 0) on each of the three development folds. The configuration with the lowest **mean 6-hour validation RMSE across the folds** was selected. That gives 4 configurations × 3 folds = 12 runs per variant.

**Final models.** The selected configuration was trained with **five seeds (0–4) on fold_3**. Results are reported per seed and for the **seed ensemble**, which is the mean prediction of the five seeds.

---

# 4. Completed Implementation and Experiments

## 4.1 Progress summary

**Table 4.1. Component status**

| Component | Status | Verified evidence |
|---|---|---|
| Data collection (OpenAQ, cutoff-limited) | Completed and verified | `logs/02b_download.log`: 114 files, 0 failed, last interval 2026-07-11 23:00 local |
| Weather data | Completed, not independently re-verified | 54 locations, 324 files reused from the earlier download; truncated at the cutoff during the merge |
| Preprocessing (12 stages) | Completed and verified | `logs/pipeline_data.log`; counts in Table 2.2 |
| Graph construction (stages 01–07, 25, 26) | Completed and verified | `logs/pipeline_graph.log`; `results/gat_gru/diagnostics/graph_summary.json` |
| Multi-horizon dataset generation | Completed and verified | `dataset_validation.csv`: 28/28 checks passed; shape 4,637 × 41 × 11 |
| Automated tests (synthetic and built-data) | Completed and verified | 16/16 tests pass, re-run 2026-12-16 (`tests/test_gat_gru.py`, `tests/test_gat_gru_stats.py`) |
| Wind-dynamic hyperparameter tuning | Completed and verified | 12/12 `result.json` files; selected d64, lr 3 × 10⁻⁴ |
| Wind-dynamic five-seed training | Completed and verified | 5/5 results with checkpoints (`model.pt`) and predictions |
| Static-distance hyperparameter tuning | Completed and verified | 12/12; selected d64, lr 3 × 10⁻⁴ |
| Static-distance five-seed training | Completed and verified | 5/5 with checkpoints. Interrupted once (paused at the user's request) and restarted from scratch |
| No-graph tuning | Completed and verified | 12/12; selected d64, lr 1 × 10⁻³ |
| No-graph five-seed training | Completed and verified | 5/5 with checkpoints |
| Paired statistical evaluation | Completed and verified | `validation_paired_comparisons.csv`; metrics recomputed independently in this audit |
| Edge-sensitivity diagnostic (inference only) | Completed and verified | Re-run 2026-12-16; output identical to the original run |
| Advection-signal analysis (training data only) | Completed and verified | Re-run 2026-12-16; output identical to the original run |
| Architecture redesign (wind-gated message passing) | **Proposed, not implemented** | `docs/stage2_wind_message_passing_design.md` |
| RF / XGB baselines on the same masks | **Not conducted** | — |
| Correlation-edge secondary experiment | **Not conducted** | — |
| IDW virtual-node (leave-one-station-out) experiment | **Not conducted** | — |
| Explainability (attention / SHAP) and dashboard | **Not conducted** | — |
| T1 / T2 final evaluation | **Not conducted (by design)** | Requires a frozen protocol. T1 is excluded from the arrays; T2 has not been downloaded |

The unit tests cover:

- causal quality rules
- windows never crossing splits
- exact labels and the fold_3 boundary
- scalers fitted on training data only
- no future leakage in any of the three modes
- edge attributes that depend on the mode
- variants that share the backbone
- invalid edges carrying no message
- seed reproducibility
- built-dataset validation
- the cutoff and the exclusion of T1
- Holm and bootstrap correctness

Two of these tests use only synthetic data. The others use the built development dataset.

## 4.2 Why three model variants?

The three neural models form a **controlled ablation**. They share:

- the inputs and masks
- the residual target
- the scalers
- the GRU backbone
- the output heads
- the loss
- the tuning grid and budget
- the folds and seeds

**Table 4.2. The three model variants**

| Variant | Spatial block | Question it isolates |
|---|---|---|
| Wind-dynamic GAT-GRU (primary) | Attention with the edge attribute w<sub>ji</sub>(t) | — |
| Static-distance GAT-GRU | The same attention with the attribute exp(−d/λ) | Wind vs distance (H2) |
| No-graph GRU (matched backbone) | Attention branch removed | Graph vs no graph (H1) |

Persistence (r̂ = 0) and diurnal persistence (PM2.5̂(t+h) = PM2.5(t+h−24)) are scored on exactly the same validation rows. They answer a further question: *does the model beat simple rules at all?* At h = 24 the two baselines are the same forecast by definition.

## 4.3 Training constraints and runtime

**Hardware.** All training ran on CPU: PyTorch 2.12.1+cpu on an 8-core Windows laptop with 11.8 GB of RAM. The machine has an NVIDIA MX350 GPU, but the installed PyTorch build has no CUDA support.

**Memory incident.** One run with 5–6 parallel processes was stopped by the host for low memory. Later runs used 2–3 workers, and RAM was logged throughout (`logs/ram_monitor*.csv`).

**Training time.** Table 4.3 gives the summed training time of the selection runs.

**Table 4.3. Summed training time of the 12 selection runs per variant**

| Variant | Hours |
|---|---|
| Wind-dynamic | 7.9 |
| Static-distance | 8.1 |
| No-graph | 1.8 |

Runs were executed in parallel, so wall-clock time was shorter. Final-seed runtimes are not comparable between variants, because they ran with different numbers of workers.

**Training never reached the epoch cap.** The longest run of any kind lasted 25 epochs, well below the cap of 40.

## 4.4 Deviations from the original proposal and plan

**Table 4.4. Recorded deviations**

| Deviation | Reason |
|---|---|
| StandardScaler instead of the proposal's Min-Max scaling | More robust to the heavy right tail of PM2.5. Fitted on training data only. |
| Dense GATv2 in pure PyTorch instead of PyTorch Geometric | Avoided a large dependency download over a slow (about 60 KB/s) link. Verified exact against a reference implementation. |
| No attention dropout | It cost about 30% of CPU time per epoch. Feature dropout is retained. |
| At most 40 epochs, patience 6, a 2 × 2 grid, one seed per selection run | Compute budget under the defense deadline. No run reached the cap. |
| Causal quality rules (range and stuck sensor) | Removes clearly invalid values without fitting anything. |
| Shuffled-wind and reversed-wind controls removed from the plan | A team decision. The claim is therefore limited to "wind-conditioned dynamic edges". |
| RF, XGB, the correlation-edge experiment, IDW, explainability | Not yet conducted (deadline). |
| Weather raw files reused rather than re-downloaded | Slow link. Rows after the cutoff are removed during the merge. |
| Python environment reuses system packages | Downloading the torch wheel was impractical. Versions are recorded in this report. |

---

# 5. Experimental Results and Statistical Analysis

**Reading the metrics.**

- **RMSE (root mean squared error)** is in µg/m³. *Lower is better.* An RMSE of 10.8 µg/m³ means a typical forecast error of about 11 µg/m³; for comparison, the mean observed PM2.5 at the 6-hour validation targets is 45.1 µg/m³.
- **Pooled RMSE** is computed over all (window, node) targets together.
- **"Per seed"** values summarise five separately trained models as mean ± standard deviation.
- **"Ensemble"** values score the averaged prediction of the five seeds. These two kinds of number are not interchangeable and are reported separately.

## 5.1 Hyperparameter selection

**Table 5.1. Mean 6-hour validation RMSE across the three development folds** (seed 0; µg/m³; the selected configuration is in bold)

| Configuration | Wind-dynamic | Static-distance | No-graph |
|---|---|---|---|
| d32, lr 3 × 10⁻⁴ | 20.14 | 20.12 | 20.01 |
| d32, lr 1 × 10⁻³ | 19.48 | 19.49 | 18.98 |
| d64, lr 3 × 10⁻⁴ | **18.62** | **18.60** | 18.96 |
| d64, lr 1 × 10⁻³ | 18.89 | 18.88 | **18.85** |

**Table 5.2. Per-fold 6-hour validation RMSE of the selected configurations** (µg/m³)

| Variant | fold_1 (Feb–Mar) | fold_2 (Apr–May) | fold_3 (May–Jun) |
|---|---|---|---|
| Wind-dynamic (d64, lr 3 × 10⁻⁴) | 18.92 | 25.77 | 11.17 |
| Static-distance (d64, lr 3 × 10⁻⁴) | 18.88 | 25.76 | 11.17 |
| No-graph (d64, lr 1 × 10⁻³) | 19.58 | 25.81 | 11.16 |

**Two observations.**

- **The folds differ far more than the configurations.** Fold_2 is about 2.3 times harder than fold_3.
- **The wind and static tuning scores agree within 0.05 µg/m³ in every cell.** This is an early sign that the edge attribute has little influence on the trained model.

![Figure 5.1. Hyperparameter selection: mean 6-hour validation RMSE over three folds for each configuration and variant. Open circles mark the selected configurations.](Major_Project_Progress_Report_Assets/fig08_selection.png)

## 5.2 Individual-seed performance (fold_3 validation)

**Table 5.3. Validation RMSE of each seed** (µg/m³)

| Variant | Seed | h = 1 | **h = 6** | h = 12 | h = 24 |
|---|---|---|---|---|---|
| Wind-dynamic | 0 | 6.136 | 11.169 | 10.869 | 12.851 |
| | 1 | 6.025 | 11.267 | 13.402 | 12.259 |
| | 2 | 5.912 | 11.813 | 12.434 | 11.945 |
| | 3 | 6.550 | 11.929 | 14.704 | 12.710 |
| | 4 | 6.153 | 10.897 | 14.403 | 12.153 |
| Static-distance | 0 | 6.140 | 11.167 | 10.871 | 12.850 |
| | 1 | 6.161 | 11.251 | 12.009 | 12.285 |
| | 2 | 5.913 | 11.850 | 12.467 | 11.968 |
| | 3 | 6.548 | 11.931 | 14.708 | 12.710 |
| | 4 | 6.143 | 10.876 | 14.344 | 12.162 |
| No-graph | 0 | 6.598 | 11.163 | 12.134 | 12.727 |
| | 1 | 6.338 | 11.865 | 12.840 | 13.921 |
| | 2 | 6.098 | 11.699 | 11.643 | 13.778 |
| | 3 | 5.984 | 11.263 | 13.780 | 12.587 |
| | 4 | 6.329 | 10.921 | 13.104 | 12.620 |

**Table 5.4. Mean ± standard deviation across the five seeds** (µg/m³)

| Variant | h = 1 | **h = 6** | h = 12 | h = 24 |
|---|---|---|---|---|
| Wind-dynamic | 6.155 ± 0.241 | **11.415 ± 0.440** | 13.163 ± 1.563 | 12.384 ± 0.383 |
| Static-distance | 6.181 ± 0.229 | **11.415 ± 0.457** | 12.880 ± 1.616 | 12.395 ± 0.373 |
| No-graph | 6.269 ± 0.238 | **11.382 ± 0.390** | 12.700 ± 0.835 | 13.127 ± 0.664 |

**Observations.**

- At 6 hours, the wind and static models produce almost identical RMSE *for the same seed* (differences of at most 0.04 µg/m³). They share the initialisation and the data order, so the near-identity reflects that the trained attention barely responds to the edge attribute. At other horizons, seed 1 differs more (for example, 13.40 against 12.01 at 12 hours), because early stopping chose different epochs for it (9 against 5).
- Seed 3 of both GAT variants reached its best validation score at epoch 1 and stopped at epoch 7.
- The 12-hour horizon is the least stable across seeds for the GAT variants (standard deviation of about 1.6 µg/m³).

![Figure 5.2. Six-hour validation RMSE of each seed (dots) and the seed mean (bars).](Major_Project_Progress_Report_Assets/fig09_seed_rmse.png)

## 5.3 Ensemble performance and baselines

**Table 5.5. Seed-ensemble metrics on identical validation rows**

| Model | h | n | RMSE | MAE | Bias | R² | Skill vs persistence |
|---|---|---|---|---|---|---|---|
| Wind-dynamic | 1 | 4,763 | 5.884 | 3.901 | +0.04 | 0.807 | 0.083 |
| Static-distance | 1 | 4,763 | 5.914 | 3.922 | +0.09 | 0.804 | 0.078 |
| No-graph | 1 | 4,763 | 5.952 | 3.980 | +0.39 | 0.802 | 0.072 |
| **Wind-dynamic** | **6** | 4,453 | **10.830** | 7.881 | −1.21 | 0.365 | 0.235 |
| **Static-distance** | **6** | 4,453 | **10.873** | 7.895 | −0.78 | 0.360 | 0.232 |
| **No-graph** | **6** | 4,453 | **10.872** | 7.945 | −1.39 | 0.360 | 0.232 |
| Wind-dynamic | 12 | 4,124 | 12.364 | 9.814 | −3.83 | 0.205 | 0.107 |
| Static-distance | 12 | 4,124 | 12.029 | 9.493 | −2.95 | 0.248 | 0.132 |
| No-graph | 12 | 4,124 | 11.861 | 9.140 | −2.74 | 0.268 | 0.144 |
| Wind-dynamic | 24 | 3,495 | 12.123 | 8.942 | −2.06 | 0.217 | 0.039 |
| Static-distance | 24 | 3,495 | 12.164 | 8.987 | −1.97 | 0.212 | 0.035 |
| No-graph | 24 | 3,495 | 12.153 | 9.033 | −1.03 | 0.214 | 0.036 |

RMSE, MAE and bias are in µg/m³. Bias is the mean of the forecast minus the observation. Skill is 1 − RMSE / RMSE<sub>persistence</sub>.

**Table 5.6. Baseline RMSE on the same rows** (µg/m³)

| Baseline | h = 1 | h = 6 | h = 12 | h = 24 |
|---|---|---|---|---|
| Persistence | 6.413 | 14.161 | 13.852 | 12.611 |
| Diurnal persistence | 11.848 | 11.800 | 12.101 | 12.611 (same as persistence) |

![Figure 5.3. Seed-ensemble RMSE by horizon for the three models and the two baselines, on identical validation rows. At h = 24 the two baselines are the same forecast by definition.](Major_Project_Progress_Report_Assets/fig10_rmse_by_horizon.png)

**Identical samples.** The audit verified the following:

- the three models' ensemble prediction files have **identical (window, node, horizon) keys and identical observed targets**;
- RMSE recomputed from these files matches the saved metric tables exactly;
- each per-seed 6-hour RMSE in the metric table matches the value in that run's `result.json`.

## 5.4 Paired comparisons and statistical significance

**Method.** For each pair of models and each horizon, the difference in pooled RMSE (first model minus second) was bootstrapped:

- **calendar days** were resampled jointly for both models, with 2,000 resamples and 33–34 day-blocks;
- the result is a 95% percentile confidence interval and an approximate two-sided bootstrap p-value;
- at 6 hours, H1 and H2 are Holm-adjusted together.

A **negative** difference favours the first model.

**Table 5.7. Paired bootstrap of seed-ensemble RMSE differences** (µg/m³)

| Comparison | h | Δ RMSE | 95% CI | p (bootstrap) | Holm p |
|---|---|---|---|---|---|
| **H1: static − no-graph** | **6** | **+0.002** | **[−0.294, +0.349]** | **0.961** | **1.00** |
| **H2: wind − static** | **6** | **−0.044** | **[−0.289, +0.161]** | **0.731** | **1.00** |
| Wind − no-graph | 6 | −0.042 | [−0.201, +0.180] | 0.639 | — |
| Static − no-graph | 1 | −0.038 | [−0.134, +0.045] | 0.521 | — |
| Wind − static | 1 | −0.031 | [−0.047, −0.019] | < 0.001 | — |
| Wind − no-graph | 1 | −0.068 | [−0.182, +0.024] | 0.211 | — |
| Static − no-graph | 12 | +0.168 | [−0.609, +0.772] | 0.629 | — |
| Wind − static | 12 | +0.336 | [−0.135, +0.698] | 0.166 | — |
| Wind − no-graph | 12 | +0.504 | [−0.044, +0.916] | 0.067 | — |
| Static − no-graph | 24 | +0.011 | [−0.370, +0.413] | 0.965 | — |
| Wind − static | 24 | −0.040 | [−0.163, +0.063] | 0.512 | — |
| Wind − no-graph | 24 | −0.030 | [−0.387, +0.341] | 0.812 | — |

**Table 5.8. Each model compared with the baselines at 6 hours** (µg/m³)

| Model | vs persistence: Δ [95% CI], p | vs diurnal persistence: Δ [95% CI], p |
|---|---|---|
| Wind-dynamic | −3.331 [−5.129, −0.823], 0.011 | −0.970 [−2.515, +0.783], 0.280 |
| Static-distance | −3.288 [−5.222, −0.531], 0.019 | −0.927 [−2.545, +1.027], 0.340 |
| No-graph | −3.289 [−5.094, −0.766], 0.012 | −0.928 [−2.522, +0.838], 0.300 |

![Figure 5.4. Paired RMSE differences with 95% day-block bootstrap confidence intervals. H1 is the orange line, H2 the blue line, and wind vs no-graph the grey line. The intervals at 6 hours include zero.](Major_Project_Progress_Report_Assets/fig11_paired_differences.png)

**Statistical versus practical importance.**

- **At 1 hour, the wind model beats the static model in a statistically clear way** (CI −0.047 to −0.019; p < 0.001).
- **The difference is 0.03 µg/m³, or 0.5% of the RMSE.** That is far below any level that would matter to a forecast user, and below the variation between seeds.
- **It is on a secondary horizon outside the decision rule.**

It should therefore be reported but not interpreted as a meaningful improvement. Its narrow interval arises because the two models' predictions are almost identical, so their paired errors are highly correlated.

## 5.5 Performance during high pollution

Table 5.9 gives the ensemble RMSE at the 801 six-hour validation targets where the observed PM2.5 exceeded 55.5 µg/m³.

**Table 5.9. Six-hour RMSE on high-pollution targets (observed > 55.5 µg/m³, n = 801)**

| Model or baseline | RMSE (µg/m³) |
|---|---|
| Static-distance | 14.40 |
| Wind-dynamic | 14.88 |
| No-graph | 15.38 |
| Diurnal persistence | 17.53 |
| Persistence | 17.91 |

All three models **under-predict** these peaks, with a mean bias of −9.6 to −10.8 µg/m³.

This analysis is descriptive. No confidence intervals were computed for this subset, and the ordering among the three models should not be interpreted. The 55.5 µg/m³ threshold is a commonly used breakpoint for "unhealthy" PM2.5 levels; it was chosen in advance as a peak threshold in the protocol outline.

## 5.6 Supporting figures (wind-dynamic model)

![Figure 5.5. Wind-dynamic GAT-GRU, five-seed ensemble: observed against predicted PM2.5 for each horizon on fold_3 validation (axes clipped at the 99.5th percentile).](Major_Project_Progress_Report_Assets/fig15_actual_vs_predicted_scatter.png)

![Figure 5.6. Observed PM2.5, the 6-hour wind-dynamic forecast and persistence at the four stations with the most validation targets. Gaps are breaks in the data.](Major_Project_Progress_Report_Assets/fig16_timeseries_h6.png)

![Figure 5.7. Wind-dynamic training loss and 6-hour validation RMSE by epoch for the five seeds.](Major_Project_Progress_Report_Assets/fig17_loss_curves_wind.png)

---

# 6. Interpretation of Findings

*All statements in this chapter are development-validation findings. They are not final test-set conclusions.*

## 6.1 H1: does spatial learning on a graph beat a plain GRU?

**Not supported on validation.** At 6 hours the static-distance GAT-GRU and the matched no-graph GRU have essentially equal ensemble RMSE: Δ = +0.002 µg/m³, CI [−0.29, +0.35], Holm p = 1.00. No horizon shows a significant difference between the two. In this dataset and architecture, adding the graph did not measurably improve forecasts.

## 6.2 H2: does wind-dynamic weighting beat a static-distance graph?

**Not supported on validation at the primary horizon.** At 6 hours, Δ = −0.044 µg/m³, CI [−0.29, +0.16], Holm p = 1.00. The only significant difference (1 hour, −0.03 µg/m³) is negligible in size (Section 5.4).

## 6.3 Why do all three models beat persistence?

At 6 hours all three models reduce RMSE against persistence by about 23% (Table 5.8). The intervals exclude zero, with p between 0.011 and 0.019. Persistence assumes that PM2.5 six hours from now equals PM2.5 now. That ignores the daily cycle of urban PM2.5, which is typically shaped by traffic, cooking and the daily growth and collapse of the mixed boundary layer. A recurrent model that sees 24 hours of history, together with hour-of-day and weather features, can learn this cycle.

The advantage is largest at 6 hours. It shrinks at 24 hours, where persistence is itself a "same hour yesterday" forecast and already captures the daily cycle.

## 6.4 Why does no model beat diurnal persistence significantly?

Diurnal persistence, the value at the same hour yesterday, captures the daily cycle by construction. At 6 hours the models improve on it by about 0.93–0.97 µg/m³, but the confidence intervals include zero. The 34-day validation block contains only 34 independent day-blocks, so modest improvements cannot be distinguished reliably from day-to-day variation.

## 6.5 Why do the three variants perform so similarly?

Three pieces of evidence point the same way.

1. **Near-identical behaviour seed by seed.** At 6 hours the wind and static models differ by at most 0.04 µg/m³ for the same seed (Table 5.3).
2. **Edge-sensitivity diagnostic** (Figure 6.1; inference only, on validation data). The five trained wind-dynamic models were re-scored after their edge inputs were changed.
   - Replacing the wind weights with static weights, with 0, or with 1 changed the 6-hour RMSE by **at most 0.026 µg/m³**.
   - Removing every neighbour edge, so that each node attends only to itself, changed it by **−0.039 to +0.066 µg/m³**.
   - **The trained models therefore effectively ignore the wind attribute and make little use of neighbour information.**
3. **Advection-signal analysis** (Figure 6.2; linear, on fold_3 training data only). This measured how much a neighbour-difference term adds to the explained variance (R²) of the future residual, beyond the station's own history (PM2.5 at *t* and *t*−1, and the 24-hour mean). It also measured how much weighting that term by wind adds beyond weighting it by distance.
   - At 6 hours, the station's own history explains R² = 0.559. The distance-weighted neighbour term adds **0.0009**, and the wind-weighted term adds a further **0.0001**.
   - The wind-weighted term adds exactly as much as the **time-shuffled** wind control (0.0001).
   - Neighbours matter more at 1 hour (+0.044), where the model variants also differ slightly.

![Figure 6.1. Edge-sensitivity diagnostic: change in the 6-hour validation RMSE of each trained wind-dynamic seed when the edge inputs are altered at inference time.](Major_Project_Progress_Report_Assets/fig12_edge_sensitivity.png)

![Figure 6.2. Incremental R² of the future residual from neighbour terms, beyond each station's own history (fold_3 training data, linear). Wind weighting adds no more than time-shuffled wind.](Major_Project_Progress_Report_Assets/fig13_advection_signal.png)

## 6.6 Do the models rely mainly on temporal PM2.5 history?

Yes, as far as the evidence shows:

- the matched GRU without a graph performs as well as both graph models;
- removing neighbour edges barely affects the trained graph models;
- the linear analysis shows that a station's own history dominates at 6 hours.

These are consistent findings rather than proof. In particular, the linear analysis cannot exclude non-linear or time-lagged transport effects.

## 6.7 Summary of the hypothesis tests

**Table 6.1. Hypothesis status**

| Hypothesis | Validation result at 6 hours | Status |
|---|---|---|
| H1: static graph beats no-graph | Δ = +0.002, CI [−0.29, +0.35], Holm p = 1.00 | **Not supported on validation.** Formal test on T1/T2 pending. |
| H2: wind beats static | Δ = −0.044, CI [−0.29, +0.16], Holm p = 1.00 | **Not supported on validation.** Formal test on T1/T2 pending. |
| Models beat persistence | Δ ≈ −3.3, all CIs exclude 0 | Supported on validation (context only) |
| Models beat diurnal persistence | Δ ≈ −0.95, all CIs include 0 | Not supported on validation (context only) |

---

# 7. Limitations and Research Challenges

## 7.1 Confirmed limitations

**1. Coarse wind data.**

- The 54 weather locations contain only **6 distinct wind series** in the development era (group sizes 20, 19, 9, 3, 2, 1).
- The 41 Policy-B nodes use only **5 distinct series** (group sizes 15, 14, 7, 3, 2).
- Both counts were verified in this audit (Appendix A).
- Neighbouring stations, which are 0.3–5 km apart, therefore usually share exactly the same wind. The wind weight then differs between edges only through their bearing and length, not through local flow.

**2. No measured station wind.** The wind is a reanalysis product, not an anemometer measurement. Wind has **no missing values** in the development era, but its representativeness at station scale is unknown.

**3. Sparse PM2.5 coverage.**

- PM2.5 is observed for only 51.9% of node-hours.
- Only 33.6% of edge-hours have valid inputs at both ends.
- 19.7% of valid node-hours have no active incoming wind edge.

**4. Short validation period.** The final validation block covers about 34 days (2026-05-04 to 06-07), in the pre-monsoon season. In the earlier folds, which fall in the high-pollution season, errors were about twice as large (Table 5.2). Seasonal generalisation is therefore untested.

**5. Validation data used for selection.** The fold_3 validation block was used for three purposes:

- one of the three folds in hyperparameter selection;
- early stopping;
- the reported metrics.

The reported validation RMSE values are therefore **optimistically biased**. The comparison between models is fair, because every model received the same treatment, but the absolute error levels should not be read as expected test performance.

**6. Compute constraints.** Training ran on CPU only (PyTorch built without CUDA). This led to:

- a small tuning grid (2 × 2), with one seed per selection run;
- capped training (at most 40 epochs, patience 6);
- attention dropout removed.

A richer search might change absolute errors, but it is unlikely to create an effect of the edge attribute that the sensitivity analysis shows to be absent.

**7. Insensitivity to wind and graph inputs.** This is confirmed by the edge-sensitivity diagnostic and the seed-by-seed equality (Section 6.5).

**8. Limits of the statistical evaluation.**

- **Training randomness.** The bootstrap resamples days but treats each seed ensemble as fixed, so variation between seeds is reported separately and not included in the confidence intervals.
- **p-value resolution.** The p-values are approximate percentile-bootstrap values, with a resolution of 1/2,000.
- **Few blocks.** There are only 33–34 day-blocks.
- **Multiplicity.** The Holm correction covers only H1 and H2 at 6 hours. The other horizons and comparisons are descriptive, without correction for multiple testing.

**9. Data anomalies.** 41 validation target rows (counted over all horizons) have an observed PM2.5 of exactly 0 µg/m³. These are probably sensor artefacts that the range rule keeps.

## 7.2 Possible explanations needing further investigation

These remain unconfirmed:

- whether finer-resolution or forecast wind would reveal a transport signal;
- whether transport works mainly over time lags longer than one hop, or at distances beyond the 5 km receptive field of a single attention layer;
- whether differences between nearby stations are dominated by sensor offsets and local sources rather than by transport;
- whether a gated architecture would learn to use wind when it cannot ignore it.

---

# 8. Proposed Future Work and Architecture Investigation

**Everything in this chapter is a proposal. None of it has been implemented or trained.** The source is `docs/stage2_wind_message_passing_design.md`.

## 8.1 The current mechanism and why wind can be ignored

As described in Section 3.4, the implemented GATv2 uses wind only as an additive term in the attention logit.

**Architectural reasons.**

1. Wind is a soft bias, never a gate: a zero weight does not remove a message.
2. Softmax normalisation removes magnitude, so strong wind cannot bring in more information.
3. The always-valid self-loop competes in the softmax with a fixed attribute of 1.0.
4. The residual and LayerNorm path lets the graph branch shrink away.
5. Attention mixes only same-hour inputs, one hop away (at most about 5 km).

**Data reasons.** Section 6.5 shows that, with the available wind data, wind direction carries no measurable linear information beyond distance at 6 hours.

## 8.2 Proposed design: wind-gated advective message passing (WAG-GRU)

Following physically guided spatio-temporal models such as PM2.5-GNN (Wang et al., 2020) and DCRNN (Li et al., 2018), the proposal moves message passing **inside the recurrence** and makes wind a **hard gate**.

For each input hour τ:

**Gate.**

S<sub>ji</sub>(τ) = w<sub>ji</sub>(τ)   (the stage-05 weight, fixed and not learned)

**Message from neighbour j.**

m<sub>ji</sub>(τ) = S<sub>ji</sub>(τ) · φ( [H<sub>j</sub>(τ−1), H<sub>j</sub>(τ−1) − H<sub>i</sub>(τ−1), x<sub>j</sub>(τ)] )

**Aggregation.**

M<sub>i</sub>(τ) = Σ<sub>j</sub> m<sub>ji</sub>(τ)   (a sum, not a softmax)

An outflow term is optional.

**Recurrent update.**

H<sub>i</sub>(τ) = GRUCell( [x<sub>i</sub>(τ), M<sub>i</sub>(τ)], H<sub>i</sub>(τ−1) )

The output heads and loss are unchanged.

**Controlled variants within the same class.** The variants differ only in S (Table 8.1).

**Table 8.1. Proposed controlled variants (not implemented)**

| Variant | S |
|---|---|
| Wind | w(τ) |
| Static | exp(−d/λ) |
| None | 0, which reduces the model exactly to a per-node GRU |

An optional time-shuffled-wind negative control is also possible.

## 8.3 Expected benefits and interpretability

- **Guaranteed and testable wind dependence.** A zero gate gives a zero message, so "wind-aware" becomes a structural property, not a feature that may be ignored.
- **Magnitude is preserved.** Stronger aligned wind means more inflow.
- **Multi-hop propagation.** Over the 24-hour window, information can travel along wind-consistent paths.
- **Interpretability.** The transported influence ‖m<sub>ji</sub>‖ has a physical meaning, which suits the planned explainability chapter better than attention weights do.

**Improved interpretability does not guarantee improved accuracy.** The training-data analysis (Figure 6.2) suggests that the current wind data contain almost no extra 6-hour signal. A gated model may simply learn to down-weight all messages, giving accuracy equal to the GRU. **H2 may well remain null, and this should be stated before any such experiment is run.**

## 8.4 Risks and limitations of the proposal

- **Researcher degrees of freedom.** This would be a second design chosen after seeing validation results. Mitigations:
  - fix the design and grid in advance;
  - use the development folds only;
  - report both architectures;
  - include the extension in the multiplicity accounting at test time.
- **Data remains the bottleneck.** The 5–6 wind series stay the binding constraint.
- **Compute.** About 36 selection runs plus 15 seed runs, an estimated 10–14 hours at 3 workers on this laptop.
- **Training stability.** Unnormalised sums can grow large. Mitigations: LayerNorm on M, bounded S, and gradient clipping.

## 8.5 Open design decisions (from the design document)

1. **Approval and the outflow term.** Approve the WAG-GRU as specified, with or without the transport-balance (outflow) term. The outflow term is more physically faithful, but adds parameters and complexity.
2. **Tuning grid.** Use the same 2 × 2 grid as the original study, which keeps the budgets equal, or tune only the two d64 configurations, which is faster but a smaller search.
3. **Negative control.** Reinstate a time-shuffled-wind negative control for this extension only. This would strengthen any claim that wind matters, but the team removed such controls earlier.
4. **Better wind data.** Evaluate an archived-forecast wind input as a separate future data experiment. This is a new data source that requires its own provenance check against the cutoff.

## 8.6 Three possible future directions

**Table 8.2. Options for the next stage.** No implementation decision is made in this report; the choice belongs to the project team.

| Direction | What it involves | Strengths | Weaknesses |
|---|---|---|---|
| **A. Keep the current architecture and report the ablation honestly** | Freeze the three models and proceed to RF/XGB, the protocol freeze and T1/T2 | Cheapest. Already pre-registered. A clean negative result with mechanistic evidence | Does not test whether a structural use of wind could help |
| **B. Implement the wind-gated architecture with existing data** | WAG-GRU with wind, static and no-graph variants under the same protocol | Makes the wind dependence structural and interpretable. Tests the architectural explanation directly | 10–14 hours of compute. A post-hoc design. Probably limited by the same coarse wind data |
| **C. Investigate better historical wind data first** | For example, archived NWP forecasts issued at time *t* for *t…t+h*, or higher-resolution products, checked against the cutoff | Addresses the most likely bottleneck, the resolution of the wind data, and the lack of future wind | Requires new downloads and provenance checks. Availability for Nepal is uncertain. Delays the other work |

The options are not mutually exclusive. For example, A can be completed for the defense while C is scoped as further work.

---

# 9. Remaining Work and Research Roadmap

![Figure 9.1. Research roadmap. The status labels match Table 9.1.](Major_Project_Progress_Report_Assets/fig14_roadmap.png)

**Table 9.1. Remaining work**

| Task | Status | Notes |
|---|---|---|
| Data pipeline, graph, dataset, tests | Completed | Verified in this audit |
| Tuning and five-seed training of the three models | Completed | Verified |
| Validation evaluation (paired bootstrap and Holm correction) | Completed | Verified |
| Documentation and defense preparation | In progress | This report, the technical report and the defense summary |
| Review of the Stage 2 architecture proposal | Pending | Team decision on the four open questions |
| Investigation of alternative wind data | Optional | Direction C |
| Controlled wind-gated extension | Conditional | Only if approved (Direction B). Separate experiment; existing results preserved |
| RF and XGB baselines on the same masks | Pending | Part of the original protocol |
| Robustness checks (seasonal folds, peak events, per-node analysis) | Pending | |
| Final protocol freeze | Pending | Fixes the models, configurations and decision rule |
| T1 and T2 evaluation, each scored once | Pending, after the freeze | T2 requires a logged post-freeze download and a provenance check |
| Explainability, virtual nodes (IDW), dashboard | Optional | Minimal versions planned after the core study |
| Final thesis and report | Pending | |

---

# 10. Conclusion

## What has been implemented

- A cutoff-enforced, leakage-tested pipeline from OpenAQ and Open-Meteo data to a 41-node, multi-horizon graph dataset. It passes 28 dataset checks and 16 unit tests.
- A wind-dynamic GAT-GRU, together with matched static-distance and no-graph variants.
- Equal-budget tuning on three development folds and deterministic five-seed training for each variant.
- An evaluation framework with paired day-block bootstrap intervals and the Holm correction.

## What the experiments established (development validation only)

- **All three neural models beat persistence at 6 hours.** The reduction in ensemble RMSE is about 3.3 µg/m³ (−23%), and the confidence intervals exclude zero.
- **None beats diurnal persistence significantly.**
- **Neither hypothesis is supported on validation.** The graph models do not beat the plain GRU (H1), and wind-dynamic edges do not beat static edges (H2).
- **The trained graph models effectively ignore the wind attribute and use little neighbour information.** A linear analysis of the training data finds no wind-directional signal beyond distance at 6 hours.

## What the experiments did not establish

- **No test-set result exists.** T1 and T2 are untouched.
- **The results do not show that wind is irrelevant to PM2.5 transport.** They show only that, with the available coarse wind data and this architecture, no benefit was detectable.
- **Seasonal generalisation is untested.**

## Main contribution and current limitations

The study's main contribution so far is a rigorous, reproducible test of a widely assumed idea: that wind-aware graph learning improves station-level PM2.5 forecasts. Under controlled conditions the test returned a clear negative result on validation data, together with a mechanistic explanation. The explanation has two parts: wind enters the model as an ignorable attention feature, and the wind data contain only 5–6 distinct series for the whole station network.

## Decisions required from the project team

1. Choose among Directions A, B and C (Table 8.2), or a combination of them.
2. Resolve the four open design decisions if B is pursued.
3. Schedule the RF/XGB baselines and the protocol freeze.
4. Authorise, as a logged decision, the post-freeze T2 download and the single scoring of T1 and T2.

---

# References

1. Brody, S., Alon, U., and Yahav, E. (2022). How attentive are graph attention networks? *International Conference on Learning Representations (ICLR)*.
2. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., and Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *EMNLP*.
3. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
4. Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics*, 17(3), 1217–1241.
5. Li, Y., Yu, R., Shahabi, C., and Liu, Y. (2018). Diffusion convolutional recurrent neural network: Data-driven traffic forecasting. *ICLR*.
6. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., and Bengio, Y. (2018). Graph attention networks. *ICLR*.
7. Wang, S., Li, Y., Zhang, J., Meng, Q., Meng, L., and Gao, F. (2020). PM2.5-GNN: A domain knowledge enhanced graph neural network for PM2.5 forecasting. *Proceedings of the 28th ACM SIGSPATIAL*.
8. OpenAQ. OpenAQ API v3 documentation. https://docs.openaq.org
9. Open-Meteo. Historical Weather API documentation. https://open-meteo.com/en/docs/historical-weather-api

**Project sources.** All project sources are in the local worktree `C:\Users\ACER\wind-aware-gatgru`, branch `feature/wind-dynamic-gat-gru`, commits `c36d71f`–`c7cd121`:

- `docs/protocol_gat_gru.md`
- `docs/technical_report_gat_gru.md`
- `docs/defense_summary_gat_gru.md`
- `docs/RESUME_STAGE1.md`
- `docs/stage2_wind_message_passing_design.md`

---

# Appendix A. Verification Record

This audit (16 December 2026) re-derived the report's numbers with the scripts in `Major_Project_Progress_Report_Assets/build/`. Their outputs are stored in `Major_Project_Progress_Report_Assets/data/`. **No test-split, post-cutoff or T1/T2 observation file was opened.**

**Table A.1. Verification checks**

| Check | Result |
|---|---|
| Graph statistics (`graph_summary.json`) | Match the values reported here |
| Dataset shape, development era, exclusion of T1 | 4,637 × 41 × 11; last timestamp 2026-06-07 19:00 < T1 start: **pass** |
| Dataset validation checks | 28/28 passed |
| Selection and seed runs present | 36 selection runs (12 per variant); 15 seed runs with 15 checkpoints |
| Per-seed 6-hour RMSE in the metric table = `result.json` value | **Pass** |
| Identical evaluation keys and targets across the three models | **Pass** |
| Ensemble RMSE recomputed from predictions = saved table | **Pass** |
| Edge-sensitivity diagnostic re-run | Identical to the original output |
| Advection-signal analysis re-run | Identical to the original output |
| Unit tests | 16/16 passed |
| Distinct wind series (development era only) | 6 across 54 weather locations; 5 across the 41 Policy-B nodes |

**Inconsistencies found during the audit.**

1. **Wind series count.** Earlier documents (`technical_report_gat_gru.md`, `defense_summary_gat_gru.md`, `stage2_wind_message_passing_design.md`) state "6 distinct wind series". That count is correct across the 54 weather locations; the 41 graph nodes use only 5. This report states both.
2. **Selected configuration for the no-graph model.** The selected no-graph configuration (d64, lr 1 × 10⁻³) differs from the GAT variants (d64, lr 3 × 10⁻⁴). This follows the pre-registered rule, but it means the H1 comparison is between differently configured models; the configuration used for each model is the best for that model under an equal search.
3. **Window and target counts.** The frozen-protocol counts (3,691 / 718 windows; 4,766 h = 1 validation targets) differ slightly from the multi-horizon builder (3,697 / 721; 4,763) for documented reasons (Section 2.6).

**Unavailable or not re-verified.**

- **Weather files.** The original download date of the reused raw weather files is not recorded.
- **August 2026 comparison.** The comparison of preprocessing counts with the August dataset is taken from the earlier analysis.
- **Earlier baseline results.** Per-station baselines from before `be2352e` (persistence, linear, RF, XGB, LSTM, Transformer in `results/`) use a different protocol. They are not part of this comparison and were not re-verified.

# Appendix B. Software Environment

**Table B.1. Software and hardware**

| Item | Value |
|---|---|
| Python | 3.12.3 (worktree `.venv` with access to the system packages) |
| PyTorch | 2.12.1+cpu (CUDA not available) |
| pandas / NumPy / scikit-learn | 3.0.5 / 2.5.2 / 1.9.0 |
| pytest | 9.2.0 |
| Hardware | 8 logical CPUs, 11.8 GB RAM, Windows 11 |
