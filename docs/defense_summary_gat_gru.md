# Defense Summary: Explainable Wind-Aware Spatio-Temporal GNN for PM2.5 Forecasting

*All numbers are development-validation results (2026-05-04 → 06-07). The held-out test periods T1 and T2 are untouched by design.*

## The problem
Stations in the Kathmandu Valley are close together, so pollution measured at one site is affected by neighbouring sites. How strongly depends on the wind. We forecast PM2.5 1–24 h ahead at 39 stations, with **6 h as the primary horizon**.

## Method
- **Graph.**
  - 41 stations as nodes (39 of them predicted).
  - 204 nearest-neighbour edges (K = 5).
  - Every node is connected; there is a single connected component.
- **Wind-dynamic edges.** Each hour, edge i→j is weighted by how strongly the wind blows from i towards j, scaled by wind speed and distance decay. The weight is zero when the wind blows the other way or is calm.
- **Model.** Graph attention (GATv2, which takes the wind edge weight into account) for spatial mixing at each hour, then a GRU over the past 24 h, then 4 forecast heads (1, 6, 12, 24 h).
- **Target.** The change from now, pm(t+h) − pm(t). This is converted back to µg/m³ for scoring.
- **Rigour.**
  - Strict data cutoff on 2026-07-11 23:00, enforced in code.
  - The test period is physically removed from the training arrays.
  - Scalers are fitted on training data only.
  - 28 dataset checks and 14 automated leakage and alignment tests pass.
  - Tuning used 3 rolling development folds only.
  - 5 seeds were trained, and training is deterministic.

## Key results (wind-dynamic GAT-GRU, 5-seed ensemble)

| Horizon | GAT-GRU RMSE | Persistence | Improvement |
|---|---|---|---|
| 1 h | 5.88 | 6.41 | −8 % (significant) |
| **6 h** | **10.83** | **14.16** | **−23.5 % (significant, 95 % CI [−5.1, −0.8] µg/m³)** |
| 12 h | 12.36 | 13.85 | −11 % (not significant) |
| 24 h | 12.12 | 12.61 | −4 % (not significant) |

- Seed-to-seed spread at 6 h is small: 11.41 ± 0.44 µg/m³.
- On high-pollution hours (> 55.5 µg/m³) the model is also better than persistence: RMSE 14.9 against 17.9.
- At 6 h, the advantage over diurnal persistence (same hour yesterday) is −0.97 µg/m³, but this is not significant.

## Contributions
1. A reproducible, leakage-tested pipeline from OpenAQ and Open-Meteo data to a multi-horizon graph dataset for the Kathmandu Valley, with the cutoff enforced in code.
2. A wind-conditioned dynamic graph attention forecaster, written in pure PyTorch and verified exact against a reference.
3. A pre-registered evaluation protocol:
   - two test periods
   - paired block bootstrap
   - Holm-corrected decision rule
   - development-only tuning

## Honest limitations
- **Wind data.** There are only 6 distinct wind series in the valley, which limits how much detail the wind edges can carry.
- **Validation period.** It is short (about 34 days, pre-monsoon), so performance in winter is likely to differ.
- **The graph did not help on validation.** Under identical conditions (same samples, grid, folds and 5 seeds), the 6 h ensemble RMSE was:
  - wind-dynamic: 10.83
  - static-distance: 10.87
  - no-graph GRU: 10.87

  Neither H1 (static vs no-graph, Δ = +0.002, Holm p = 1.0) nor H2 (wind vs static, Δ = −0.04, Holm p = 1.0) is supported. The gain over persistence comes from temporal modelling. A training-data analysis shows that, with only 6 coarse wind series, wind direction adds no measurable information at 6 h, and the current attention layer can ignore the wind weight. A wind-gated message-passing redesign has been proposed for review (`docs/stage2_wind_message_passing_design.md`).
- **Not done.** RF and XGB baselines, the correlation-edge experiment, virtual nodes and explainability are future work.
- **Not yet scored.** The final T1 and T2 test results need a protocol freeze first.
