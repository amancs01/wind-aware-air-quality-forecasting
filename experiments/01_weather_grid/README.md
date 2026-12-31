# Experiment 01: Does crossing an Open-Meteo wind grid improve PM2.5 prediction?

**Decision:** Keep the Stage 1 results and six-hour primary horizon. Test transport delays before investing in a new graph architecture or replacing the weather archive. A different source wind series did not consistently improve six-hour forecasts in this experiment.

This is an exploratory linear diagnostic on the three Stage 1 development folds. It tests whether the source wind is more informative when it differs from the target wind. It cannot determine how accurate either wind series is or how a higher-resolution product would perform. No GNN was trained and no T1/T2 predictions were scored.

## Why compare matched neighbors?

The 41 graph stations share five wind histories. For this experiment, a grid group means exact agreement in hourly wind speed **and** direction during fold 1 training. Membership was checked against the full development period. This proxy requires no new API requests or changes to the raw data.

| Source and target | Directed edges | Median length | Both endpoints valid at the same hour |
|---|---:|---:|---:|
| Same wind history | 128 | 2.023 km | 40.2% |
| Different histories | 76 | 2.392 km | 22.3% |

Cross-grid edges are longer and available much less often. Comparing all observations in each group separately would also change the target stations, dates and weather conditions being scored. Instead, each prediction uses the same target station and hour for both comparisons.

## Six-hour results

Validation RMSE in µg/m³; lower is better. Both wind variants start from the same model containing both neighbors' PM2.5 differences. Each adds just one wind-weighted difference. **Δ = cross-grid wind RMSE − same-grid wind RMSE**; negative favors cross-grid wind.

| Fold | Matched / eligible | Stations / days | Local + distances | Both neighbors | + Same wind | + Cross wind | Δ [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,824 / 14,478 | 13 / 34 | 27.4445 | 28.7820 | 28.7746 | 28.8205 | +0.0459 [+0.0126, +0.0784] |
| 2 | 2,743 / 10,526 | 7 / 30 | 34.5255 | 35.2327 | 35.1884 | 35.2351 | +0.0467 [−0.0264, +0.1128] |
| 3 | 1,302 / 4,453 | 18 / 8 | 14.2406 | 14.9815 | 14.9857 | 14.9846 | −0.0011 [−0.0480, +0.0532] |

- Adding both contemporaneous PM2.5 differences increased six-hour error in all three folds. Neither single-neighbor variant beat the local baseline either. These scores apply to this linear model and matched subset; they cannot be compared directly to Stage 1 GAT-GRU scores.
- Cross-grid wind performed slightly worse in folds 1 and 2 and nearly identically in fold 3. Its RMSE with randomized wind was 28.8193, 35.2315 and 14.9840 (median of 50 runs), respectively. Actual cross-grid wind failed to beat those medians in any fold.
- Removing the 0.5 km distance-gap limit gave six-hour Δ values of +0.0305, +0.0199 and +0.0046. The broader sample also showed no cross-grid advantage.

## One-hour comparison (secondary)

| Fold | Local + distances | Both neighbors | + Same wind | + Cross wind |
|---|---:|---:|---:|---:|
| 1 | 12.5767 | 12.0877 | 12.0882 | 12.0860 |
| 2 | 12.2304 | 11.8033 | 11.8039 | 11.8020 |
| 3 | 6.3414 | 6.2504 | 6.2506 | 6.2554 |

Neighbor PM2.5 reduced one-hour RMSE by 0.489, 0.427 and 0.091 µg/m³. The extra wind term changed RMSE by less than 0.006 in each matched comparison. The clearest useful input here was nearby pollution at short lead time.

## Method and limitations

1. Use the [Stage 1 development builder](../../scripts/gnn/dataset_builder.py), including quality rules, complete 24-hour target histories, per-horizon masks and split boundaries. Development spans 2025-11-26 15:00 through 2026-06-07 19:00 Nepal time. Neighbors must have valid inputs at the forecast origin.
2. For each target-hour, choose one available incoming edge from each group, minimizing the difference in source-to-target distances. Break ties by total distance then edge order. Require a gap ≤0.5 km (mean gap 0.21–0.22 km at six hours). Repeat without this cutoff. Pair choice never uses future values or pollution magnitude.
3. Fit ordinary least squares separately per fold, horizon and variant on matched training rows. Predict PM(t+h) − PM(t). The baseline contains an intercept, PM(t), PM(t−1), trailing 24-hour PM mean, sine/cosine of local hour and both source distances. `same_only` and `cross_only` each add one source-minus-target PM difference. `both` adds both differences. Each wind variant adds one difference multiplied by the source's Stage 05 wind weight. The script verifies reconstructed weights against stored values. Multiplication here is a diagnostic feature; Stage 1 GAT uses wind as an attention input.
4. For each randomized control, draw whole wind fields with replacement from training timestamps at the same local hour, including for validation donors. Recompute wind weights, preserve actual PM availability and pair membership, and refit. This preserves daily patterns without transferring donor missingness. The median is a reference, not a significance test.
5. Intervals use 2,000 paired resamples of validation calendar days by forecast origin, keeping stations together and predictions fixed. They exclude refitting uncertainty, do not adjust for multiple comparisons and may understate multi-day dependence. Fold 3 has only eight matched days.

**Coverage:** 6,869 of 29,457 eligible six-hour validation targets (23.3%) had matched pairs. Results may differ for isolated stations. Matching controls target, time, neighbor count and approximate distance; source station, terrain, bearing and emission patterns can still differ. A grid boundary is no guarantee of better wind measurements.

## Reproduce

From the repository root, with the project's local raw weather files, graph snapshots and timeline artifacts available:

```powershell
.venv\Scripts\python.exe scripts/stage.py 28
.venv\Scripts\python.exe experiments/01_weather_grid/run.py
```

Skip the first command if the Stage 1 development arrays already exist. The second command uses NumPy and pandas, fixes the random seeds, and writes local, git-ignored `edges.csv` and `metrics.csv` in this directory. `max_gap_km=inf` denotes the unrestricted sensitivity check. Source revision: `84d2cd3`.

## Optional source audit

`python experiments/01_weather_grid/source_audit.py` runs the earlier live Open-Meteo grid lookup and exploratory one-hour Ridge comparison. It needs network access, station mapping, raw weather and the original `data/processed/graph/policy_b/` arrays. It writes `stations.csv` and `validation.csv` under `reports/weather_graph_audit/`. The matched study above runs offline independently and uses the newer multi-horizon arrays.

## Next experiment

Keep six hours primary and one hour secondary. Compare current neighbor PM against histories delayed by 1, 2, 3 and 6 hours on common station-hours. Compare lagged PM alone, actual wind at the source time, randomized wind and reversed wind. Use the same development folds and report the loss of coverage. A repeatable benefit beyond lagged PM alone would justify testing directional message passing. Otherwise, prioritize independent local wind observations to check Open-Meteo accuracy before funding a larger model run.
