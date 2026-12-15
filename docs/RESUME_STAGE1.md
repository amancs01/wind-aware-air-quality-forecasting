# Stage 1: Paused State and How to Resume

**Paused:** 2026-12-15 06:31 NPT, at the user's request (class). The runs were stopped cleanly: no partial files were written, and nothing was deleted.

## Completed and preserved
| Item | Status | Location |
|---|---|---|
| Wind-dynamic selection | 12/12 runs | `results/gat_gru/selection/wind_dynamic/`, `wind_dynamic_selected.json` |
| Wind-dynamic seeds | 5/5, with checkpoints, logs and validation predictions | `results/gat_gru/seeds/wind_dynamic/seed_0..4/` |
| Wind-dynamic evaluation | Done | `results/gat_gru/evaluation/` |
| Static-distance selection | 12/12 runs (reused, not repeated); selected d64, lr 3e-4 | `results/gat_gru/selection/static_distance/`, `static_distance_selected.json` |

## Not completed
| Item | Status |
|---|---|
| Static-distance seeds | **0/5.** Seeds 0–2 had been training for about 37 min when they were stopped. Training writes `result.json`, `model.pt` and the predictions only when a run finishes, so these runs left only **empty** folders (`seeds/static_distance/seed_0..2/`). They will be retrained from the start. |
| No-graph selection | 0/12, not started |
| No-graph seeds | 0/5, not started |
| Combined evaluation (H1/H2) | Not run |

Runs are skipped only when `result.json` exists. Completed runs are therefore never repeated, and the empty folders are harmless.

## Resume commands
Run these from `C:\Users\ACER\wind-aware-gatgru\scripts` in Git Bash. Use **3 workers**: 5 workers caused the earlier out-of-memory stop.

```bash
export PYTHONIOENCODING=utf-8; PY=../.venv/Scripts/python.exe
$PY -m gnn.experiment seeds  --mode static_distance --workers 3 > ../logs/seeds_static_distance_resume.log 2>&1   # ~2-2.5 h
$PY -m gnn.experiment select --mode no_graph        --workers 3 > ../logs/select_no_graph.log 2>&1               # ~45-60 min
$PY -m gnn.experiment seeds  --mode no_graph        --workers 3 > ../logs/seeds_no_graph.log 2>&1                # ~30 min
$PY -m gnn.experiment evaluate > ../logs/evaluate_stage1.log 2>&1   # archives the old evaluation automatically
cp -r ../results/gat_gru/figures ../results/gat_gru/archive/figures_before_stage1   # keep old figures
$PY -m gnn.diagnostics figures > ../logs/figures_stage1.log 2>&1
$PY -m gnn.diagnostics manifest
```

**Memory.** Each worker uses about 1 GB of private memory. With 3 workers, free RAM stayed between 1.3 and 2.0 GB (see `logs/ram_monitor.csv`).

**Logs.** Use a new log name when resuming, so that `logs/seeds_static_distance.log` (from the interrupted run) is kept.

## Update 2026-12-15 17:35: Stage 1 COMPLETE
Resumed at 14:58 with 2 workers. The runs completed were:
- static-distance seeds: 5/5 (16:23)
- no-graph selection: 12/12 (17:18)
- no-graph seeds: 5/5 (17:34)

The combined evaluation ran afterwards. The previous evaluation, figures and manifest were archived to `results/gat_gru/archive/`. Nothing remains to resume.
