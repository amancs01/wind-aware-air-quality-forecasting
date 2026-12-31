# Research experiments

Run commands from the project root with the project environment active. These studies are separate from the numbered pipeline and the automated tests.

| Study | Question | Entry point | Findings |
|---|---|---|---|
| [Stage 1 diagnostics](stage1_gat_gru/README.md) | Do the trained models use wind, and how much linear signal do neighbors add? | `advection_signal.py`, `edge_sensitivity.py` | [Stage 1 report](../docs/technical_report_gat_gru.md) |
| [01 Weather grid](01_weather_grid/README.md) | Does a different wind grid improve prediction on matched station-hours? | `python experiments/01_weather_grid/run.py` | [Matched comparison](01_weather_grid/README.md#six-hour-results) |

For a new research question, use one `NN_short_name/` directory with `README.md` and `run.py`. Document data prerequisites, splits, controls, results and limitations. Summarize results in Markdown; generated CSVs stay local. Keep raw data, checkpoints and large prediction files in the existing local data and output directories.

- Put reusable pipeline logic in `scripts/` and dataset checks in `scripts/validation/`.
- Put automated assertions in `tests/`. Run them with `python -m pytest`.
- Keep project-wide protocols and formal reports in `docs/`. Link to them instead of copying them into studies.
