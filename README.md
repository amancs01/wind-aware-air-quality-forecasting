# Wind-Aware Air Quality Forecasting

Final Year Major Project — an explainable, wind-aware forecasting system for PM2.5 air pollution in the Kathmandu Valley.

## Objective

Historical PM2.5 forecasting models typically treat air-quality stations as independent time series and ignore how wind physically transports pollution between locations. This project builds a spatio-temporal forecasting pipeline that incorporates wind direction and speed as first-class features, with the long-term goal of training a Graph Attention + GRU network (GAT-GRU) that treats monitoring stations as nodes in a graph connected along the prevailing wind field.

Stage 1 compared wind-aware, static-distance and no-graph models on development data. See the [technical report](docs/technical_report_gat_gru.md) and [experiment index](experiments/README.md).

## How It Works

1. **Discover** air-quality monitoring stations near Kathmandu via the OpenAQ API.
2. **Download** historical hourly weather (Open-Meteo) and PM2.5 measurements (OpenAQ) per station.
3. **Validate and profile** the raw data to catch missing values, duplicate timestamps, and coverage gaps.
4. **Merge** weather and air-quality data on aligned timestamps, then **trim** leading periods with no PM2.5 readings.
5. **Engineer features**: lag features, rolling statistics, cyclical time encodings, and physical wind vector components.
6. **Split** each station's data into train / validation / test sets and verify the split.
7. **Train and evaluate** forecasting models — starting with a persistence baseline and linear regression — against a shared set of metrics (MAE, RMSE, R²).

See [`docs/architecture.md`](docs/architecture.md) for the full pipeline diagram.

## Wind Convention

Open-Meteo wind direction is treated as meteorological direction: the
direction FROM which wind blows, clockwise from north. Feature
engineering converts it into physical components:

```text
wind_u = eastward component
wind_v = northward component
```

Wind speed and components remain in km/h, matching the current
Open-Meteo default used by the downloader. Future directed graph edges
must compare source-to-target station bearings with pollution transport
direction, not raw meteorological direction:

```text
transport_direction = (wind_direction + 180) % 360
```

## Tech Stack

| Layer               | Tools |
| ------------------- | ----- |
| Language             | Python 3.10+ |
| Data handling        | Pandas, NumPy |
| Machine learning     | scikit-learn (baseline models), PyTorch (GAT-GRU) |
| Data sources         | [OpenAQ](https://openaq.org/) (air quality), [Open-Meteo](https://open-meteo.com/) (weather) |
| Visualization        | Matplotlib |
| API layer (planned)  | FastAPI |
| Dashboard (planned)  | React |

## Project Structure

```
wind-aware-air-quality-forecasting/
├── docs/                        # Design docs, research notes, changelog
├── experiments/                 # Standalone research studies and diagnostics
├── tests/                       # Automated correctness and leakage tests
├── pytest.ini                   # Default test discovery scope
├── scripts/
│   ├── stage.py                    # List or run individual stages
│   ├── stages/
│   │   ├── collection/             # 00–02b: station discovery and downloads
│   │   ├── preparation/            # 02c–11: validation, features and splits
│   │   ├── forecasting/            # 12–21: baselines, tuning and ablations
│   │   └── graph_modeling/         # 22–29: graph diagnostics and GAT-GRU
│   ├── run_pipeline.py             # Baseline pipeline
│   ├── run_gat_gru_pipeline.py     # Graph forecasting pipeline
│   ├── analysis/                   # Analysis modules used by numbered stages
│   ├── graph/, gnn/                # Graph construction and GAT-GRU implementation
│   ├── clients/, downloaders/      # Reusable HTTP client + downloader base class
│   ├── models/                     # BaseModel + model implementations
│   ├── preprocessing/              # Merging, trimming, feature engineering logic
│   ├── validation/                 # Timestamp validation logic
│   ├── config.py                   # Central paths, constants, feature lists
│   ├── logger.py                   # Shared logging setup
│   └── utils.py                    # Filesystem / filename helpers
├── requirements.txt
└── .env.example
```

Running the pipeline writes local artifacts under `data/`, `reports/`, `models/`, and `results/` (see [Data & Outputs](#data--outputs)). Keep generated data splits under `data/processed/split/` separate from the Python test suite.

For automated tests, install `pytest` alongside the project dependencies and run `python -m pytest` from the repository root. Tests requiring the development arrays skip when those files are absent. Standalone research commands are listed in [experiments/](experiments/README.md).

## Getting Started

### Prerequisites

- Python 3.10 or later
- A free [OpenAQ API key](https://explore.openaq.org/register)

### Installation

```bash
git clone https://github.com/<your-username>/wind-aware-air-quality-forecasting.git
cd wind-aware-air-quality-forecasting

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Configuration

Copy the example environment file and add your OpenAQ API key:

```bash
cp .env.example .env
```

```
OPENAQ_API_KEY=your_openaq_api_key_here
```

All other settings (study area coordinates, date range, weather variables, feature list) are defined centrally in [`scripts/config.py`](scripts/config.py).

### Running the Pipeline

From the repository root, list stages or run one by its original number. For older instructions that name a numbered file, pass its number to the launcher. You can also run a file directly at its new path, e.g. `python scripts/stages/collection/01_download_weather.py --help`.

```bash
python scripts/stage.py                  # list stages without running them
python scripts/stage.py 01 --with-grid   # weather download with returned grid metadata
python scripts/stage.py 02b --help       # hourly PM2.5 download options
python scripts/stage.py graph/05         # dynamic graph edge weights
python scripts/stage.py 29 --help        # model selection, seeds and evaluation
```

The baseline pipeline requires existing downloads. The graph data pipeline reuses the station registry and weather, downloads hourly PM2.5 and rebuilds the development dataset. Use `graph` to run just the local graph phase. Both runners stop on the first failed stage.

```bash
python scripts/run_pipeline.py
python scripts/run_gat_gru_pipeline.py graph
python scripts/run_gat_gru_pipeline.py all
```

> The weather downloader skips existing files. `01 --with-grid` replaces the separate grid downloader and honors the same study cutoff as `01`.

## Data & Outputs

Running the pipeline populates the following directories (all git-ignored, regenerated locally):

| Directory   | Contents |
| ----------- | -------- |
| `data/raw/`       | Raw per-station weather and air-quality CSVs |
| `data/processed/` | Merged, trimmed, feature-engineered, and split datasets |
| `data/metadata/`  | Discovered station metadata |
| `reports/`        | Validation and profiling reports, figures |
| `results/`        | Per-model metrics (MAE, RMSE, R²) and analysis outputs |

See [`docs/data_sources.md`](docs/data_sources.md) for details on each data source, known API quirks, and coverage limitations.

## Documentation

| Document | Description |
| -------- | ----------- |
| [`docs/architecture.md`](docs/architecture.md) | End-to-end pipeline diagram |
| [`docs/data_sources.md`](docs/data_sources.md) | Data sources, coverage, and known issues |
| [`docs/preprocessing_plan.md`](docs/preprocessing_plan.md) | Preprocessing and feature engineering plan |
| [`docs/model_plan.md`](docs/model_plan.md) | Modeling roadmap and progress |
| [`docs/research_notes.md`](docs/research_notes.md) | API findings and engineering decisions |
| [`docs/development_log.md`](docs/development_log.md) | Chronological development log |
| [`docs/changelog.md`](docs/changelog.md) | Notable changes by category |

## Roadmap

- [x] Data collection (OpenAQ + Open-Meteo)
- [x] Validation, profiling, merging, trimming
- [x] Feature engineering (lag, rolling, cyclical, physical wind vectors)
- [x] Train / validation / test split
- [x] Persistence baseline
- [x] Linear regression baseline
- [x] Random Forest / XGBoost baselines
- [x] Graph construction from station geography + wind field
- [x] Wind-aware GAT-GRU model
- [ ] Explainability (attention weights, feature attribution)
- [ ] FastAPI serving layer
- [ ] React dashboard

## License

No license has been specified yet for this project.
