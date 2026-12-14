"""Reproducible end-to-end pipeline for the wind-dynamic GAT-GRU study.

Run from scripts/. Every stage enforces DATA_CUTOFF_LOCAL
(2026-07-11 23:00). Station discovery (00) is intentionally NOT run:
the established 56-sensor registry in data/metadata is reused as-is.
Raw weather is reused from the local archive (truncated at the cutoff
by the merger); only canonical hourly PM2.5 is (re)downloaded by 02b.
"""

import subprocess
import sys

DATA_STEPS = [
    "02b_download_hourly_air_quality.py",
    "02c_prepare_hourly_air_quality.py",
    "02d_validate_hourly_air_quality.py",
    "04_profile_dataset.py",
    "05_preprocess_data.py",
    "07_trim_data.py",
    "07b_validate_timestamps.py",
    "07c_validate_temporal_features.py",
    "08_feature_engineering.py",
    "07d_validate_wind_components.py",
    "09_prepare_dataset.py",
    "10_split_dataset.py",
    "11_verify_split.py",
]
GRAPH_STEPS = [
    "graph/01_station_mapping.py",
    "graph/02_distance_matrix.py",
    "graph/03_bearing_matrix.py",
    "graph/04_static_graph.py",
    "graph/05_dynamic_edge_weights.py",
    "graph/06_graph_snapshots.py",
    "graph/07_sliding_windows.py",
    "25_graph_experiment_timeline_redesign.py",
    "26_freeze_policy_b_graph_protocol.py",
    "28_build_policy_b_multihorizon.py",
]


def run(steps):
    for step in steps:
        print(f"\n=== Running {step} ===", flush=True)
        if subprocess.run([sys.executable, step]).returncode != 0:
            print(f"FAILED at {step}, stopping.")
            sys.exit(1)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "data"):
        run(DATA_STEPS)
    if which in ("all", "graph"):
        run(GRAPH_STEPS)
