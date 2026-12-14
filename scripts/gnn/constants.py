"""Protocol-locked constants for the GAT-GRU experiments.

Every value here was fixed in the team protocol before training:
24 h input window, residual targets for h in {1, 6, 12, 24},
6 h as the primary horizon, five seeds, Policy-B node cohort.
"""

from config import (
    DATA_CUTOFF_LOCAL,
    GRAPH_DIR,
    GRAPH_SNAPSHOTS_DIR,
    RESULTS_DIR,
    STATIC_GRAPH_FILE,
)

WINDOW_LENGTH = 24
HORIZONS = (1, 6, 12, 24)
PRIMARY_HORIZON = 6
PRIMARY_HORIZON_INDEX = HORIZONS.index(PRIMARY_HORIZON)
SEEDS = (0, 1, 2, 3, 4)

FEATURE_NAMES = (
    "pm2_5",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "temperature",
    "humidity",
    "pressure",
    "dew_point",
    "wind_u",
    "wind_v",
)
PM_FEATURE_INDEX = 0

POLICY_ID = "core_network_era"
EXPECTED_CONTEXT_NODES = 41
EXPECTED_SUPERVISED_NODES = 39
EXPECTED_POLICY_EDGES = 204
DOCUMENTED_ZERO_TRAIN_NODES = (
    "Dhathutole, Handigaun",
    "Phora Durbar Kathman",
)

# Stage outputs this package consumes (produced by main's pipeline).
GLOBAL_ARRAYS_FILE = GRAPH_SNAPSHOTS_DIR / "graph_window_arrays.npz"
GLOBAL_NODE_ORDER_FILE = GRAPH_SNAPSHOTS_DIR / "graph_window_node_order.csv"
GLOBAL_EDGE_ORDER_FILE = GRAPH_SNAPSHOTS_DIR / "graph_window_edge_order.csv"
TIMELINE_DIR = RESULTS_DIR / "graph_experiment_timeline"
POLICY_NODE_FILE = TIMELINE_DIR / "graph_timeline_policy_nodes.csv"
POLICY_SPLIT_FILE = TIMELINE_DIR / "graph_timeline_splits.csv"
STATIC_EDGE_FILE = STATIC_GRAPH_FILE

# Outputs of this package.
GNN_DATA_DIR = GRAPH_DIR / "policy_b_multihorizon"
GNN_ARRAYS_FILE = GNN_DATA_DIR / "dev_arrays.npz"
GNN_WINDOWS_FILE = GNN_DATA_DIR / "dev_windows.npz"
GNN_NODE_FILE = GNN_DATA_DIR / "node_order.csv"
GNN_EDGE_FILE = GNN_DATA_DIR / "edge_order.csv"
GNN_SPLIT_SPEC_FILE = GNN_DATA_DIR / "split_specs.csv"
GNN_VALIDATION_FILE = GNN_DATA_DIR / "dataset_validation.csv"
GNN_SUMMARY_FILE = GNN_DATA_DIR / "dataset_summary.csv"
GNN_QC_FILE = GNN_DATA_DIR / "quality_flags.csv"
GNN_DEGREE_FILE = GNN_DATA_DIR / "node_degree.csv"

GNN_RESULTS_DIR = RESULTS_DIR / "gat_gru"

CUTOFF = DATA_CUTOFF_LOCAL

# Split specifications inside the development era (Policy-B train +
# validation only; the Policy-B test period T1 is never materialised).
# Folds use expanding training windows and validation blocks of the
# same length as the Policy-B validation split. fold_3 == policyB_main.
SPLIT_SPECS = ("fold_1", "fold_2", "fold_3")
MAIN_SPEC = "fold_3"
