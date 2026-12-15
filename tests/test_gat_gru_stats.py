"""Tests for the evaluation statistics (no data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gnn.metrics import holm_adjust, paired_block_bootstrap  # noqa: E402


def test_holm_matches_hand_computation():
    np.testing.assert_allclose(holm_adjust([0.01, 0.04]), [0.02, 0.04])
    np.testing.assert_allclose(holm_adjust([0.03, 0.02]), [0.04, 0.04])
    np.testing.assert_allclose(holm_adjust([0.6, 0.9]), [1.0, 1.0])


def _frame(err, seed=0):
    rng = np.random.default_rng(seed)
    n = 24 * 30
    y = rng.normal(40, 10, n)
    return pd.DataFrame({
        "window_end_idx": np.arange(n), "node_position": 0, "horizon": 6,
        "end_timestamp": pd.date_range("2026-01-01", periods=n, freq="h"),
        "y_true": y, "y_pred": y + rng.normal(0, err, n)})


def test_bootstrap_detects_clear_difference_and_not_identity():
    a, b = _frame(1.0, 1), _frame(5.0, 2)
    b["y_true"] = a["y_true"]
    b["y_pred"] = a["y_true"] + (b["y_pred"] - _frame(5.0, 2)["y_true"])
    r = paired_block_bootstrap(a, b)
    assert r["ci_high"] < 0 and r["p_boot"] < 0.01
    same = paired_block_bootstrap(a, a)
    assert same["rmse_diff"] == 0 and same["p_boot"] == 1.0
