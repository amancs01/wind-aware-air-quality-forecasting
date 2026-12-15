"""Shared evaluation for every model (one prediction schema).

Prediction rows: one per (window, node, horizon) supervised target:
  model, graph_mode, split_spec, split, seed, window_end_idx,
  end_timestamp, node_position, horizon, pm_t, y_true, y_pred,
  diurnal_ref (pm at t+h-24, taken from the input window).
All metrics are computed on absolute PM2.5 (ug/m3).
"""

import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, np.float64)
    y_pred = np.asarray(y_pred, np.float64)
    err = y_pred - y_true
    n = len(err)
    if n == 0:
        return {"n": 0}
    sse = float(np.sum(err ** 2))
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "n": n,
        "rmse": float(np.sqrt(sse / n)),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "r2": float(1 - sse / sst) if sst > 0 else np.nan,
        "wape": float(np.sum(np.abs(err)) / np.sum(np.abs(y_true)))
        if np.sum(np.abs(y_true)) > 0 else np.nan,
    }


def summarize(pred, group_cols=("horizon",)):
    """Pooled metrics per group plus persistence/diurnal references."""
    rows = []
    for key, df in pred.groupby(list(group_cols)):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key))
        m = regression_metrics(df["y_true"], df["y_pred"])
        p = regression_metrics(df["y_true"], df["pm_t"])
        row.update(m)
        row["persistence_rmse"] = p.get("rmse")
        row["persistence_mae"] = p.get("mae")
        row["skill_vs_persistence"] = (
            1 - m["rmse"] / p["rmse"] if p.get("rmse") else np.nan)
        dmask = df["diurnal_ref"].notna()
        if dmask.any():
            d = regression_metrics(df.loc[dmask, "y_true"],
                                   df.loc[dmask, "diurnal_ref"])
            row["diurnal_persistence_rmse"] = d["rmse"]
        node_rmse = df.groupby("node_position").apply(
            lambda g: np.sqrt(np.mean((g.y_pred - g.y_true) ** 2)),
            include_groups=False)
        row["median_node_rmse"] = float(node_rmse.median())
        rows.append(row)
    return pd.DataFrame(rows)


def paired_block_bootstrap(pred_a, pred_b, n_boot=2000, block="D",
                           seed=0):
    """RMSE(a) - RMSE(b) with a CI from a day-block bootstrap.

    pred_a/pred_b must contain the same (window_end_idx, node_position,
    horizon) keys (checked). Blocks are calendar days of the window end
    timestamp, resampled jointly for both models.
    """
    keys = ["window_end_idx", "node_position", "horizon"]
    a = pred_a.set_index(keys).sort_index()
    b = pred_b.set_index(keys).sort_index()
    if not a.index.equals(b.index):
        raise ValueError("models must be scored on identical keys")
    se_a = (a["y_pred"] - a["y_true"]) ** 2
    se_b = (b["y_pred"] - b["y_true"]) ** 2
    day = pd.to_datetime(a["end_timestamp"]).dt.floor(block).values
    df = pd.DataFrame({"day": day, "a": se_a.values, "b": se_b.values})
    g = df.groupby("day").agg(sa=("a", "sum"), sb=("b", "sum"),
                              n=("a", "size"))
    rng = np.random.default_rng(seed)
    sa, sb, n = g["sa"].values, g["sb"].values, g["n"].values
    k = len(g)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, k, k)
        diffs[i] = (np.sqrt(sa[idx].sum() / n[idx].sum()) -
                    np.sqrt(sb[idx].sum() / n[idx].sum()))
    point = np.sqrt(sa.sum() / n.sum()) - np.sqrt(sb.sum() / n.sum())
    return {
        "rmse_diff": float(point),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        # Two-sided bootstrap p-value (percentile method): twice the
        # share of resamples on the far side of zero, capped at 1.
        "p_boot": float(min(1.0, 2 * min((diffs >= 0).mean(),
                                         (diffs <= 0).mean()))),
        "blocks": int(k),
        "n": int(n.sum()),
    }


def holm_adjust(pvalues):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj
