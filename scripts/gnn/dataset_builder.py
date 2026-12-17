"""Multi-horizon Policy-B development dataset for the GAT-GRU study.

Consumes the global stage-06/07 graph arrays and the Policy-B timeline
definition (stage 25) produced by main's pipeline, and writes a
model-ready development dataset with:

* residual targets pm(t+h) - pm(t) for h in {1, 6, 12, 24},
  computed directly from the PM2.5 channel (the global index is a
  contiguous hourly range, so t+h is a fixed index offset; verified);
* target validity recomputed from scratch for every split
  specification (the stage-06 global-split t+1 mask is NOT used);
* the Policy-B test period (T1) physically excluded: the arrays end at
  the last Policy-B validation timestamp;
* causal quality rules applied to PM2.5 before anything else;
* real validation checks (no hard-coded "True" flags).

Label convention (single, explicit): for window w ending at index
``end_idx`` the label for horizon h is stored at
``residual[end_idx, node, h_index]`` and refers to timestamp
``timestamps[end_idx] + h hours``.
"""

import numpy as np
import pandas as pd

from gnn import constants as C
from gnn.quality_rules import apply_quality_rules
from logger import logger

SPLIT_CODE = {"train": 0, "validation": 1}


def _load_policy():
    nodes = pd.read_csv(C.POLICY_NODE_FILE)
    nodes = nodes[nodes["policy_id"] == C.POLICY_ID].copy()
    nodes = nodes.sort_values("node_id").reset_index(drop=True)
    splits = pd.read_csv(
        C.POLICY_SPLIT_FILE,
        parse_dates=["start_timestamp", "end_timestamp"],
    )
    splits = splits[splits["policy_id"] == C.POLICY_ID].copy()
    splits = splits.set_index("split")
    return nodes, splits


def _check(results, name, condition, detail=""):
    results.append({
        "check": name,
        "passed": bool(condition),
        "detail": detail,
    })
    if not condition:
        logger.error(f"VALIDATION FAILED: {name} {detail}")


def build_split_codes(n_dev, n_train_main):
    """Return dict spec -> int8 array (0 train, 1 validation, -1 unused).

    fold_3 reproduces the frozen Policy-B train/validation boundary.
    Earlier folds shift the validation block back by its own length
    (expanding-window rolling origin). Timestamps after a fold's
    validation block are unused by that fold.
    """
    val_len = n_dev - n_train_main
    specs = {}
    for k, spec in enumerate(C.SPLIT_SPECS):
        shift = (len(C.SPLIT_SPECS) - 1 - k) * val_len
        val_start = n_train_main - shift
        val_end = n_dev - shift
        codes = np.full(n_dev, -1, dtype=np.int8)
        codes[:val_start] = 0
        codes[val_start:val_end] = 1
        specs[spec] = codes
    return specs


def build_windows(split_codes, input_valid, label_base, supervised):
    """Windows for one split spec.

    A window ending at e is usable when e-23..e all belong to the same
    split s. Node n / horizon h is a supervised target when
      * n is a supervised node,
      * n has complete inputs for all 24 hours,
      * label_base[e, n, h] (pm(e) and pm(e+h) both observed),
      * e+h is still inside split s (labels never cross a boundary).
    Windows with zero supervised targets are dropped.
    """
    T = len(split_codes)
    W = C.WINDOW_LENGTH
    ends, codes, masks = [], [], []
    for e in range(W - 1, T):
        s = split_codes[e]
        if s < 0:
            continue
        if not np.all(split_codes[e - W + 1:e + 1] == s):
            continue
        seq_valid = input_valid[e - W + 1:e + 1].all(axis=0)
        mask = np.zeros(label_base.shape[1:], dtype=bool)
        for hi, h in enumerate(C.HORIZONS):
            if e + h >= T or split_codes[e + h] != s:
                continue
            mask[:, hi] = label_base[e, :, hi] & seq_valid & supervised
        if mask.any():
            ends.append(e)
            codes.append(s)
            masks.append(mask)
    return (
        np.asarray(ends, dtype=np.int32),
        np.asarray(codes, dtype=np.int8),
        np.asarray(masks, dtype=bool),
    )


def main():
    C.GNN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    checks = []

    g = np.load(C.GLOBAL_ARRAYS_FILE)
    global_nodes = pd.read_csv(C.GLOBAL_NODE_ORDER_FILE)
    global_edges = pd.read_csv(C.GLOBAL_EDGE_ORDER_FILE)
    policy_nodes, policy_splits = _load_policy()
    static_edges = pd.read_csv(C.STATIC_EDGE_FILE)

    timestamps = pd.to_datetime(g["timestamps"])
    feature_names = [str(x) for x in g["feature_names"]]
    _check(checks, "feature_order_matches_protocol",
           tuple(feature_names) == C.FEATURE_NAMES, str(feature_names))
    _check(checks, "global_index_hourly_contiguous",
           bool((np.diff(timestamps.values) ==
                 np.timedelta64(1, "h")).all()))
    _check(checks, "global_max_timestamp_le_cutoff",
           timestamps.max() <= pd.Timestamp(C.CUTOFF),
           f"max={timestamps.max()} cutoff={C.CUTOFF}")

    # ---------------- era: Policy-B train + validation ONLY -------------
    dev_start = policy_splits.loc["train", "start_timestamp"]
    train_end = policy_splits.loc["train", "end_timestamp"]
    dev_end = policy_splits.loc["validation", "end_timestamp"]
    dev_idx = np.flatnonzero((timestamps >= dev_start) &
                             (timestamps <= dev_end))
    ts = timestamps[dev_idx]
    n_dev = len(dev_idx)
    n_train_main = int(((ts >= dev_start) & (ts <= train_end)).sum())
    _check(checks, "dev_era_contiguous",
           bool((np.diff(dev_idx) == 1).all()))
    _check(checks, "policyB_train_timestamps_3819", n_train_main == 3819,
           str(n_train_main))
    _check(checks, "policyB_validation_timestamps_818",
           n_dev - n_train_main == 818, str(n_dev - n_train_main))
    test_start = policy_splits.loc["test", "start_timestamp"]
    _check(checks, "no_T1_timestamp_in_dev_arrays",
           ts.max() < test_start,
           f"dev_end={ts.max()} T1_start={test_start}")

    # ---------------- nodes ---------------------------------------------
    pos = global_nodes.set_index("node_id")["node_position"]
    ctx_ids = policy_nodes["node_id"].astype(int).to_numpy()
    ctx_pos = pos.loc[ctx_ids].to_numpy()
    _check(checks, "context_nodes_41",
           len(ctx_ids) == C.EXPECTED_CONTEXT_NODES, str(len(ctx_ids)))

    # ---------------- features + quality rules --------------------------
    feats = g["node_features"][dev_idx][:, ctx_pos, :].astype(np.float32)
    raw_pm = feats[:, :, C.PM_FEATURE_INDEX].copy()
    clean_pm, range_mask, stuck_mask = apply_quality_rules(raw_pm)
    feats[:, :, C.PM_FEATURE_INDEX] = clean_pm
    observed = np.isfinite(feats)
    input_valid = observed.all(axis=2)

    # supervised nodes: nodes with >= 1 valid h=1 target in the frozen
    # Policy-B train split (recomputed here, then checked against docs).
    pm = feats[:, :, C.PM_FEATURE_INDEX]
    T, N = pm.shape
    H = len(C.HORIZONS)
    residual = np.full((T, N, H), np.nan, dtype=np.float32)
    label_base = np.zeros((T, N, H), dtype=bool)
    for hi, h in enumerate(C.HORIZONS):
        residual[:T - h, :, hi] = pm[h:] - pm[:T - h]
        label_base[:T - h, :, hi] = (
            np.isfinite(pm[h:]) & np.isfinite(pm[:T - h])
        )
    main_codes = build_split_codes(n_dev, n_train_main)[C.MAIN_SPEC]
    _, _, m_tr = build_windows(
        np.where(main_codes == 0, 0, -1).astype(np.int8),
        input_valid, label_base, np.ones(N, dtype=bool),
    )
    train_h1_counts = m_tr[:, :, C.HORIZONS.index(1)].sum(axis=0)
    supervised = train_h1_counts > 0
    names = policy_nodes["dataset_name"].tolist()
    zero_train = sorted(n for n, s in zip(names, supervised) if not s)
    _check(checks, "supervised_nodes_39",
           int(supervised.sum()) == C.EXPECTED_SUPERVISED_NODES,
           str(int(supervised.sum())))
    _check(checks, "zero_train_nodes_match_documented",
           tuple(zero_train) == C.DOCUMENTED_ZERO_TRAIN_NODES,
           "; ".join(zero_train))

    # ---------------- edges ---------------------------------------------
    gpos = {(int(r.source_node_id), int(r.target_node_id)):
            int(r.edge_position) for r in global_edges.itertuples()}
    ctx_set = set(ctx_ids.tolist())
    pol_edges = global_edges[
        global_edges["source_node_id"].isin(ctx_set) &
        global_edges["target_node_id"].isin(ctx_set)
    ].sort_values(["source_node_id", "target_node_id"]).reset_index(
        drop=True)
    _check(checks, "policy_edges_204",
           len(pol_edges) == C.EXPECTED_POLICY_EDGES, str(len(pol_edges)))
    id_to_ctx = {nid: k for k, nid in enumerate(ctx_ids)}
    src = pol_edges["source_node_id"].map(id_to_ctx).to_numpy()
    dst = pol_edges["target_node_id"].map(id_to_ctx).to_numpy()
    e_glob = np.array([gpos[(int(a), int(b))] for a, b in zip(
        pol_edges["source_node_id"], pol_edges["target_node_id"])])
    edge_dynamic = g["edge_weights"][dev_idx][:, e_glob].astype(np.float32)

    dist = static_edges.set_index(
        ["source_node_id", "target_node_id"])["distance_km"]
    bearing = static_edges.set_index(
        ["source_node_id", "target_node_id"])["bearing_deg"]
    keys = list(zip(pol_edges["source_node_id"].astype(int),
                    pol_edges["target_node_id"].astype(int)))
    d_km = np.array([dist.loc[k] for k in keys], dtype=np.float32)
    b_deg = np.array([bearing.loc[k] for k in keys], dtype=np.float32)
    # lambda: identical definition to stage 05 (median over all
    # static candidate edges) so both graph variants share it.
    lambda_km = float(static_edges["distance_km"].median())
    edge_static = np.exp(-d_km / lambda_km).astype(np.float32)
    _check(checks, "lambda_matches_documented_1.93km",
           abs(lambda_km - 1.930) < 0.01, f"{lambda_km:.4f}")
    edge_valid = input_valid[:, src] & input_valid[:, dst]
    _check(checks, "dynamic_weights_in_unit_interval",
           bool(np.nanmin(edge_dynamic) >= 0 and
                np.nanmax(edge_dynamic) < 1))
    reverse = set(zip(src.tolist(), dst.tolist()))
    _check(checks, "edges_symmetric_candidates",
           all((b, a) in reverse for a, b in reverse))

    in_degree = np.bincount(dst, minlength=N)
    out_degree = np.bincount(src, minlength=N)
    pd.DataFrame({
        "context_position": np.arange(N),
        "node_id": ctx_ids,
        "dataset_name": names,
        "supervised": supervised,
        "in_degree": in_degree,
        "out_degree": out_degree,
    }).to_csv(C.GNN_DEGREE_FILE, index=False)
    _check(checks, "no_isolated_context_nodes",
           bool((in_degree > 0).all()),
           f"min_in_degree={in_degree.min()}")

    # ---------------- label correctness checks --------------------------
    rng = np.random.default_rng(0)
    ok = True
    for hi, h in enumerate(C.HORIZONS):
        t_s = rng.integers(0, T - h, 2000)
        n_s = rng.integers(0, N, 2000)
        lab = residual[t_s, n_s, hi]
        ref = pm[t_s + h, n_s] - pm[t_s, n_s]
        both = np.isfinite(lab) & np.isfinite(ref)
        ok &= bool(np.allclose(lab[both], ref[both]))
        ok &= bool((np.isfinite(lab) == label_base[t_s, n_s, hi]).all())
        delta = ts[h:] - ts[:-h]
        ok &= bool((delta == pd.Timedelta(hours=h)).all())
    _check(checks, "labels_equal_pm_t_plus_h_minus_pm_t", ok)

    # ---------------- windows per split spec ----------------------------
    split_codes = build_split_codes(n_dev, n_train_main)
    window_arrays = {}
    spec_rows = []
    summary_rows = []
    for spec, codes in split_codes.items():
        ends, scodes, masks = build_windows(
            codes, input_valid, label_base, supervised)
        window_arrays[f"{spec}__end_idx"] = ends
        window_arrays[f"{spec}__split"] = scodes
        window_arrays[f"{spec}__target_mask"] = masks
        window_arrays[f"{spec}__codes"] = codes
        # checks per spec
        no_cross = all(
            np.all(codes[e - C.WINDOW_LENGTH + 1:e + 1] == s)
            for e, s in zip(ends, scodes))
        label_inside = True
        history_ok = True
        for w, (e, s) in enumerate(zip(ends, scodes)):
            seq_valid = input_valid[e - C.WINDOW_LENGTH + 1:e + 1].all(0)
            for hi, h in enumerate(C.HORIZONS):
                if masks[w, :, hi].any():
                    label_inside &= bool(codes[e + h] == s)
                    history_ok &= bool(seq_valid[masks[w, :, hi]].all())
        _check(checks, f"{spec}_no_window_crosses_split", no_cross)
        _check(checks, f"{spec}_labels_inside_window_split", label_inside)
        _check(checks, f"{spec}_targets_have_complete_24h_history",
               history_ok)
        _check(checks, f"{spec}_zero_train_nodes_never_targets",
               not masks[:, ~supervised, :].any())
        for split_name, code in SPLIT_CODE.items():
            idx = np.flatnonzero(codes == code)
            spec_rows.append({
                "split_spec": spec,
                "split": split_name,
                "start_timestamp": ts[idx[0]],
                "end_timestamp": ts[idx[-1]],
                "timestamps": len(idx),
            })
            sel = scodes == code
            row = {"split_spec": spec, "split": split_name,
                   "windows": int(sel.sum())}
            for hi, h in enumerate(C.HORIZONS):
                row[f"targets_h{h}"] = int(masks[sel, :, hi].sum())
            row["targets_all_horizons"] = int(
                masks[sel].all(axis=2).sum())
            summary_rows.append(row)

    # fold_3 must reproduce the frozen Policy-B train/validation windows
    # at h=1 under the frozen definition (any-target at h=1).
    f3 = window_arrays[f"{C.MAIN_SPEC}__target_mask"]
    f3s = window_arrays[f"{C.MAIN_SPEC}__split"]
    logger.info(
        "fold_3 windows with >=1 h=1 target: train=%d validation=%d "
        "(frozen Policy-B documented: 3691 / 718; quality rules may "
        "remove a few)" % (
            int(f3[f3s == 0, :, 0].any(axis=1).sum()),
            int(f3[f3s == 1, :, 0].any(axis=1).sum())))

    # ---------------- save ----------------------------------------------
    np.savez_compressed(
        C.GNN_ARRAYS_FILE,
        timestamps=ts.values.astype("datetime64[ns]"),
        node_ids=ctx_ids.astype(np.int32),
        supervised_node_mask=supervised,
        feature_names=np.array(C.FEATURE_NAMES),
        horizons=np.array(C.HORIZONS, dtype=np.int32),
        node_features=feats,
        observed=observed,
        input_valid=input_valid,
        pm=pm.astype(np.float32),
        residual=residual,
        label_base=label_base,
        edge_src=src.astype(np.int64),
        edge_dst=dst.astype(np.int64),
        edge_dynamic=edge_dynamic,
        edge_static=edge_static,
        edge_valid=edge_valid,
        edge_distance_km=d_km,
        edge_bearing_deg=b_deg,
        lambda_km=np.float32(lambda_km),
    )
    np.savez_compressed(C.GNN_WINDOWS_FILE, **window_arrays)
    pd.DataFrame({
        "context_position": np.arange(N),
        "node_id": ctx_ids,
        "dataset_name": names,
        "supervised": supervised,
        "train_h1_targets_fold3": train_h1_counts,
    }).to_csv(C.GNN_NODE_FILE, index=False)
    pd.DataFrame({
        "edge_position": np.arange(len(src)),
        "source_position": src,
        "target_position": dst,
        "source_node_id": pol_edges["source_node_id"],
        "target_node_id": pol_edges["target_node_id"],
        "distance_km": d_km,
        "bearing_deg": b_deg,
        "static_weight": edge_static,
    }).to_csv(C.GNN_EDGE_FILE, index=False)
    pd.DataFrame(spec_rows).to_csv(C.GNN_SPLIT_SPEC_FILE, index=False)
    pd.DataFrame(summary_rows).to_csv(C.GNN_SUMMARY_FILE, index=False)
    pd.DataFrame({
        "dataset_name": names,
        "range_flags": range_mask.sum(axis=0),
        "stuck_flags": stuck_mask.sum(axis=0),
        "observed_pm_before_rules": np.isfinite(raw_pm).sum(axis=0),
    }).to_csv(C.GNN_QC_FILE, index=False)
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(C.GNN_VALIDATION_FILE, index=False)

    logger.info(f"Dev era {ts.min()} -> {ts.max()} ({n_dev} timestamps)")
    logger.info(f"Quality flags: range={int(range_mask.sum())}, "
                f"stuck={int(stuck_mask.sum())}")
    for row in summary_rows:
        logger.info(str(row))
    failed = checks_df[~checks_df["passed"]]
    if len(failed):
        raise RuntimeError(
            f"{len(failed)} dataset validation checks failed:\n{failed}")
    logger.info(f"All {len(checks_df)} dataset checks passed.")


if __name__ == "__main__":
    main()
