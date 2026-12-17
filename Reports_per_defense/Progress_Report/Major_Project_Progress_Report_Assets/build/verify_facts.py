"""Collect and verify every number used in the progress report.

Reads ONLY development-era artifacts (training/validation arrays, saved
experiment outputs, logs). It never opens test-split or post-cutoff
observation files. Writes facts.json plus tidy CSVs into ../data/.
Run from anywhere with the worktree venv:
    .venv/Scripts/python.exe <this file>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]          # worktree root
sys.path.insert(0, str(ROOT / "scripts"))
from gnn import constants as C                     # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(exist_ok=True)
R = ROOT / "results" / "gat_gru"
D = ROOT / "data" / "processed" / "graph" / "policy_b_multihorizon"
MODES = ("wind_dynamic", "static_distance", "no_graph")
facts = {}

# ---- graph and dataset ---------------------------------------------------
facts["graph"] = json.loads((R / "diagnostics" / "graph_summary.json").read_text())
facts["split_specs"] = pd.read_csv(D / "split_specs.csv").to_dict("records")
facts["dataset_summary"] = pd.read_csv(D / "dataset_summary.csv").to_dict("records")
val = pd.read_csv(D / "dataset_validation.csv")
facts["dataset_checks"] = {"n": int(len(val)), "passed": int(val["passed"].sum())}
qf = pd.read_csv(D / "quality_flags.csv")
facts["quality_flags"] = {"range": int(qf["range_flags"].sum()),
                          "stuck": int(qf["stuck_flags"].sum())}
nodes = pd.read_csv(D / "node_order.csv")
facts["nodes"] = {"context": int(len(nodes)),
                  "supervised": int(nodes["supervised"].sum()),
                  "context_only": nodes.loc[~nodes["supervised"], "dataset_name"].tolist()}

a = np.load(D / "dev_arrays.npz")
ts = pd.to_datetime(a["timestamps"])
facts["dev_arrays"] = {
    "shape_node_features": list(a["node_features"].shape),
    "first_timestamp": str(ts.min()), "last_timestamp": str(ts.max()),
    "t1_start": "2026-06-07 20:00:00",
    "t1_excluded": bool(ts.max() < pd.Timestamp("2026-06-07 20:00:00")),
    "pm_observed_fraction": float(np.isfinite(a["pm"]).mean()),
    "input_valid_fraction": float(a["input_valid"].mean()),
}
fn = list(a["feature_names"])
wu, wv = a["node_features"][..., fn.index("wind_u")], a["node_features"][..., fn.index("wind_v")]
obs_w = a["observed"][..., fn.index("wind_u")]
facts["dev_arrays"]["wind_observed_fraction"] = float(obs_w.mean())
# distinct wind series among the 41 context nodes (identical where both observed)
groups = []
for n in range(wu.shape[1]):
    for g in groups:
        m = obs_w[:, n] & obs_w[:, g[0]]
        if m.sum() > 100 and np.allclose(wu[m, n], wu[m, g[0]]) and np.allclose(wv[m, n], wv[m, g[0]]):
            g.append(n)
            break
    else:
        groups.append([n])
facts["wind_series"] = {"distinct_among_context_nodes": len(groups),
                        "group_sizes": sorted([len(g) for g in groups], reverse=True)}

# ---- selection -----------------------------------------------------------
sel_rows = []
for m in MODES:
    for f in (R / "selection" / m).glob("*/*/result.json"):
        r = json.loads(f.read_text())
        sel_rows.append({"mode": m, "config": r["config"], "fold": r["split_spec"],
                         "val_rmse_h6": r["val_rmse_h6"], "best_epoch": r["best_epoch"],
                         "epochs_run": r["epochs_run"], "params": r["params"],
                         "train_seconds": r["train_seconds"]})
sel = pd.DataFrame(sel_rows)
sel.to_csv(OUT / "selection_runs.csv", index=False)
facts["selection_runs"] = {m: int((sel["mode"] == m).sum()) for m in MODES}
facts["selected"] = {m: json.loads((R / "selection" / f"{m}_selected.json").read_text())["config"]
                     for m in MODES}
seltab = {m: pd.read_csv(R / "selection" / f"{m}_selection.csv") for m in MODES}
for m, t in seltab.items():
    t.insert(0, "mode", m)
pd.concat(seltab.values()).to_csv(OUT / "selection_summary.csv", index=False)
facts["max_epochs_run_any_selection"] = int(sel["epochs_run"].max())

# ---- seeds ---------------------------------------------------------------
seed_rows = []
for m in MODES:
    for k in C.SEEDS:
        d = R / "seeds" / m / f"seed_{k}"
        r = json.loads((d / "result.json").read_text())
        seed_rows.append({"mode": m, "seed": k, "config": r["config"],
                          "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                          "params": r["params"], "train_seconds": r["train_seconds"],
                          "checkpoint": (d / "model.pt").exists(),
                          "val_rmse_h6_result_json": r["val_rmse_h6"]})
seeds = pd.DataFrame(seed_rows)
seeds.to_csv(OUT / "seed_runs.csv", index=False)
facts["seed_runs"] = {m: int((seeds["mode"] == m).sum()) for m in MODES}
facts["checkpoints"] = int(seeds["checkpoint"].sum())
facts["params"] = seeds.groupby("mode")["params"].first().to_dict()

# ---- evaluation ----------------------------------------------------------
E = R / "evaluation"
per_seed = pd.read_csv(E / "validation_metrics_per_seed.csv")
ens = pd.read_csv(E / "validation_metrics_seed_ensemble.csv")
summ = pd.read_csv(E / "validation_metrics_seed_summary.csv")
comp = pd.read_csv(E / "validation_paired_comparisons.csv")
for name, df in (("per_seed", per_seed), ("ensemble", ens), ("seed_summary", summ),
                 ("paired", comp)):
    df.to_csv(OUT / f"eval_{name}.csv", index=False)

# cross-check: per-seed h6 RMSE in metrics == result.json value
chk = per_seed[per_seed.horizon == 6].merge(
    seeds, left_on=["graph_mode", "seed"], right_on=["mode", "seed"])
facts["per_seed_h6_matches_result_json"] = bool(
    np.allclose(chk["rmse"], chk["val_rmse_h6_result_json"], atol=1e-3))

# identical validation samples across models + recomputed metrics
preds = {m: pd.read_csv(E / f"validation_predictions_seed_ensemble_{m}.csv.gz",
                        parse_dates=["end_timestamp"]) for m in MODES}
keys = ["window_end_idx", "node_position", "horizon"]
k0 = preds["wind_dynamic"].set_index(keys).sort_index()
facts["identical_keys_across_models"] = all(
    preds[m].set_index(keys).sort_index().index.equals(k0.index) for m in MODES)
facts["identical_targets_across_models"] = all(
    np.allclose(preds[m].set_index(keys).sort_index()["y_true"], k0["y_true"]) for m in MODES)
recomp, hi = [], []
for m, p in preds.items():
    for h, g in p.groupby("horizon"):
        rmse = float(np.sqrt(((g.y_pred - g.y_true) ** 2).mean()))
        recomp.append({"mode": m, "horizon": int(h), "n": len(g), "rmse": rmse,
                       "persistence_rmse": float(np.sqrt(((g.pm_t - g.y_true) ** 2).mean())),
                       "diurnal_rmse": float(np.sqrt(((g.diurnal_ref - g.y_true) ** 2).mean()))})
        if h == 6:
            for thr in (55.5,):
                s = g[g.y_true > thr]
                hi.append({"mode": m, "threshold": thr, "n": len(s),
                           "model_rmse": float(np.sqrt(((s.y_pred - s.y_true) ** 2).mean())),
                           "persistence_rmse": float(np.sqrt(((s.pm_t - s.y_true) ** 2).mean())),
                           "diurnal_rmse": float(np.sqrt(((s.diurnal_ref - s.y_true) ** 2).mean())),
                           "model_bias": float((s.y_pred - s.y_true).mean())})
recomp = pd.DataFrame(recomp)
recomp.to_csv(OUT / "recomputed_ensemble_rmse.csv", index=False)
m_ = recomp.merge(ens, left_on=["mode", "horizon"], right_on=["graph_mode", "horizon"])
facts["recomputed_rmse_matches_saved"] = bool(np.allclose(m_["rmse_x"], m_["rmse_y"], atol=1e-6))
pd.DataFrame(hi).to_csv(OUT / "high_pm_h6.csv", index=False)
p6 = preds["wind_dynamic"][preds["wind_dynamic"].horizon == 6]
facts["validation_h6"] = {"nodes_with_targets": int(p6.node_position.nunique()),
                          "first_end": str(p6.end_timestamp.min()),
                          "last_end": str(p6.end_timestamp.max()),
                          "mean_observed": float(p6.y_true.mean()),
                          "zero_observed_all_h": int((preds["wind_dynamic"].y_true == 0).sum()),
                          "day_blocks": int(p6.end_timestamp.dt.floor("D").nunique())}

(OUT / "facts.json").write_text(json.dumps(facts, indent=2, default=str))
print(json.dumps(facts, indent=1, default=str)[:6000])
