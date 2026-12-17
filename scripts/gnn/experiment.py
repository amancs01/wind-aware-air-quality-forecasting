"""Experiment orchestration (development data only).

Subcommands
  select   hyper-parameter search for a graph mode on development
           folds fold_1..fold_3 (one seed per trial, 6 h val RMSE,
           averaged across folds). Equal grid/budget for every mode.
  seeds    train the selected configuration with five seeds on the
           frozen Policy-B train/validation split (fold_3).
  evaluate pooled validation metrics (all horizons), seed summaries,
           and paired block-bootstrap comparisons between variants.

The Policy-B test period (T1) and the post-cutoff period (T2) are not
part of the development dataset and are never touched here.
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from gnn import constants as C
from gnn.metrics import holm_adjust, paired_block_bootstrap, summarize
from gnn.train import TrainConfig, train_run
from logger import logger

# Small, equal grid for every graph mode (time-boxed study).
GRID = {
    "dim": [32, 64],
    "lr": [1e-3, 3e-4],
    "dropout": [0.1],
}
SELECT_SEED = 0
SELECT_DIR = C.GNN_RESULTS_DIR / "selection"
SEEDS_DIR = C.GNN_RESULTS_DIR / "seeds"
EVAL_DIR = C.GNN_RESULTS_DIR / "evaluation"


def grid_configs(base):
    keys = list(GRID)
    for values in itertools.product(*(GRID[k] for k in keys)):
        kw = dict(zip(keys, values))
        kw["hidden"] = kw["dim"]
        yield replace(base, **kw)


def _job(args):
    mode, spec, seed, cfg_dict, out_dir, threads = args
    from pathlib import Path
    cfg = TrainConfig(**cfg_dict)
    result, _ = train_run(mode, spec, seed, cfg, Path(out_dir),
                          save_predictions=False, num_threads=threads)
    return result


def select(mode, workers, base=TrainConfig()):
    jobs = []
    for cfg in grid_configs(base):
        for spec in C.SPLIT_SPECS:
            out = SELECT_DIR / mode / cfg.tag() / spec
            if (out / "result.json").exists():
                continue
            jobs.append((mode, spec, SELECT_SEED, asdict(cfg), str(out),
                         max(1, 8 // workers)))
    logger.info(f"select {mode}: {len(jobs)} runs to do")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_job, jobs))
    rows = []
    for f in (SELECT_DIR / mode).glob("*/*/result.json"):
        rows.append(json.loads(f.read_text()))
    df = pd.DataFrame(rows)
    table = df.groupby("config").agg(
        folds=("split_spec", "nunique"),
        mean_val_rmse_h6=("val_rmse_h6", "mean"),
        std_val_rmse_h6=("val_rmse_h6", "std"),
        mean_best_epoch=("best_epoch", "mean"),
    ).reset_index().sort_values("mean_val_rmse_h6")
    table.to_csv(SELECT_DIR / f"{mode}_selection.csv", index=False)
    best_tag = table.iloc[0]["config"]
    best_row = df[df["config"] == best_tag].iloc[0]
    best_cfg = {k[4:]: best_row[k] for k in df.columns
                if k.startswith("cfg_")}
    (SELECT_DIR / f"{mode}_selected.json").write_text(
        json.dumps({"config": best_tag, "params": best_cfg,
                    "criterion": "mean fold_1..3 validation RMSE @6h"},
                   indent=2, default=float))
    logger.info(f"selected {mode}: {best_tag}\n{table}")
    return best_cfg


def load_selected(mode):
    sel = json.loads((SELECT_DIR / f"{mode}_selected.json").read_text())
    p = sel["params"]
    ints = {"dim", "heads", "hidden", "gru_layers", "batch_size",
            "max_epochs", "patience"}
    return TrainConfig(**{k: (int(v) if k in ints else float(v))
                          for k, v in p.items()})


def _seed_job(args):
    mode, seed, cfg_dict, out_dir, threads = args
    from pathlib import Path
    result, _ = train_run(mode, C.MAIN_SPEC, seed, TrainConfig(**cfg_dict),
                          Path(out_dir), save_predictions=True,
                          num_threads=threads)
    return result


def seeds(mode, workers, cfg=None):
    cfg = cfg or load_selected(mode)
    jobs = []
    for seed in C.SEEDS:
        out = SEEDS_DIR / mode / f"seed_{seed}"
        if (out / "result.json").exists():
            continue
        jobs.append((mode, seed, asdict(cfg), str(out),
                     max(1, 8 // workers)))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_seed_job, jobs))


def _load_seed_predictions(mode):
    frames = []
    for seed in C.SEEDS:
        f = SEEDS_DIR / mode / f"seed_{seed}" / "val_predictions.csv.gz"
        if f.exists():
            frames.append(pd.read_csv(f, parse_dates=["end_timestamp"]))
    return pd.concat(frames) if frames else None


def seed_mean_predictions(pred):
    keys = ["window_end_idx", "end_timestamp", "node_position",
            "horizon"]
    agg = pred.groupby(keys).agg(
        pm_t=("pm_t", "first"), y_true=("y_true", "first"),
        diurnal_ref=("diurnal_ref", "first"),
        y_pred=("y_pred", "mean")).reset_index()
    return agg


def _archive_evaluation():
    """Copy existing evaluation outputs aside before they are rewritten."""
    import shutil
    from datetime import datetime
    if not EVAL_DIR.exists() or not any(EVAL_DIR.iterdir()):
        return
    dest = (C.GNN_RESULTS_DIR / "archive" /
            f"evaluation_{datetime.now():%Y%m%d_%H%M%S}")
    shutil.copytree(EVAL_DIR, dest)
    logger.info(f"archived previous evaluation to {dest}")


def evaluate():
    _archive_evaluation()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    per_seed_rows, pooled_rows, mean_preds = [], [], {}
    for mode in ("wind_dynamic", "static_distance", "no_graph"):
        pred = _load_seed_predictions(mode)
        if pred is None:
            continue
        for seed, df in pred.groupby("seed"):
            s = summarize(df)
            s.insert(0, "seed", seed)
            s.insert(0, "graph_mode", mode)
            per_seed_rows.append(s)
        mp = seed_mean_predictions(pred)
        mean_preds[mode] = mp
        mp.to_csv(EVAL_DIR /
                  f"validation_predictions_seed_ensemble_{mode}.csv.gz",
                  index=False, compression="gzip")
        s = summarize(mp)
        s.insert(0, "graph_mode", mode)
        pooled_rows.append(s)
    per_seed = pd.concat(per_seed_rows)
    per_seed.to_csv(EVAL_DIR / "validation_metrics_per_seed.csv",
                    index=False)
    seed_stats = per_seed.groupby(["graph_mode", "horizon"]).agg(
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
        mae_mean=("mae", "mean"), mae_std=("mae", "std"),
        bias_mean=("bias", "mean"), r2_mean=("r2", "mean"),
        skill_mean=("skill_vs_persistence", "mean"),
        persistence_rmse=("persistence_rmse", "first"),
        diurnal_rmse=("diurnal_persistence_rmse", "first"),
        n=("n", "first"), seeds=("seed", "nunique")).reset_index()
    seed_stats.to_csv(EVAL_DIR / "validation_metrics_seed_summary.csv",
                      index=False)
    pd.concat(pooled_rows).to_csv(
        EVAL_DIR / "validation_metrics_seed_ensemble.csv", index=False)

    comparisons = []
    pairs = [("wind_dynamic", "no_graph"),
             ("wind_dynamic", "static_distance"),
             ("static_distance", "no_graph")]
    for a, b in pairs:
        if a not in mean_preds or b not in mean_preds:
            continue
        for h in C.HORIZONS:
            pa = mean_preds[a][mean_preds[a].horizon == h]
            pb = mean_preds[b][mean_preds[b].horizon == h]
            r = paired_block_bootstrap(pa, pb)
            comparisons.append({"model_a": a, "model_b": b, "horizon": h,
                                **r})
    for mode, mp in mean_preds.items():
        for h in C.HORIZONS:
            pa = mp[mp.horizon == h]
            for ref, col in (("persistence", "pm_t"),
                             ("diurnal_persistence", "diurnal_ref")):
                if ref == "diurnal_persistence" and h == 24:
                    continue  # identical to persistence at 24 h
                comparisons.append({
                    "model_a": mode, "model_b": ref, "horizon": h,
                    **paired_block_bootstrap(pa, pa.assign(y_pred=pa[col]))})
    comp = pd.DataFrame(comparisons)
    # Protocol hypotheses at the primary horizon, Holm-adjusted together.
    # On validation data this is descriptive; the decision rule itself
    # applies to the frozen T1/T2 scoring.
    hyp = {("static_distance", "no_graph"): "H1",
           ("wind_dynamic", "static_distance"): "H2"}
    comp["hypothesis"] = [
        hyp.get((a, b), "") if h == C.PRIMARY_HORIZON else ""
        for a, b, h in zip(comp.model_a, comp.model_b, comp.horizon)]
    sel = comp["hypothesis"] != ""
    comp["p_holm"] = np.nan
    if sel.any():
        comp.loc[sel, "p_holm"] = holm_adjust(comp.loc[sel, "p_boot"])
    comp.to_csv(EVAL_DIR / "validation_paired_comparisons.csv",
                index=False)
    logger.info(f"\n{seed_stats}\n{comp}")
    return seed_stats, comp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["select", "seeds", "evaluate"])
    p.add_argument("--mode", default="wind_dynamic",
                   choices=["wind_dynamic", "static_distance", "no_graph"])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.command == "select":
        select(a.mode, a.workers)
    elif a.command == "seeds":
        seeds(a.mode, a.workers)
    else:
        evaluate()


if __name__ == "__main__":
    main()
