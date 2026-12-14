"""Training / validation for one GAT-GRU run (variant x split x seed).

* Loss: masked MSE on scaled residuals; each horizon's loss is the mean
  over its valid targets, and horizons are weighted equally.
* Early stopping and model selection use the 6 h validation RMSE on
  absolute PM2.5 (protocol primary horizon). Validation data of the
  split spec is the ONLY data used for these decisions.
* Every source of randomness (python, numpy, torch, DataLoader
  shuffling) is seeded from the run seed.
"""

import json
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from gnn import constants as C
from gnn.data import GraphWindowDataset
from gnn.metrics import regression_metrics
from gnn.model import GATGRU
from gnn.scaling import fit_scalers, save_scalers
from logger import logger


@dataclass
class TrainConfig:
    dim: int = 64
    heads: int = 4
    hidden: int = 64
    gru_layers: int = 1
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 32
    max_epochs: int = 40
    patience: int = 6
    grad_clip: float = 1.0

    def tag(self):
        return (f"d{self.dim}_h{self.hidden}_hd{self.heads}"
                f"_l{self.gru_layers}_do{self.dropout}_lr{self.lr}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_data():
    arrays = dict(np.load(C.GNN_ARRAYS_FILE))
    windows = dict(np.load(C.GNN_WINDOWS_FILE))
    return arrays, windows


def masked_loss(pred, y, mask):
    per_h = []
    for hi in range(y.shape[-1]):
        m = mask[..., hi]
        if m.any():
            per_h.append(((pred[..., hi] - y[..., hi]) ** 2)[m].mean())
    return torch.stack(per_h).mean()


@torch.no_grad()
def predict(model, dataset, target_scaler, batch_size=64):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    out = np.zeros(dataset.y.shape, np.float32)
    for x, ew, eok, _, _, _, idx in loader:
        out[idx.numpy()] = model(x, ew, eok).numpy()
    residual = out * target_scaler.scale_[None, None, :] + \
        target_scaler.mean_[None, None, :]
    return residual.astype(np.float32)


def predictions_frame(dataset, residual_pred, arrays, meta):
    """Long table of every supervised target (absolute PM2.5)."""
    ts = pd.to_datetime(arrays["timestamps"])
    pm = arrays["pm"]
    rows = []
    w_idx, n_idx, h_idx = np.nonzero(dataset.target_mask)
    e = dataset.end_idx[w_idx]
    horizons = np.array(C.HORIZONS)[h_idx]
    pm_t = pm[e, n_idx]
    y_true = pm[e + horizons, n_idx]
    y_pred = pm_t + residual_pred[w_idx, n_idx, h_idx]
    diurnal = pm[e + horizons - 24, n_idx]  # inside the input window
    df = pd.DataFrame({
        **{k: v for k, v in meta.items()},
        "window_end_idx": e,
        "end_timestamp": ts[e],
        "node_position": n_idx,
        "horizon": horizons,
        "pm_t": pm_t,
        "y_true": y_true,
        "y_pred": y_pred,
        "diurnal_ref": diurnal,
    })
    if not np.isfinite(df[["pm_t", "y_true", "y_pred"]].values).all():
        raise ValueError("non-finite values in supervised predictions")
    return df


def rmse_at_primary(dataset, residual_pred, arrays):
    hi = C.PRIMARY_HORIZON_INDEX
    m = dataset.target_mask[:, :, hi]
    e = np.repeat(dataset.end_idx[:, None], m.shape[1], 1)[m]
    n = np.nonzero(m)[1]
    pm = arrays["pm"]
    y_true = pm[e + C.PRIMARY_HORIZON, n]
    y_pred = pm[e, n] + residual_pred[:, :, hi][m]
    return regression_metrics(y_true, y_pred)["rmse"]


def train_run(graph_mode, spec, seed, cfg, out_dir, arrays=None,
              windows=None, save_predictions=True, num_threads=None):
    if num_threads:
        torch.set_num_threads(num_threads)
    if arrays is None:
        arrays, windows = load_data()
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    input_scaler, target_scaler = fit_scalers(arrays, windows, spec)
    train_ds = GraphWindowDataset(arrays, windows, spec, 0, graph_mode,
                                  input_scaler, target_scaler)
    val_ds = GraphWindowDataset(arrays, windows, spec, 1, graph_mode,
                                input_scaler, target_scaler)

    N = arrays["node_features"].shape[1]
    model = GATGRU(N, arrays["edge_src"], arrays["edge_dst"],
                   in_features=train_ds.x_all.shape[2], dim=cfg.dim,
                   heads=cfg.heads, hidden=cfg.hidden,
                   gru_layers=cfg.gru_layers, horizons=len(C.HORIZONS),
                   dropout=cfg.dropout, graph_mode=graph_mode)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                        generator=gen)

    best = (float("inf"), None, 0)
    history = []
    bad = 0
    t0 = time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        losses = []
        for x, ew, eok, y, m, _, _ in loader:
            opt.zero_grad()
            loss = masked_loss(model(x, ew, eok), y, m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           cfg.grad_clip)
            opt.step()
            losses.append(loss.item())
        val_res = predict(model, val_ds, target_scaler)
        val_rmse6 = rmse_at_primary(val_ds, val_res, arrays)
        history.append({"epoch": epoch,
                        "train_loss": float(np.mean(losses)),
                        "val_rmse_h6": val_rmse6,
                        "elapsed_s": time.time() - t0})
        if val_rmse6 < best[0] - 1e-6:
            best = (val_rmse6, {k: v.clone() for k, v in
                                model.state_dict().items()}, epoch)
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    model.load_state_dict(best[1])
    val_res = predict(model, val_ds, target_scaler)
    meta = {"model": "GAT-GRU" if graph_mode != "no_graph" else
            "GRU-matched", "graph_mode": graph_mode, "split_spec": spec,
            "split": "validation", "seed": seed, "config": cfg.tag()}
    pred = predictions_frame(val_ds, val_res, arrays, meta)

    result = {
        **meta,
        "best_epoch": best[2],
        "epochs_run": len(history),
        "val_rmse_h6": best[0],
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "params": int(sum(p.numel() for p in model.parameters())),
        "train_seconds": time.time() - t0,
        **{f"cfg_{k}": v for k, v in asdict(cfg).items()},
    }
    for h in C.HORIZONS:
        sub = pred[pred["horizon"] == h]
        result[f"val_rmse_h{h}"] = regression_metrics(
            sub["y_true"], sub["y_pred"])["rmse"]

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    with open(out_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    save_scalers(out_dir / "scalers.json", input_scaler, target_scaler,
                 {"split_spec": spec, "fit_split": "train"})
    if save_predictions:
        pred.to_csv(out_dir / "val_predictions.csv.gz", index=False,
                    compression="gzip")
        torch.save(model.state_dict(), out_dir / "model.pt")
    logger.info(
        f"{graph_mode} {spec} seed={seed} {cfg.tag()}: best epoch "
        f"{best[2]}, val RMSE h6 {best[0]:.3f} "
        f"({time.time() - t0:.0f}s)")
    return result, pred
