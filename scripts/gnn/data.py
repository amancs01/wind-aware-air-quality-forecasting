"""Window datasets for the GAT-GRU variants.

For window w ending at e the model receives, for hours e-23..e only:
  x        (24, N, 22)  scaled features (NaN -> 0) + observed flags
  edge_w   (24, E)      edge attribute (wind-dynamic or static)
  edge_ok  (24, E)      both endpoints input-valid at that hour
and the targets
  y        (N, H)       scaled residual at end_idx (0 where masked)
  y_mask   (N, H)       supervised target mask
  pm_t     (N,)         pm(e), used to reconstruct absolute PM2.5
Nothing at index > e is ever read (enforced by tests).
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from gnn import constants as C

GRAPH_MODES = ("wind_dynamic", "static_distance", "no_graph")


class GraphWindowDataset(Dataset):

    def __init__(self, arrays, windows, spec, split_code, graph_mode,
                 input_scaler, target_scaler):
        if graph_mode not in GRAPH_MODES:
            raise ValueError(graph_mode)
        self.graph_mode = graph_mode
        sel = windows[f"{spec}__split"] == split_code
        self.end_idx = windows[f"{spec}__end_idx"][sel]
        self.target_mask = windows[f"{spec}__target_mask"][sel]

        feats = input_scaler.transform(arrays["node_features"])
        observed = arrays["observed"]
        feats = np.where(observed, feats, 0.0).astype(np.float32)
        self.x_all = np.concatenate(
            [feats, observed.astype(np.float32)], axis=2)
        T = feats.shape[0]
        E = arrays["edge_src"].shape[0]
        if graph_mode == "wind_dynamic":
            self.edge_all = np.nan_to_num(
                arrays["edge_dynamic"]).astype(np.float32)
        else:
            # static (and unused for no_graph): fixed distance weights
            self.edge_all = np.broadcast_to(
                arrays["edge_static"][None, :], (T, E)
            ).astype(np.float32)
        self.edge_ok_all = arrays["edge_valid"].astype(bool)

        res = arrays["residual"]
        H = res.shape[2]
        y = np.zeros((len(self.end_idx), res.shape[1], H), np.float32)
        for hi in range(H):
            r = res[self.end_idx, :, hi]
            r = np.where(np.isfinite(r), r, 0.0)
            y[:, :, hi] = (r - target_scaler.mean_[hi]) / \
                target_scaler.scale_[hi]
        self.y = np.where(self.target_mask, y, 0.0).astype(np.float32)
        self.pm_t = np.nan_to_num(arrays["pm"][self.end_idx]).astype(
            np.float32)

    def __len__(self):
        return len(self.end_idx)

    def __getitem__(self, i):
        e = int(self.end_idx[i])
        s = e - C.WINDOW_LENGTH + 1
        return (
            torch.from_numpy(self.x_all[s:e + 1]),
            torch.from_numpy(self.edge_all[s:e + 1]),
            torch.from_numpy(self.edge_ok_all[s:e + 1]),
            torch.from_numpy(self.y[i]),
            torch.from_numpy(self.target_mask[i]),
            torch.from_numpy(self.pm_t[i]),
            torch.tensor(i),
        )
