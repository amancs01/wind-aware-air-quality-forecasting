"""Leakage-safe scaling fitted on training data only.

Input scaler: per-feature nan-aware mean/std over all context nodes at
the unique timestamps of the fit split (pooled across nodes, so the
two context-only nodes without training targets are still scaled).
Target scalers: one per horizon, over the unique (end_idx, node)
training labels selected by the window target mask.
"""

import json

import numpy as np


class MaskedStandardScaler:

    def __init__(self, mean=None, scale=None):
        self.mean_ = None if mean is None else np.asarray(mean, np.float64)
        self.scale_ = None if scale is None else np.asarray(scale,
                                                            np.float64)

    def fit(self, values):
        values = np.asarray(values, dtype=np.float64)
        values = values.reshape(-1, values.shape[-1])
        self.mean_ = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)
        std[~np.isfinite(std) | (std == 0)] = 1.0
        self.scale_ = std
        return self

    def transform(self, values):
        return ((np.asarray(values, np.float64) - self.mean_) /
                self.scale_).astype(np.float32)

    def inverse_transform(self, values):
        return (np.asarray(values, np.float64) * self.scale_ +
                self.mean_).astype(np.float32)

    def to_dict(self):
        return {"mean": self.mean_.tolist(), "scale": self.scale_.tolist()}


def fit_scalers(arrays, windows, spec):
    """Fit input + per-horizon target scalers on the train split only."""
    codes = windows[f"{spec}__codes"]
    train_t = np.flatnonzero(codes == 0)
    input_scaler = MaskedStandardScaler().fit(
        arrays["node_features"][train_t])

    ends = windows[f"{spec}__end_idx"]
    split = windows[f"{spec}__split"]
    masks = windows[f"{spec}__target_mask"]
    tr = split == 0
    residual = arrays["residual"]
    H = residual.shape[2]
    t_mean, t_scale = [], []
    for hi in range(H):
        vals = residual[ends[tr]][:, :, hi][masks[tr][:, :, hi]]
        m = float(np.mean(vals))
        s = float(np.std(vals)) or 1.0
        t_mean.append(m)
        t_scale.append(s)
    target_scaler = MaskedStandardScaler(np.array(t_mean),
                                         np.array(t_scale))
    return input_scaler, target_scaler


def save_scalers(path, input_scaler, target_scaler, meta):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "input": input_scaler.to_dict(),
            "target": target_scaler.to_dict(),
            **meta,
        }, f, indent=2)
