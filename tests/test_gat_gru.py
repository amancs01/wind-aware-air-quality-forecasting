"""Correctness and leakage tests for the GAT-GRU pipeline.

Synthetic-data tests run anywhere; tests marked ``needs_data`` run on
the built development dataset when it exists.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from gnn import constants as C  # noqa: E402
from gnn.dataset_builder import build_split_codes, build_windows  # noqa
from gnn.data import GraphWindowDataset  # noqa: E402
from gnn.model import GATGRU  # noqa: E402
from gnn.quality_rules import stuck_flags, range_flags  # noqa: E402
from gnn.scaling import fit_scalers  # noqa: E402
from gnn.train import TrainConfig, set_seed  # noqa: E402

HAVE_DATA = C.GNN_ARRAYS_FILE.exists() and C.GNN_WINDOWS_FILE.exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="dataset not built")


def synthetic(T=200, N=6, seed=0):
    rng = np.random.default_rng(seed)
    feats = rng.normal(size=(T, N, 11)).astype(np.float32)
    feats[:, :, 0] = rng.uniform(5, 80, size=(T, N))
    feats[rng.random((T, N)) < 0.05, 0] = np.nan
    pm = feats[:, :, 0]
    H = len(C.HORIZONS)
    residual = np.full((T, N, H), np.nan, np.float32)
    base = np.zeros((T, N, H), bool)
    for hi, h in enumerate(C.HORIZONS):
        residual[:T - h, :, hi] = pm[h:] - pm[:T - h]
        base[:T - h, :, hi] = np.isfinite(pm[h:]) & np.isfinite(pm[:-h])
    src = np.array([0, 1, 1, 2, 3, 4, 5, 0])
    dst = np.array([1, 0, 2, 1, 4, 3, 0, 5])
    observed = np.isfinite(feats)
    iv = observed.all(2)
    arrays = {
        "node_features": feats, "observed": observed, "input_valid": iv,
        "pm": pm, "residual": residual, "label_base": base,
        "edge_src": src, "edge_dst": dst,
        "edge_dynamic": rng.uniform(0, 0.9, (T, len(src))).astype(
            np.float32),
        "edge_static": rng.uniform(0, 1, len(src)).astype(np.float32),
        "edge_valid": iv[:, src] & iv[:, dst],
    }
    codes = np.zeros(T, np.int8)
    codes[150:] = 1
    sup = np.ones(N, bool)
    sup[-1] = False
    ends, sc, masks = build_windows(codes, iv, base, sup)
    windows = {"s__end_idx": ends, "s__split": sc, "s__target_mask": masks,
               "s__codes": codes}
    return arrays, windows, sup


def test_quality_rules_are_causal():
    pm = np.array([[1.], [2.], [2.], [2.], [2.], [2.], [2.], [3.]])
    flags = stuck_flags(pm, run_hours=6)
    assert flags[:, 0].tolist() == [0, 0, 0, 0, 0, 0, 1, 0]
    # changing the future must not change past flags
    pm2 = pm.copy()
    pm2[7] = 2.0
    assert (stuck_flags(pm2)[:7] == flags[:7]).all()
    assert range_flags(np.array([-1., 5., 2000.])).tolist() == [1, 0, 1]


def test_windows_never_cross_split_and_labels_exact():
    arrays, windows, sup = synthetic()
    codes = windows["s__codes"]
    pm = arrays["pm"]
    for e, s, m in zip(windows["s__end_idx"], windows["s__split"],
                       windows["s__target_mask"]):
        assert (codes[e - 23:e + 1] == s).all()
        for hi, h in enumerate(C.HORIZONS):
            for n in np.flatnonzero(m[:, hi]):
                assert codes[e + h] == s
                assert np.isclose(arrays["residual"][e, n, hi],
                                  pm[e + h, n] - pm[e, n])
                assert arrays["input_valid"][e - 23:e + 1, n].all()
    assert not windows["s__target_mask"][:, ~sup].any()


def test_split_specs_fold3_matches_main_boundary():
    codes = build_split_codes(4637, 3819)
    f3 = codes["fold_3"]
    assert (f3[:3819] == 0).all() and (f3[3819:] == 1).all()
    f1 = codes["fold_1"]
    assert (f1[:3819 - 2 * 818] == 0).all()
    assert (f1[3819 - 2 * 818:3819 - 818] == 1).all()
    assert (f1[3819 - 818:] == -1).all()


def test_scaler_uses_train_only():
    arrays, windows, _ = synthetic()
    a, t = fit_scalers(arrays, windows, "s")
    poisoned = dict(arrays)
    feats = arrays["node_features"].copy()
    feats[150:] += 1000.0          # change validation period only
    res = arrays["residual"].copy()
    res[150:] += 1000.0
    poisoned["node_features"] = feats
    poisoned["residual"] = res
    a2, t2 = fit_scalers(poisoned, windows, "s")
    assert np.allclose(a.mean_, a2.mean_) and np.allclose(t.mean_, t2.mean_)


@pytest.mark.parametrize("mode", ["wind_dynamic", "static_distance",
                                  "no_graph"])
def test_no_future_leakage(mode):
    """Perturbing anything after the window end must not change output."""
    arrays, windows, _ = synthetic()
    a, t = fit_scalers(arrays, windows, "s")
    ds = GraphWindowDataset(arrays, windows, "s", 1, mode, a, t)
    i = 3
    e = int(ds.end_idx[i])
    x, ew, eok, *_ = ds[i]
    ds.x_all[e + 1:] = 999.0
    ds.edge_all[e + 1:] = 0.123
    ds.edge_ok_all[e + 1:] = ~ds.edge_ok_all[e + 1:]
    x2, ew2, eok2, *_ = ds[i]
    assert torch.equal(x, x2) and torch.equal(ew, ew2)
    assert torch.equal(eok, eok2)
    assert x.shape == (24, 6, 22)


def test_edge_attribute_depends_on_mode():
    arrays, windows, _ = synthetic()
    a, t = fit_scalers(arrays, windows, "s")
    dyn = GraphWindowDataset(arrays, windows, "s", 0, "wind_dynamic", a, t)
    sta = GraphWindowDataset(arrays, windows, "s", 0, "static_distance",
                             a, t)
    e = int(dyn.end_idx[0])
    assert np.allclose(dyn[0][1].numpy(),
                       arrays["edge_dynamic"][e - 23:e + 1])
    assert np.allclose(sta[0][1].numpy(),
                       np.broadcast_to(arrays["edge_static"], (24, 8)))
    # inputs, targets and masks identical across variants
    assert torch.equal(dyn[0][0], sta[0][0])
    assert torch.equal(dyn[0][3], sta[0][3])
    assert torch.equal(dyn[0][2], sta[0][2])


def test_variants_share_backbone():
    src, dst = np.array([0, 1]), np.array([1, 0])
    names = {}
    for mode in ["wind_dynamic", "static_distance", "no_graph"]:
        m = GATGRU(2, src, dst, graph_mode=mode)
        names[mode] = {k: v.shape for k, v in m.named_parameters()}
    assert names["wind_dynamic"] == names["static_distance"]
    backbone = {k: v for k, v in names["wind_dynamic"].items()
                if not k.startswith("gat.")}
    assert backbone == names["no_graph"]


def test_invalid_edges_carry_no_message():
    torch.manual_seed(0)
    src, dst = np.array([0]), np.array([1])
    m = GATGRU(2, src, dst, graph_mode="wind_dynamic").gat.eval()
    h = torch.randn(1, 2, 64)
    out_off = m(h, torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.bool))
    h2 = h.clone()
    h2[0, 0] += 10.0               # change the source node
    out_off2 = m(h2, torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.bool))
    assert torch.allclose(out_off[0, 1], out_off2[0, 1])
    out_on2 = m(h2, torch.ones(1, 1), torch.ones(1, 1, dtype=torch.bool))
    assert not torch.allclose(out_off2[0, 1], out_on2[0, 1])


def test_seed_reproducibility():
    src, dst = np.array([0, 1]), np.array([1, 0])
    outs = []
    for seed in [3, 3, 4]:
        set_seed(seed)
        m = GATGRU(2, src, dst)
        x = torch.ones(1, 24, 2, 22)
        outs.append(m(x, torch.ones(1, 24, 2),
                      torch.ones(1, 24, 2, dtype=torch.bool)))
    assert torch.equal(outs[0], outs[1])
    assert not torch.equal(outs[0], outs[2])


@needs_data
def test_built_dataset_validation_passed():
    checks = pd.read_csv(C.GNN_VALIDATION_FILE)
    assert checks["passed"].all(), checks[~checks["passed"]]


@needs_data
def test_built_dataset_respects_cutoff_and_excludes_T1():
    arrays = np.load(C.GNN_ARRAYS_FILE)
    ts = pd.to_datetime(arrays["timestamps"])
    assert ts.max() <= pd.Timestamp(C.CUTOFF)
    splits = pd.read_csv(C.POLICY_SPLIT_FILE,
                         parse_dates=["start_timestamp"])
    t1 = splits[(splits.policy_id == C.POLICY_ID) &
                (splits.split == "test")]["start_timestamp"].iloc[0]
    assert ts.max() < t1


@needs_data
def test_built_labels_match_pm():
    a = np.load(C.GNN_ARRAYS_FILE)
    pm, res = a["pm"], a["residual"]
    for hi, h in enumerate(C.HORIZONS):
        ref = pm[h:] - pm[:-h]
        got = res[:-h, :, hi]
        both = np.isfinite(ref) & np.isfinite(got)
        assert np.allclose(ref[both], got[both])
        assert (np.isfinite(got) == np.isfinite(ref)).all()
