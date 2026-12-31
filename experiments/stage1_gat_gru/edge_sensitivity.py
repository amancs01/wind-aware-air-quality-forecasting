"""Inference-only sensitivity of trained wind-dynamic models to the edge
attribute and to neighbour messages (fold_3 validation only)."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from gnn import constants as C
from gnn.train import load_data, predict, rmse_at_primary, TrainConfig
from gnn.scaling import fit_scalers
from gnn.data import GraphWindowDataset
from gnn.model import GATGRU
torch.set_num_threads(4)
arrays, windows = load_data()
isc, tsc = fit_scalers(arrays, windows, C.MAIN_SPEC)
ds = GraphWindowDataset(arrays, windows, C.MAIN_SPEC, 1, "wind_dynamic", isc, tsc)
orig_edge, orig_ok = ds.edge_all.copy(), ds.edge_ok_all.copy()
static = np.broadcast_to(arrays["edge_static"][None, :], orig_edge.shape).astype(np.float32)
sel = json.load(open(C.GNN_RESULTS_DIR / "selection" / "wind_dynamic_selected.json"))["params"]
cfg = TrainConfig(**{k: (int(v) if k in ("dim","heads","hidden","gru_layers","batch_size","max_epochs","patience") else float(v)) for k, v in sel.items()})
conds = {"wind (as trained)": (orig_edge, orig_ok), "static attr": (static, orig_ok),
         "zero attr": (np.zeros_like(orig_edge), orig_ok), "attr=1": (np.ones_like(orig_edge), orig_ok),
         "no neighbour edges": (orig_edge, np.zeros_like(orig_ok))}
N = arrays["node_features"].shape[1]
for seed in C.SEEDS:
    m = GATGRU(N, arrays["edge_src"], arrays["edge_dst"], in_features=ds.x_all.shape[2], dim=cfg.dim,
               heads=cfg.heads, hidden=cfg.hidden, gru_layers=cfg.gru_layers, horizons=len(C.HORIZONS),
               dropout=cfg.dropout, graph_mode="wind_dynamic")
    m.load_state_dict(torch.load(C.GNN_RESULTS_DIR / "seeds" / "wind_dynamic" / f"seed_{seed}" / "model.pt"))
    out = []
    for name, (e, ok) in conds.items():
        ds.edge_all, ds.edge_ok_all = e, ok
        with torch.no_grad():
            out.append(f"{name}={rmse_at_primary(ds, predict(m, ds, tsc), arrays):.3f}")
    print(f"seed {seed}: " + "  ".join(out), flush=True)
