"""Graph diagnostics, manifests and figures for the GAT-GRU study.

Subcommands
  graph     node/edge counts, degrees, isolated nodes, connectivity
            (weak/strong components), wind-edge activity statistics on
            the development era, and a station/edge map.
  figures   loss curves, actual-vs-predicted plots (validation only).
  manifest  SHA-256 manifest of model-ready data and result artifacts.
"""

import argparse
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import STATION_MAPPING_FILE, DATA_CUTOFF_LOCAL  # noqa: E402
from gnn import constants as C  # noqa: E402
from logger import logger  # noqa: E402

DIAG_DIR = C.GNN_RESULTS_DIR / "diagnostics"
FIG_DIR = C.GNN_RESULTS_DIR / "figures"


def _components(n, src, dst, directed):
    """Connected components via union-find (weak) or Tarjan (strong)."""
    if not directed:
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for a, b in zip(src, dst):
            parent[find(a)] = find(b)
        roots = [find(i) for i in range(n)]
        return len(set(roots)), roots
    # strong components (iterative Kosaraju)
    adj = [[] for _ in range(n)]
    radj = [[] for _ in range(n)]
    for a, b in zip(src, dst):
        adj[a].append(b)
        radj[b].append(a)
    order, seen = [], [False] * n
    for s in range(n):
        if seen[s]:
            continue
        stack = [(s, 0)]
        seen[s] = True
        while stack:
            v, i = stack.pop()
            if i < len(adj[v]):
                stack.append((v, i + 1))
                w = adj[v][i]
                if not seen[w]:
                    seen[w] = True
                    stack.append((w, 0))
            else:
                order.append(v)
    comp = [-1] * n
    c = 0
    for s in reversed(order):
        if comp[s] >= 0:
            continue
        stack = [s]
        comp[s] = c
        while stack:
            v = stack.pop()
            for w in radj[v]:
                if comp[w] < 0:
                    comp[w] = c
                    stack.append(w)
        c += 1
    return c, comp


def graph():
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    a = np.load(C.GNN_ARRAYS_FILE)
    nodes = pd.read_csv(C.GNN_NODE_FILE)
    mapping = pd.read_csv(STATION_MAPPING_FILE)
    coords = mapping.set_index("node_id")[["latitude", "longitude"]]
    src, dst = a["edge_src"], a["edge_dst"]
    N = len(nodes)
    sup = a["supervised_node_mask"]

    indeg = np.bincount(dst, minlength=N)
    outdeg = np.bincount(src, minlength=N)
    n_weak, weak = _components(N, src, dst, directed=False)
    n_strong, _ = _components(N, src, dst, directed=True)

    # wind activity over the development era (valid edges only)
    dyn = a["edge_dynamic"]
    ok = a["edge_valid"]
    active = (dyn > 0) & ok
    active_in = np.zeros((dyn.shape[0], N), dtype=np.int32)
    for e in range(len(src)):
        active_in[:, dst[e]] += active[:, e]
    node_valid = a["input_valid"]
    nodes_no_active_inedge = ((active_in == 0) & node_valid).sum() / \
        max(node_valid.sum(), 1)

    summary = {
        "data_cutoff_local": DATA_CUTOFF_LOCAL,
        "dev_era_start": str(pd.to_datetime(a["timestamps"]).min()),
        "dev_era_end": str(pd.to_datetime(a["timestamps"]).max()),
        "dev_timestamps": int(len(a["timestamps"])),
        "registry_nodes": int(len(mapping)),
        "model_usable_nodes": int(mapping["model_usable"].sum()),
        "context_nodes": int(N),
        "supervised_nodes": int(sup.sum()),
        "directed_candidate_edges": int(len(src)),
        "undirected_pairs": int(len(src) // 2),
        "self_loops_added_in_model": int(N),
        "in_degree_min": int(indeg.min()),
        "in_degree_median": float(np.median(indeg)),
        "in_degree_max": int(indeg.max()),
        "isolated_nodes": int((indeg == 0).sum()),
        "weakly_connected_components": int(n_weak),
        "strongly_connected_components": int(n_strong),
        "lambda_km": float(a["lambda_km"]),
        "edge_distance_km_min": float(a["edge_distance_km"].min()),
        "edge_distance_km_median": float(
            np.median(a["edge_distance_km"])),
        "edge_distance_km_max": float(a["edge_distance_km"].max()),
        "valid_edge_hours_fraction": float(ok.mean()),
        "active_wind_edge_fraction_of_valid": float(
            active.sum() / max(ok.sum(), 1)),
        "mean_dynamic_weight_active": float(dyn[active].mean()),
        "valid_node_hours_without_active_in_edge_fraction": float(
            nodes_no_active_inedge),
    }
    (DIAG_DIR / "graph_summary.json").write_text(
        json.dumps(summary, indent=2))
    deg = nodes.assign(in_degree=indeg, out_degree=outdeg,
                       weak_component=weak)
    deg.to_csv(DIAG_DIR / "node_degree_connectivity.csv", index=False)

    # map
    fig, ax = plt.subplots(figsize=(7.5, 7))
    lat = coords.loc[nodes["node_id"], "latitude"].to_numpy()
    lon = coords.loc[nodes["node_id"], "longitude"].to_numpy()
    for s, d, w in zip(src, dst, a["edge_static"]):
        ax.plot([lon[s], lon[d]], [lat[s], lat[d]], "-", color="0.6",
                lw=0.5 + 1.5 * w, zorder=1)
    ax.scatter(lon[sup], lat[sup], s=40, c="tab:blue", zorder=2,
               label="supervised node (39)")
    ax.scatter(lon[~sup], lat[~sup], s=60, c="tab:orange", marker="s",
               zorder=3, label="context-only node (2)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Policy-B graph: 41 nodes, 204 directed KNN edges\n"
                 "(line width = static weight exp(-d/λ), λ=1.93 km)")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "graph_map.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].hist(indeg, bins=np.arange(indeg.max() + 2) - 0.5,
                 color="tab:blue")
    axes[0].set_xlabel("in-degree (excluding self-loop)")
    axes[0].set_ylabel("nodes")
    axes[0].set_title("Node in-degree")
    axes[1].hist(dyn[active], bins=40, color="tab:green")
    axes[1].set_xlabel("dynamic wind weight w_ij(t) (active edges)")
    axes[1].set_title("Wind-edge weights, development era")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "graph_degree_and_weights.png", dpi=160)
    plt.close(fig)

    hourly = pd.DataFrame({
        "hour": pd.to_datetime(a["timestamps"]).hour,
        "active_fraction": active.sum(1) / np.maximum(ok.sum(1), 1),
    }).groupby("hour").mean()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(hourly.index, hourly["active_fraction"], marker="o")
    ax.set_xlabel("hour of day (local)")
    ax.set_ylabel("active / valid edges")
    ax.set_title("Diurnal cycle of wind-active edges (development era)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "graph_active_edges_by_hour.png", dpi=160)
    plt.close(fig)
    logger.info(json.dumps(summary, indent=2))
    return summary


def figures():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    seeds_dir = C.GNN_RESULTS_DIR / "seeds"
    for mode_dir in sorted(p for p in seeds_dir.glob("*") if p.is_dir()):
        mode = mode_dir.name
        hists = []
        for f in sorted(mode_dir.glob("seed_*/history.csv")):
            h = pd.read_csv(f)
            h["seed"] = f.parent.name
            hists.append(h)
        if not hists:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        for h in hists:
            axes[0].plot(h.epoch, h.train_loss, label=h.seed.iloc[0])
            axes[1].plot(h.epoch, h.val_rmse_h6, label=h.seed.iloc[0])
        axes[0].set_title(f"{mode}: training loss (scaled masked MSE)")
        axes[1].set_title(f"{mode}: validation RMSE @6 h (ug/m3)")
        for ax in axes:
            ax.set_xlabel("epoch")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"loss_curves_{mode}.png", dpi=160)
        plt.close(fig)

    ens = C.GNN_RESULTS_DIR / "evaluation" / \
        "validation_predictions_seed_ensemble_wind_dynamic.csv.gz"
    if not ens.exists():
        return
    pred = pd.read_csv(ens, parse_dates=["end_timestamp"])
    nodes = pd.read_csv(C.GNN_NODE_FILE)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, h in zip(axes, C.HORIZONS):
        d = pred[pred.horizon == h]
        lim = np.percentile(d[["y_true", "y_pred"]].values, 99.5)
        ax.hexbin(d.y_true, d.y_pred, gridsize=45, bins="log",
                  extent=(0, lim, 0, lim), cmap="viridis")
        ax.plot([0, lim], [0, lim], "r--", lw=1)
        rmse = np.sqrt(np.mean((d.y_pred - d.y_true) ** 2))
        ax.set_title(f"h = {h} h  (RMSE {rmse:.2f})")
        ax.set_xlabel("observed PM2.5 (ug/m3)")
        ax.set_ylabel("predicted PM2.5")
    fig.suptitle("Wind-dynamic GAT-GRU, Policy-B validation "
                 "(5-seed ensemble; axes clipped at 99.5th percentile)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "actual_vs_predicted_scatter.png", dpi=160)
    plt.close(fig)

    d6 = pred[pred.horizon == C.PRIMARY_HORIZON]
    top = d6.groupby("node_position").size().sort_values(
        ascending=False).index[:4]
    fig, axes = plt.subplots(len(top), 1, figsize=(12, 2.6 * len(top)),
                             sharex=True)
    for ax, n in zip(np.atleast_1d(axes), top):
        d = d6[d6.node_position == n].sort_values("end_timestamp")
        # Reindex to a continuous hourly axis so gaps show as breaks
        # instead of straight lines joining distant points.
        d = d.set_index(d.end_timestamp
                        + pd.Timedelta(hours=C.PRIMARY_HORIZON))
        d = d[~d.index.duplicated()].asfreq("h")
        t = d.index
        ax.plot(t, d.y_true, color="k", lw=1, label="observed")
        ax.plot(t, d.y_pred, color="tab:blue", lw=1,
                label="GAT-GRU (6 h ahead)")
        ax.plot(t, d.pm_t, color="tab:gray", lw=0.8, alpha=0.6,
                label="persistence")
        ax.set_ylabel("PM2.5")
        ax.set_title(nodes.loc[n, "dataset_name"], fontsize=9)
    np.atleast_1d(axes)[0].legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "actual_vs_predicted_timeseries_h6.png",
                dpi=160)
    plt.close(fig)


def manifest():
    files = [C.GNN_ARRAYS_FILE, C.GNN_WINDOWS_FILE, C.GNN_NODE_FILE,
             C.GNN_EDGE_FILE, C.GNN_SPLIT_SPEC_FILE, C.GNN_VALIDATION_FILE,
             C.GNN_SUMMARY_FILE, C.GNN_QC_FILE, STATION_MAPPING_FILE]
    files += sorted(C.GNN_RESULTS_DIR.rglob("*"))
    rows = []
    for f in files:
        if not f.is_file():
            continue
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        rows.append({"path": str(f.relative_to(C.GNN_RESULTS_DIR.parent
                                               .parent)),
                     "bytes": f.stat().st_size, "sha256": h})
    out = C.GNN_RESULTS_DIR / "manifest.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    logger.info(f"manifest: {len(rows)} files -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["graph", "figures", "manifest"])
    a = p.parse_args()
    {"graph": graph, "figures": figures, "manifest": manifest}[a.command]()


if __name__ == "__main__":
    main()
