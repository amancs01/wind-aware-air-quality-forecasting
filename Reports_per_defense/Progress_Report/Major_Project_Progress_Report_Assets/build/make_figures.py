"""Generate every report figure from verified artifacts (see verify_facts.py).

Static PNGs for a printed PDF: one light mode, axis/direct labels stand in for
a table view (every charted number also appears in a report table).
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402
import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
ASSETS = Path(__file__).resolve().parents[1]
DATA = ASSETS / "data"
FIG = ASSETS
facts = json.loads((DATA / "facts.json").read_text())

# Palette (validated default categorical slots 1-3; baselines in neutral grays)
TXT, TXT2, GRID = "#191919", "#666666", "#e4e4e4"
C_WIND, C_STATIC, C_NONE = "#257de0", "#f47230", "#00b894"
C_PERS, C_DIUR = "#4d4d4d", "#a6a6a6"
MODEL_COL = {"wind_dynamic": C_WIND, "static_distance": C_STATIC, "no_graph": C_NONE}
MODEL_LAB = {"wind_dynamic": "Wind-dynamic GAT-GRU", "static_distance": "Static-distance GAT-GRU",
             "no_graph": "No-graph GRU"}
MODES = ["wind_dynamic", "static_distance", "no_graph"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": TXT,
    "axes.labelcolor": TXT, "axes.edgecolor": "#bdbdbd", "xtick.color": TXT2,
    "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "axes.titleweight": "bold", "axes.titlesize": 10,
})


def save(fig, name):
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, text, fc="#f4f7fb", ec="#8aa8c8", fs=8, bold=False, tc=TXT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, wrap=True)


def arrow(ax, x0, y0, x1, y1, color="#7a7a7a", style="-|>", lw=1.0, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=9,
                                 color=color, lw=lw, linestyle=ls))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


def fig_workflow():
    fig, ax = canvas(7.2, 2.9)
    steps = [
        ("Data collection\nOpenAQ PM2.5 +\nOpen-Meteo weather", "done"),
        ("Cutoff-limited\npreprocessing\n(<= 2026-07-11 23:00)", "done"),
        ("Graph construction\nPolicy-B: 41 nodes,\n204 directed edges", "done"),
        ("Multi-horizon dataset\n24 h window,\nh = 1/6/12/24 h", "done"),
        ("Tuning on 3\ndevelopment folds\n(12 runs per model)", "done"),
        ("5-seed training\n3 model variants\n(fold_3)", "done"),
        ("Validation evaluation\npaired bootstrap,\nHolm correction", "done"),
        ("Protocol freeze\n-> T1 / T2 scored once", "pending"),
    ]
    w, h, gap = 0.215, 0.30, 0.03
    for i, (t, st) in enumerate(steps):
        r, c = divmod(i, 4)
        x = 0.01 + c * (w + gap); y = 0.58 - r * 0.47
        fc, ec = ("#eaf3ea", "#6aa56a") if st == "done" else ("#fff6e5", "#d9a23a")
        box(ax, x, y, w, h, t, fc=fc, ec=ec, fs=7.6)
        if c < 3:
            arrow(ax, x + w, y + h / 2, x + w + gap, y + h / 2)
    arrow(ax, 0.01 + 3 * (w + gap) + w / 2, 0.58, 0.01 + w / 2, 0.11 + 0.30, style="-|>")
    ax.text(0.01, 0.02, "Green = completed and verified on development data.   "
            "Amber = not started (requires frozen protocol).", fontsize=7.2, color=TXT2)
    save(fig, "fig01_research_workflow.png")


def fig_pipeline():
    fig, ax = canvas(7.2, 3.3)
    rows = [
        ("OpenAQ v3 hourly PM2.5\n56 sensors, 114 station-year files\n304,520 raw rows, 0 failures", 0.83),
        ("Canonical hourly layer (interval-end, local time)\n232,819 rows; 71,701 non-clock rows dropped;\n0 duplicates, 23,837 missing PM2.5", 0.63),
        ("Merge with Open-Meteo archive weather (54 weather files)\n56 datasets; 208,982 valid PM2.5; truncated at cutoff", 0.43),
        ("Trim, temporal features, wind u/v, target preparation\n53 prepared datasets -> 51 model-usable (>= 100 rows)", 0.23),
        ("Policy-B graph cohort and multi-horizon dataset\n41 context / 39 supervised nodes; 4,637 development hours\narray 4,637 x 41 x 11 features (+11 observed flags)", 0.03),
    ]
    for t, y in rows:
        box(ax, 0.12, y, 0.76, 0.155, t, fs=7.6)
    for y in (0.83, 0.63, 0.43, 0.23):
        arrow(ax, 0.5, y, 0.5, y - 0.045)
    ax.text(0.905, 0.48, "Cutoff\n2026-07-11\n23:00 NPT\nenforced in\ndownload,\ncanonical\nlayer and\nmerge",
            fontsize=6.8, color="#9b4d00", va="center")
    save(fig, "fig02_data_pipeline.png")


def fig_graph_map():
    D = ROOT / "data" / "processed" / "graph" / "policy_b_multihorizon"
    nodes = pd.read_csv(D / "node_order.csv")
    edges = pd.read_csv(D / "edge_order.csv")
    mapping = pd.read_csv(ROOT / "data" / "metadata" / "station_mapping.csv").set_index("node_id")
    lat = mapping.loc[nodes.node_id, "latitude"].to_numpy()
    lon = mapping.loc[nodes.node_id, "longitude"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for s, d in zip(edges.source_position, edges.target_position):
        ax.plot([lon[s], lon[d]], [lat[s], lat[d]], color="#b9b9b9", lw=0.7, zorder=1)
    sup = nodes.supervised.to_numpy()
    ax.scatter(lon[sup], lat[sup], s=34, c=C_WIND, edgecolor="white", lw=1.2, zorder=3,
               label=f"Supervised node ({sup.sum()})")
    ax.scatter(lon[~sup], lat[~sup], s=48, c=C_STATIC, marker="s", edgecolor="white", lw=1.2,
               zorder=3, label=f"Context-only node ({(~sup).sum()})")
    for i in np.where(~sup)[0]:
        ax.annotate(nodes.dataset_name[i].split(",")[0], (lon[i], lat[i]), xytext=(5, 4),
                    textcoords="offset points", fontsize=7, color=TXT)
    ax.plot([], [], color="#b9b9b9", lw=0.7, label="Candidate edge (K = 5 neighbours; 204 directed)")
    ax.set_xlabel("Longitude (deg E)"); ax.set_ylabel("Latitude (deg N)")
    ax.set_aspect(1 / np.cos(np.radians(27.7)))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=7.5, ncol=2)
    save(fig, "fig03_graph_map.png")


def fig_wind_weight():
    lam = facts["graph"]["lambda_km"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ang = np.linspace(0, 180, 361)
    al = np.where(ang < 90, np.cos(np.radians(ang)), 0.0)
    axs[0].plot(ang, al, color=C_WIND, lw=2)
    axs[0].set_xlabel("Angle between transport direction\nand edge bearing (deg)")
    axs[0].set_title("Alignment  max(0, cos d)")
    axs[0].set_xticks([0, 45, 90, 135, 180])
    v = np.linspace(0, 30, 301)
    axs[1].plot(v, v / (v + 5), color=C_WIND, lw=2)
    axs[1].axvspan(0, 0.5, color="#dddddd")
    axs[1].set_xlabel("Source wind speed (km/h)")
    axs[1].set_title("Speed  v / (v + 5)")
    d = np.linspace(0, 6, 301)
    axs[2].plot(d, np.exp(-d / lam), color=C_WIND, lw=2)
    dist = pd.read_csv(ROOT / "data" / "processed" / "graph" / "policy_b_multihorizon" / "edge_order.csv").distance_km
    axs[2].plot(dist, np.exp(-dist / lam), "|", color=TXT2, ms=7, alpha=0.6)
    axs[2].set_xlabel("Edge length (km); ticks = 204 edges")
    axs[2].set_title(f"Distance  exp(-d / {lam:.2f} km)")
    for a in axs:
        a.set_ylim(0, 1.05); a.set_ylabel("Factor (0-1)")
    fig.tight_layout()
    save(fig, "fig04_wind_weight_factors.png")


def fig_architecture():
    fig, ax = canvas(7.2, 4.6)
    box(ax, 0.02, 0.80, 0.27, 0.15, "Input window per sample\nx: (B, 24, 41, 22)\n11 features + 11 flags", fc="#eef3fa")
    box(ax, 0.36, 0.80, 0.27, 0.15, "Edge inputs per hour\nattribute: (B, 24, 204)\nvalidity mask: (B, 24, 204)", fc="#eef3fa")
    box(ax, 0.70, 0.80, 0.28, 0.15, "Variant switch (only difference)\nwind: w_ij(t) from stage 05\nstatic: exp(-d/lambda)\nno-graph: GAT branch removed", fc="#fff6e5", ec="#d9a23a", fs=7.2)
    box(ax, 0.02, 0.58, 0.27, 0.12, "Linear projection\n22 -> d (d = 64)")
    box(ax, 0.36, 0.52, 0.62, 0.24, "", fc="#f6f6f6", ec="#9e9e9e")
    ax.text(0.67, 0.735, "Spatial block, applied to each of the 24 hours (shared weights)", ha="center", fontsize=7.6, fontweight="bold")
    box(ax, 0.38, 0.545, 0.33, 0.15, "EdgeGATv2, 4 heads, + 41 self-loops\nscore = a . LeakyReLU(Ws h_j + Wd h_i\n           + We . attr_ji)\nsoftmax over valid incoming edges", fs=6.9)
    box(ax, 0.74, 0.545, 0.22, 0.15, "h <- LayerNorm(h +\nDropout(ELU(GAT(h))))\n(no-graph: LayerNorm(h))", fs=6.9)
    box(ax, 0.02, 0.30, 0.45, 0.13, "GRU (hidden 64) over the 24 hours,\nrun separately for each node\n(shared weights; last hidden state kept)")
    box(ax, 0.53, 0.30, 0.45, 0.13, "Linear head: 64 -> 4\nscaled residuals for h = 1, 6, 12, 24 h\noutput (B, 41, 4)")
    box(ax, 0.02, 0.05, 0.45, 0.14, "Loss: masked MSE on scaled residuals,\nequal weight per horizon; Adam, early stop on\nvalidation RMSE at 6 h (absolute PM2.5)", fc="#eaf3ea", ec="#6aa56a")
    box(ax, 0.53, 0.05, 0.45, 0.14, "Reconstruction (evaluation)\nPM2.5(t+h) = PM2.5(t) + residual_h\nscored in ug/m3 on 39 supervised nodes", fc="#eaf3ea", ec="#6aa56a")
    arrow(ax, 0.155, 0.80, 0.155, 0.70)
    arrow(ax, 0.29, 0.64, 0.38, 0.62)
    arrow(ax, 0.495, 0.80, 0.52, 0.695)
    arrow(ax, 0.84, 0.80, 0.84, 0.76)
    arrow(ax, 0.67, 0.52, 0.30, 0.43)
    arrow(ax, 0.47, 0.365, 0.53, 0.365)
    arrow(ax, 0.755, 0.30, 0.755, 0.19)
    arrow(ax, 0.245, 0.30, 0.245, 0.19)
    ax.text(0.02, 0.005, "B = batch (32); 41 context nodes; 204 directed candidate edges. Parameters: "
            f"{facts['params']['wind_dynamic']:,} (GAT variants), {facts['params']['no_graph']:,} (no-graph).",
            fontsize=7, color=TXT2)
    save(fig, "fig05_architecture.png")


def fig_feature_vs_gate():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for a in axs:
        a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")
    a = axs[0]
    a.set_title("Implemented:\nwind as an attention feature", fontsize=9)
    box(a, 0.05, 0.62, 0.9, 0.25, "logit_ji = a . LeakyReLU(... + We . w_ji)\nalpha_ji = softmax_j(logit_ji)   (sums to 1)", fs=7.3)
    box(a, 0.05, 0.22, 0.9, 0.28, "message = sum_j alpha_ji Ws h_j\nw_ji = 0 still lets the message through;\nthe model may learn We ~ 0 and ignore wind", fs=7.3, fc="#fdf0ee", ec="#d98b80")
    arrow(a, 0.5, 0.62, 0.5, 0.50)
    a = axs[1]
    a.set_title("Proposed, NOT implemented:\nwind as a message gate", fontsize=9)
    box(a, 0.05, 0.62, 0.9, 0.25, "m_ji = w_ji(t) . phi(H_j, H_j - H_i, x_j)\nw_ji fixed from physics, not learned", fs=7.3, fc="#fff6e5", ec="#d9a23a")
    box(a, 0.05, 0.22, 0.9, 0.28, "M_i = sum_j m_ji   (no softmax)\nw_ji = 0  =>  message exactly 0;\nstronger aligned wind => larger inflow", fs=7.3, fc="#fff6e5", ec="#d9a23a")
    arrow(a, 0.5, 0.62, 0.5, 0.50)
    fig.text(0.5, 0.02, "w_ji(t): stage-05 wind weight for edge j -> i (alignment x speed x distance), in [0, 1).",
             ha="center", fontsize=7, color=TXT2)
    save(fig, "fig06_feature_vs_gate.png")


def fig_timeline():
    specs = pd.DataFrame(facts["split_specs"])
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    rows = ["fold_1", "fold_2", "fold_3"]
    for i, f in enumerate(rows):
        for _, r in specs[specs.split_spec == f].iterrows():
            s, e = pd.Timestamp(r.start_timestamp), pd.Timestamp(r.end_timestamp)
            col = "#9ec5ef" if r.split == "train" else C_WIND
            ax.barh(i, (e - s).total_seconds() / 86400, left=s, height=0.55, color=col,
                    edgecolor="white", lw=2)
    t1s, t1e = pd.Timestamp("2026-06-07 20:00"), pd.Timestamp("2026-07-11 22:00")
    ax.barh(3, (t1e - t1s).total_seconds() / 86400, left=t1s, height=0.55, color="#bdbdbd", hatch="///", edgecolor="white")
    ax.barh(3, 140, left=pd.Timestamp("2026-07-12"), height=0.55, color="#e8e8e8", hatch="...", edgecolor="white")
    ax.text(t1s, 2.62, "T1 (untouched)", fontsize=7, color=TXT2)
    ax.text(pd.Timestamp("2026-08-10"), 2.62, "T2 (not downloaded)", fontsize=7, color=TXT2)
    ax.axvline(pd.Timestamp("2026-07-11 23:00"), color="#9b4d00", lw=1, ls="--")
    ax.text(pd.Timestamp("2026-07-14"), 1.2, "Data cutoff\n2026-07-11 23:00", fontsize=7, color="#9b4d00")
    ax.set_yticks(range(4)); ax.set_yticklabels(["fold_1", "fold_2", "fold_3 (= Policy-B\ntrain/validation)", "Test periods"])
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#9ec5ef", label="Training block"),
                       Patch(color=C_WIND, label="Validation block (818 h)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7, ncol=2)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    save(fig, "fig07_time_protocol.png")


# ---------------------------------------------------------------- charts
def fig_selection():
    t = pd.read_csv(DATA / "selection_summary.csv")
    cfgs = ["d32_h32_hd4_l1_do0.1_lr0.0003", "d32_h32_hd4_l1_do0.1_lr0.001",
            "d64_h64_hd4_l1_do0.1_lr0.0003", "d64_h64_hd4_l1_do0.1_lr0.001"]
    lab = ["d32, lr 3e-4", "d32, lr 1e-3", "d64, lr 3e-4", "d64, lr 1e-3"]
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    for j, m in enumerate(MODES):
        sub = t[t["mode"] == m].set_index("config").loc[cfgs]
        y = np.arange(4) + (j - 1) * 0.22
        ax.scatter(sub.mean_val_rmse_h6, y, s=40, color=MODEL_COL[m], edgecolor="white", lw=1.5,
                   zorder=3, label=MODEL_LAB[m])
        best = sub.mean_val_rmse_h6.idxmin()
        k = cfgs.index(best)
        ax.scatter(sub.mean_val_rmse_h6[best], y[k], s=120, facecolor="none", edgecolor=MODEL_COL[m], lw=1.3, zorder=4)
    ax.set_yticks(range(4)); ax.set_yticklabels(lab)
    ax.set_xlabel("Mean validation RMSE at 6 h over 3 development folds (ug/m3)  - lower is better")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.5)
    ax.text(1.0, -0.32, "Open circle = configuration selected for that model.", transform=ax.transAxes,
            ha="right", fontsize=7, color=TXT2)
    save(fig, "fig08_selection.png")


def fig_seeds():
    ps = pd.read_csv(DATA / "eval_per_seed.csv")
    ps = ps[ps.horizon == 6]
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    for j, m in enumerate(MODES):
        s = ps[ps.graph_mode == m]
        ax.scatter(s.rmse, np.full(len(s), j), s=46, color=MODEL_COL[m], edgecolor="white", lw=1.5, zorder=3)
        ax.plot([s.rmse.mean()] * 2, [j - 0.25, j + 0.25], color=TXT, lw=1.6)
        ax.text(s.rmse.max() + 0.06, j, f"mean {s.rmse.mean():.2f} +/- {s.rmse.std():.2f}", va="center", fontsize=7.5)
    ax.set_yticks(range(3)); ax.set_yticklabels([MODEL_LAB[m] for m in MODES])
    ax.set_xlabel("Validation RMSE at 6 h, individual seeds (ug/m3)  - lower is better")
    ax.set_xlim(10.6, 12.6); ax.invert_yaxis()
    save(fig, "fig09_seed_rmse.png")


def fig_horizons():
    ens = pd.read_csv(DATA / "eval_ensemble.csv")
    H = [1, 6, 12, 24]
    series = [(MODEL_LAB[m], MODEL_COL[m], ens[ens.graph_mode == m].set_index("horizon").loc[H, "rmse"].values) for m in MODES]
    ref = ens[ens.graph_mode == "wind_dynamic"].set_index("horizon").loc[H]
    series += [("Persistence", C_PERS, ref.persistence_rmse.values),
               ("Diurnal persistence", C_DIUR, ref.diurnal_persistence_rmse.values)]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    w = 0.16
    for k, (lab, col, vals) in enumerate(series):
        x = np.arange(4) + (k - 2) * (w + 0.012)
        ax.bar(x, vals, width=w, color=col, label=lab, edgecolor="white", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"h = {h} h" for h in H])
    ax.set_ylabel("Ensemble RMSE (ug/m3)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=7)
    ax.grid(axis="x", visible=False)
    save(fig, "fig10_rmse_by_horizon.png")


def fig_forest():
    c = pd.read_csv(DATA / "eval_paired.csv")
    want = [("static_distance", "no_graph", "H1  Static vs no-graph"),
            ("wind_dynamic", "static_distance", "H2  Wind vs static"),
            ("wind_dynamic", "no_graph", "Wind vs no-graph")]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True)
    for a, h in zip(axs, [1, 6, 12, 24]):
        for i, (ma, mb, lab) in enumerate(want):
            r = c[(c.model_a == ma) & (c.model_b == mb) & (c.horizon == h)].iloc[0]
            col = C_WIND if i == 1 else (C_STATIC if i == 0 else TXT2)
            a.plot([r.ci_low, r.ci_high], [i, i], color=col, lw=2)
            a.scatter(r.rmse_diff, i, color=col, s=26, zorder=3, edgecolor="white", lw=1)
        a.axvline(0, color=TXT, lw=0.8)
        a.set_title(f"h = {h} h" + ("  (primary)" if h == 6 else ""), fontsize=8.5)
        a.set_xlim(-1.0, 1.0)
    axs[0].set_yticks(range(3)); axs[0].set_yticklabels([w[2] for w in want])
    axs[0].invert_yaxis()
    fig.text(0.6, -0.04, "RMSE difference, first minus second model (ug/m3), 95% day-block bootstrap CI.  "
             "Negative favours the first model.", ha="center", fontsize=7.3, color=TXT2)
    fig.tight_layout()
    save(fig, "fig11_paired_differences.png")


def fig_edge_sensitivity():
    txt = (DATA / "edge_sensitivity_output.txt").read_text()
    rows = []
    for line in txt.splitlines():
        m = re.match(r"seed (\d): (.*)", line)
        if m:
            vals = {}
            for item in re.split(r"\s{2,}", m.group(2).strip()):
                k, v = item.rsplit("=", 1)
                vals[k.strip()] = float(v)
            rows.append({"seed": int(m.group(1)), **vals})
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "edge_sensitivity.csv", index=False)
    base = df["wind (as trained)"]
    conds = ["static attr", "zero attr", "attr=1", "no neighbour edges"]
    labs = ["Static weights", "Wind weight = 0", "Wind weight = 1", "All neighbour\nedges removed"]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for j, cnd in enumerate(conds):
        d = df[cnd] - base
        ax.scatter(d, np.full(len(d), j), s=38, color=C_WIND, edgecolor="white", lw=1.2, zorder=3)
    ax.axvline(0, color=TXT, lw=0.8)
    ax.set_yticks(range(4)); ax.set_yticklabels(labs); ax.invert_yaxis()
    ax.set_xlim(-0.12, 0.12)
    ax.set_xlabel("Change in 6 h validation RMSE vs trained wind model (ug/m3), one dot per seed")
    save(fig, "fig12_edge_sensitivity.png")


def fig_advection():
    txt = (DATA / "advection_signal_output.txt").read_text().split("incremental R2 over own history")[1]
    rows = []
    for line in txt.splitlines():
        m = re.match(r"h=\s*(\d+) own=([\d.]+)\s+\+static=([+\-\d.]+)\s+\+wind\(after static\)=([+\-\d.]+)\s+\+shuffled\(after static\)=([+\-\d.]+)", line)
        if m:
            rows.append(dict(zip(["h", "own", "static", "wind", "shuffled"], map(float, m.groups()))))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "advection_signal.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    w = 0.25
    for k, (col, c, lab) in enumerate([("static", C_STATIC, "+ distance-weighted neighbour term"),
                                       ("wind", C_WIND, "+ wind-weighted term (after distance)"),
                                       ("shuffled", "#9a9a9a", "+ time-shuffled wind (negative control)")]):
        ax.bar(np.arange(len(df)) + (k - 1) * (w + 0.01), df[col], width=w, color=c, label=lab, edgecolor="white")
    for i, r in df.iterrows():
        ax.text(i - (w + 0.01), r.static + 0.0012, f"{r.static:.4f}", ha="center", fontsize=6.8)
    ax.set_xticks(range(len(df))); ax.set_xticklabels([f"h = {int(h)} h\nown-history\nR2 = {o:.2f}" for h, o in zip(df.h, df.own)], fontsize=7.5)
    ax.set_ylabel("Incremental R2 of future residual")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(axis="x", visible=False)
    save(fig, "fig13_advection_signal.png")


def fig_roadmap():
    fig, ax = canvas(7.2, 3.1)
    items = [
        ("Documentation &\ndefense preparation", "In progress", "#e6f0fb", "#5b8fd1"),
        ("Team review of\nStage 2 proposal", "Pending", "#fff6e5", "#d9a23a"),
        ("Alternative wind data\n(archived forecasts)", "Optional", "#f2f2f2", "#9e9e9e"),
        ("Wind-gated extension\n(controlled, dev folds)", "Conditional", "#f2f2f2", "#9e9e9e"),
        ("RF / XGB baselines,\nrobustness checks", "Pending", "#fff6e5", "#d9a23a"),
        ("Protocol freeze\n(models + rules fixed)", "Pending", "#fff6e5", "#d9a23a"),
        ("Score T1 and T2\nonce, after freeze", "Pending", "#fff6e5", "#d9a23a"),
        ("Final thesis /\nreport", "Pending", "#fff6e5", "#d9a23a"),
    ]
    w, h = 0.22, 0.3
    for i, (t, st, fc, ec) in enumerate(items):
        r, c = divmod(i, 4)
        x = 0.015 + c * 0.25; y = 0.56 - r * 0.46
        box(ax, x, y, w, h, f"{t}\n[{st}]", fc=fc, ec=ec, fs=7.4)
        if c < 3:
            arrow(ax, x + w, y + h / 2, x + 0.25, y + h / 2)
    arrow(ax, 0.015 + 3 * 0.25 + w / 2, 0.56, 0.015 + w / 2, 0.10 + h)
    ax.text(0.015, 0.01, "Completed (not shown): data pipeline, graph, dataset, tests, tuning and 5-seed training "
            "of all three models, validation evaluation.", fontsize=7, color=TXT2)
    save(fig, "fig14_roadmap.png")


def copy_existing():
    import shutil
    src = ROOT / "results" / "gat_gru" / "figures"
    for n, new in (("actual_vs_predicted_scatter.png", "fig15_actual_vs_predicted_scatter.png"),
                   ("actual_vs_predicted_timeseries_h6.png", "fig16_timeseries_h6.png"),
                   ("loss_curves_wind_dynamic.png", "fig17_loss_curves_wind.png")):
        shutil.copy2(src / n, FIG / new)


if __name__ == "__main__":
    for f in (fig_workflow, fig_pipeline, fig_graph_map, fig_wind_weight, fig_architecture,
              fig_feature_vs_gate, fig_timeline, fig_selection, fig_seeds, fig_horizons,
              fig_forest, fig_edge_sensitivity, fig_advection, fig_roadmap, copy_existing):
        f()
        print("ok", f.__name__)
