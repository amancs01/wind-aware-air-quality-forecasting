"""Generate every LaTeX results table directly from the saved evaluation files.

Sources (development data only; T1/T2 never read):
  results/gat_gru/selection/*            tuning runs
  results/gat_gru/seeds/*/seed_k         final runs
  results/gat_gru/evaluation/*.csv(.gz)  validation metrics and predictions
  Progress_Report/.../data/edge_sensitivity.csv (re-run 2026-12-16)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "results" / "gat_gru"
E = R / "evaluation"
OUT = Path(__file__).resolve().parents[1] / "tables"
OUT.mkdir(exist_ok=True)
PDATA = ROOT / "Reports_per_defense" / "Progress_Report" / "Major_Project_Progress_Report_Assets" / "data"

MODES = ["wind_dynamic", "static_distance", "no_graph"]
NAME = {"wind_dynamic": "Wind-dynamic GAT-GRU", "static_distance": "Static-distance GAT-GRU",
        "no_graph": "No-graph GRU", "persistence": "Persistence",
        "diurnal_persistence": "Diurnal persistence"}
SHORT = {"wind_dynamic": "Wind", "static_distance": "Static", "no_graph": "No-graph"}
H = [1, 6, 12, 24]
CFGS = [("d32_h32_hd4_l1_do0.1_lr0.0003", r"$d{=}32$, lr $3{\times}10^{-4}$"),
        ("d32_h32_hd4_l1_do0.1_lr0.001", r"$d{=}32$, lr $10^{-3}$"),
        ("d64_h64_hd4_l1_do0.1_lr0.0003", r"$d{=}64$, lr $3{\times}10^{-4}$"),
        ("d64_h64_hd4_l1_do0.1_lr0.001", r"$d{=}64$, lr $10^{-3}$")]


def f(x, d=3, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$").replace("+", "$+$") if sign or x < 0 else s


def write(name, body):
    (OUT / f"{name}.tex").write_text(body, encoding="utf-8")
    print("wrote", name)


# ---------------------------------------------------------------- selection
runs = []
for m in MODES:
    for p in (R / "selection" / m).glob("*/*/result.json"):
        r = json.loads(p.read_text())
        runs.append({"mode": m, "config": r["config"], "fold": r["split_spec"],
                     "rmse": r["val_rmse_h6"], "best": r["best_epoch"], "ran": r["epochs_run"]})
runs = pd.DataFrame(runs)
selected = {m: json.loads((R / "selection" / f"{m}_selected.json").read_text())["config"] for m in MODES}
rows = []
for m in MODES:
    first = True
    for cfg, lab in CFGS:
        s = runs[(runs["mode"] == m) & (runs.config == cfg)].set_index("fold")
        mean = s.rmse.mean()
        cells = [f(s.loc[k, "rmse"], 2) for k in ("fold_1", "fold_2", "fold_3")]
        mark = r"\textbf{" + f(mean, 2) + "}" if cfg == selected[m] else f(mean, 2)
        ep = "/".join(str(int(s.loc[k, "best"])) for k in ("fold_1", "fold_2", "fold_3"))
        rows.append(("\\multirow{4}{*}{" + SHORT[m] + "}" if first else "") +
                    f" & {lab} & " + " & ".join(cells) + f" & {mark} & {ep} \\\\")
        first = False
    rows.append(r"\midrule")
rows = rows[:-1]
write("selection", "\n".join([
    r"\begin{tabular}{llrrrrc}", r"\toprule",
    r"Model & Configuration & fold\_1 & fold\_2 & fold\_3 & Mean & Best epoch \\",
    r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))
assert len(runs) == 36

# ---------------------------------------------------------------- per seed
ps = pd.read_csv(E / "validation_metrics_per_seed.csv")
for metric, label in (("rmse", "rmse"), ("mae", "mae")):
    rows = []
    for m in MODES:
        for k in range(5):
            s = ps[(ps.graph_mode == m) & (ps.seed == k)].set_index("horizon")
            lead = ("\\multirow{5}{*}{" + SHORT[m] + "}") if k == 0 else ""
            rows.append(f"{lead} & {k} & " + " & ".join(f(s.loc[h, metric]) for h in H) + r" \\")
        st = ps[ps.graph_mode == m].groupby("horizon")[metric]
        rows.append(r"\cmidrule(l){2-6}")
        rows.append(r" & \textit{mean $\pm$ sd} & " + " & ".join(
            f"{st.mean()[h]:.3f} $\\pm$ {st.std()[h]:.3f}" for h in H) + r" \\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    write(f"per_seed_{label}", "\n".join([
        r"\begin{tabular}{llrrrr}", r"\toprule",
        r"Model & Seed & $h{=}1$ & $h{=}6$ & $h{=}12$ & $h{=}24$ \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"]))

# seed training details
seed_rows = []
for m in MODES:
    for k in range(5):
        r = json.loads((R / "seeds" / m / f"seed_{k}" / "result.json").read_text())
        seed_rows.append({"mode": m, "seed": k, "best": r["best_epoch"], "ran": r["epochs_run"],
                          "params": r["params"], "cfg": r["config"]})
sr = pd.DataFrame(seed_rows)

# ---------------------------------------------------------------- ensemble + baselines
preds = {m: pd.read_csv(E / f"validation_predictions_seed_ensemble_{m}.csv.gz") for m in MODES}
keys = ["window_end_idx", "node_position", "horizon"]
base = preds["wind_dynamic"].set_index(keys).sort_index()
assert all(preds[m].set_index(keys).sort_index().index.equals(base.index) for m in MODES)


def metrics(y, p):
    e = p - y
    return {"rmse": np.sqrt((e ** 2).mean()), "mae": np.abs(e).mean(), "bias": e.mean(),
            "r2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
            "wape": np.abs(e).sum() / np.abs(y).sum()}


ens = pd.read_csv(E / "validation_metrics_seed_ensemble.csv")
rows = []
for h in H:
    g = preds["wind_dynamic"][preds["wind_dynamic"].horizon == h]
    first = True
    entries = [(m, ens[(ens.graph_mode == m) & (ens.horizon == h)].iloc[0]) for m in MODES]
    for m, r in entries:
        rows.append(("\\multirow{5}{*}{" + f"{h} h" + "}" if first else "") +
                    f" & {NAME[m]} & {int(r.n):,} & {f(r.rmse)} & {f(r.mae)} & {f(r.bias, 2, True)} & "
                    f"{f(r.r2)} & {f(r.wape)} & {f(r.median_node_rmse)} \\\\")
        first = False
    for ref, col in (("persistence", "pm_t"), ("diurnal_persistence", "diurnal_ref")):
        mm = metrics(g.y_true.values, g[col].values)
        rows.append(f" & \\textit{{{NAME[ref]}}} & {len(g):,} & {f(mm['rmse'])} & {f(mm['mae'])} & "
                    f"{f(mm['bias'], 2, True)} & {f(mm['r2'])} & {f(mm['wape'])} & -- \\\\")
    rows.append(r"\midrule")
rows = rows[:-1]
write("ensemble", "\n".join([
    r"\begin{tabular}{llrrrrrrr}", r"\toprule",
    r"$h$ & Model & $n$ & RMSE & MAE & Bias & $R^2$ & WAPE & Med.\ node RMSE \\", r"\midrule",
    *rows, r"\bottomrule", r"\end{tabular}"]))
# cross-check saved ensemble RMSE against recomputation
for m in MODES:
    for h in H:
        g = preds[m][preds[m].horizon == h]
        saved = ens[(ens.graph_mode == m) & (ens.horizon == h)].rmse.iloc[0]
        assert abs(metrics(g.y_true.values, g.y_pred.values)["rmse"] - saved) < 1e-6

# skill table
rows = []
for m in MODES:
    s = ens[ens.graph_mode == m].set_index("horizon")
    rows.append(f"{NAME[m]} & " + " & ".join(f"{100 * s.loc[h, 'skill_vs_persistence']:.1f}\\%" for h in H) + r" \\")
write("skill", "\n".join([r"\begin{tabular}{lrrrr}", r"\toprule",
                          r"Model & $h{=}1$ & $h{=}6$ & $h{=}12$ & $h{=}24$ \\", r"\midrule",
                          *rows, r"\bottomrule", r"\end{tabular}"]))

# ---------------------------------------------------------------- paired comparisons
c = pd.read_csv(E / "validation_paired_comparisons.csv")


def prow(r, lab):
    p = "$<$0.001" if r.p_boot < 0.001 else f"{r.p_boot:.3f}"
    hp = f"{r.p_holm:.2f}" if pd.notna(r.p_holm) else "--"
    sig = r"\checkmark" if (r.ci_high < 0 or r.ci_low > 0) else ""
    return (f"{lab} & {int(r.horizon)} & {f(r.rmse_diff, 3, True)} & "
            f"[{f(r.ci_low, 3, True)}, {f(r.ci_high, 3, True)}] & {p} & {hp} & {sig} \\\\")


rows = []
for a, b, lab in (("static_distance", "no_graph", r"H1: Static $-$ No-graph"),
                  ("wind_dynamic", "static_distance", r"H2: Wind $-$ Static"),
                  ("wind_dynamic", "no_graph", r"Wind $-$ No-graph")):
    for h in H:
        rows.append(prow(c[(c.model_a == a) & (c.model_b == b) & (c.horizon == h)].iloc[0], lab if h == 1 else ""))
    rows.append(r"\midrule")
rows = rows[:-1]
write("paired_models", "\n".join([
    r"\begin{tabular}{lrrlrrc}", r"\toprule",
    r"Comparison & $h$ & $\Delta$RMSE & 95\% CI & $p$ & Holm $p$ & CI excl.\ 0 \\", r"\midrule",
    *rows, r"\bottomrule", r"\end{tabular}"]))

rows = []
for m in MODES:
    for ref in ("persistence", "diurnal_persistence"):
        for h in H:
            sub = c[(c.model_a == m) & (c.model_b == ref) & (c.horizon == h)]
            if sub.empty:
                continue
            rows.append(prow(sub.iloc[0], (f"{SHORT[m]} $-$ {NAME[ref]}") if h == 1 else ""))
        rows.append(r"\addlinespace")
    rows.append(r"\midrule")
rows = rows[:-1]
write("paired_baselines", "\n".join([
    r"\begin{tabular}{lrrlrrc}", r"\toprule",
    r"Comparison & $h$ & $\Delta$RMSE & 95\% CI & $p$ & Holm $p$ & CI excl.\ 0 \\", r"\midrule",
    *rows, r"\bottomrule", r"\end{tabular}"]))

# ---------------------------------------------------------------- high PM
rows = []
for m in MODES + ["persistence", "diurnal_persistence"]:
    src = preds["wind_dynamic"] if m in ("persistence", "diurnal_persistence") else preds[m]
    g = src[(src.horizon == 6) & (src.y_true > 55.5)]
    col = {"persistence": "pm_t", "diurnal_persistence": "diurnal_ref"}.get(m, "y_pred")
    mm = metrics(g.y_true.values, g[col].values)
    rows.append(f"{NAME[m]} & {len(g)} & {f(mm['rmse'], 2)} & {f(mm['mae'], 2)} & {f(mm['bias'], 2, True)} \\\\")
write("high_pm", "\n".join([r"\begin{tabular}{lrrrr}", r"\toprule",
                            r"Model & $n$ & RMSE & MAE & Bias \\", r"\midrule", *rows,
                            r"\bottomrule", r"\end{tabular}"]))

# ---------------------------------------------------------------- edge sensitivity
es = pd.read_csv(PDATA / "edge_sensitivity.csv")
cols = ["wind (as trained)", "static attr", "zero attr", "attr=1", "no neighbour edges"]
rows = [f"{int(r.seed)} & " + " & ".join(f(r[k]) for k in cols) + r" \\" for _, r in es.iterrows()]
rows.append(r"\midrule")
rows.append(r"Max $|\Delta|$ & -- & " + " & ".join(
    f"{(es[k] - es[cols[0]]).abs().max():.3f}" for k in cols[1:]) + r" \\")
write("edge_sensitivity", "\n".join([
    r"\begin{tabular}{lrrrrr}", r"\toprule",
    r"Seed & As trained & Static weights & Weight $=0$ & Weight $=1$ & No neighbour edges \\",
    r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))

# ---------------------------------------------------------------- training details
rows = []
for m in MODES:
    s = sr[sr["mode"] == m]
    rows.append(f"{NAME[m]} & {selected[m].replace('_', r'\_')} & {int(s.params.iloc[0]):,} & "
                f"{'/'.join(str(int(x)) for x in s.best)} & {'/'.join(str(int(x)) for x in s.ran)} \\\\")
write("training", "\n".join([r"\begin{tabular}{llrll}", r"\toprule",
                             r"Model & Selected config & Params & Best epoch (seeds 0--4) & Epochs run \\",
                             r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))
print("all tables generated and cross-checked")
