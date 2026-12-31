"""Is there a wind-advection signal in the TRAINING data (fold_3 train only)?
Correlates neighbour-difference terms with the future residual pm(t+h)-pm(t)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from gnn import constants as C
from gnn.train import load_data
a, w = load_data()
codes = w["fold_3__codes"]
pm, res, lb = a["pm"], a["residual"], a["label_base"]
src, dst = a["edge_src"], a["edge_dst"]
valid = a["edge_valid"] & np.isfinite(pm[:, src]) & np.isfinite(pm[:, dst])
diff = np.where(valid, pm[:, src] - pm[:, dst], 0.0)          # (T,E): neighbour minus target
Wd = np.where(valid, np.nan_to_num(a["edge_dynamic"]), 0.0)
Ws = np.where(valid, a["edge_static"][None, :], 0.0)
rng = np.random.default_rng(0)
train_t = np.where(codes == 0)[0]
perm = train_t.copy(); rng.shuffle(perm)
Wsh = Wd.copy(); Wsh[train_t] = Wd[perm]                        # time-shuffled wind (train hours only)
Wsh = np.where(valid, Wsh, 0.0)
T, N = pm.shape
def agg(W, normalise):
    num = np.zeros((T, N)); den = np.zeros((T, N))
    np.add.at(num.T, dst, (W * diff).T); np.add.at(den.T, dst, W.T)
    return np.where(den > 0, num / np.maximum(den, 1e-9), 0.0) if normalise else num
for normalise in (False, True):
    terms = {k: agg(W, normalise) for k, W in
             (("static", Ws), ("wind", Wd), ("wind_shuffled", Wsh))}
    print(f"\n{'weighted mean' if normalise else 'weighted sum'} of (pm_nbr - pm_i):")
    for hi, h in enumerate(C.HORIZONS):
        m = np.zeros((T, N), bool); m[train_t] = True
        m &= lb[:, :, hi] & (codes[np.minimum(np.arange(T) + h, T - 1)] == 0)[:, None]
        y = res[:, :, hi][m]
        line = [f"h={h:2d} n={m.sum()}"]
        X = {}
        for k, v in terms.items():
            X[k] = v[m]; line.append(f"r({k})={np.corrcoef(X[k], y)[0,1]:+.3f}")
        # incremental R^2 of wind over static (OLS with intercept)
        def r2(cols):
            A = np.column_stack([np.ones_like(y)] + cols)
            beta = np.linalg.lstsq(A, y, rcond=None)[0]
            return 1 - ((y - A @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        base = r2([X["static"]])
        line.append(f"R2 static={base:.4f} +wind={r2([X['static'], X['wind']]) - base:+.4f}"
                    f" +shuffled={r2([X['static'], X['wind_shuffled']]) - base:+.4f}")
        print("  ".join(line))

# Does the neighbour term add anything beyond the node's own recent history?
import pandas as pd
own_lag1 = np.vstack([np.full((1, N), np.nan), pm[:-1]])
own_mean24 = pd.DataFrame(pm).rolling(24, min_periods=12).mean().values
print("\nincremental R2 over own history (pm_t, pm_t-1, 24h mean), weighted mean terms:")
terms = {k: agg(W, True) for k, W in (("static", Ws), ("wind", Wd), ("wind_shuffled", Wsh))}
for hi, h in enumerate(C.HORIZONS):
    m = np.zeros((T, N), bool); m[train_t] = True
    m &= lb[:, :, hi] & (codes[np.minimum(np.arange(T) + h, T - 1)] == 0)[:, None]
    m &= np.isfinite(own_lag1) & np.isfinite(own_mean24)
    y = res[:, :, hi][m]
    base_cols = [pm[m], own_lag1[m], own_mean24[m]]
    def r2(cols):
        A = np.column_stack([np.ones_like(y)] + cols)
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        return 1 - ((y - A @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    b = r2(base_cols); s = r2(base_cols + [terms["static"][m]])
    print(f"h={h:2d} own={b:.4f}  +static={s-b:+.4f}  +wind(after static)={r2(base_cols+[terms['static'][m], terms['wind'][m]])-s:+.4f}"
          f"  +shuffled(after static)={r2(base_cols+[terms['static'][m], terms['wind_shuffled'][m]])-s:+.4f}")
