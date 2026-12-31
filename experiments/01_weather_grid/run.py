"""Paired same- versus cross-grid diagnostic using only Stage 1 development data."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / 'data'
DEV = DATA / 'processed/graph/policy_b_multihorizon'


def weather(nodes, times):
    rows = []
    for name in nodes.dataset_name:
        folder = DATA / 'raw/weather' / name
        files = [folder / f'{name}_{year}.csv' for year in times.year.unique()]
        df = pd.concat(pd.read_csv(f, usecols=['timestamp', 'wind_speed', 'wind_direction'],
                                   parse_dates=['timestamp']) for f in files)
        rows.append(df.set_index('timestamp').loc[times, ['wind_speed', 'wind_direction']].values)
    wind = np.stack(rows, axis=1)
    assert np.isfinite(wind).all() and len(wind) == len(times)
    return wind


def match(dst, same, distance, valid):
    # Choose one pair per target-hour using geometry and availability only.
    pairs = []
    for node in np.unique(dst):
        left = np.flatnonzero((dst == node) & same)
        right = np.flatnonzero((dst == node) & ~same)
        choices = sorted((abs(distance[i]-distance[j]), distance[i]+distance[j], i, j)
                         for i in left for j in right)
        used = np.zeros(len(valid), bool)
        for _, _, i, j in choices:
            ok = valid[:, i] & valid[:, j] & ~used
            t = np.flatnonzero(ok)
            pairs.append(np.column_stack([t, np.full_like(t, node), np.full_like(t, i), np.full_like(t, j)]))
            used |= ok
    return np.vstack(pairs).T


def gate(wind, bearing, static):
    speed, direction = wind.T
    alignment = np.maximum(0, np.cos(np.deg2rad(direction + 180 - bearing)))
    return np.where(speed >= 0.5, static * alignment * speed / (speed + 5), 0.)


def evaluate(a, windows, times, wind, pairs, fold, h, tolerance):
    t, node, left, right = pairs
    prefix = f'fold_{fold}__'
    codes = windows[prefix+'codes']
    hi = list(a['horizons']).index(h)
    mask = np.zeros_like(a['pm'], bool)
    mask[windows[prefix+'end_idx']] = windows[prefix+'target_mask'][:, :, hi]
    dist = a['edge_distance_km']
    keep = mask[t, node] & (abs(dist[left]-dist[right]) <= tolerance)
    t, node, left, right = pairs[:, keep]
    train, val = codes[t] == 0, codes[t] == 1
    assert train.any() and val.any() and (codes[t+h] == codes[t]).all()
    assert len(np.unique(t*len(a['node_ids'])+node)) == len(t)
    pm = a['pm'].astype(float)
    y = a['residual'][t, node, hi].astype(float)
    hour = times.hour.to_numpy()
    phase = hour[t] * np.pi / 12
    base = [np.ones(len(t)), pm[t, node], pm[t-1, node],
            pm[t[:, None]-np.arange(24), node[:, None]].mean(1),
            np.sin(phase), np.cos(phase), dist[left], dist[right]]

    def errors(columns):
        x = np.column_stack(columns)
        beta = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
        return (x[val] @ beta - y[val])**2

    def rmse(err):
        return np.sqrt(err.mean())

    def term(edge, at):
        source = a['edge_src'][edge]
        weight = gate(wind[at, source], a['edge_bearing_deg'][edge], a['edge_static'][edge])
        if at is t:
            np.testing.assert_allclose(weight, a['edge_dynamic'][t, edge], atol=2e-6)
        return weight * (pm[t, source]-pm[t, node])

    edges = [left, right]
    diffs = [pm[t, a['edge_src'][e]]-pm[t, node] for e in edges]
    both = base + diffs
    static = errors(both)
    actual = [errors(both + [term(e, t)]) for e in edges]
    # Draw whole wind fields from training at the same local hour. Keep PM masks fixed.
    rng = np.random.default_rng(2026 + fold)
    pools = [np.flatnonzero((codes == 0) & (hour == k)) for k in range(24)]
    fake = []
    for _ in range(50):
        donor = np.empty(len(times), int)
        for k, pool in enumerate(pools):
            donor[hour == k] = rng.choice(pool, (hour == k).sum())
        fake.append([rmse(errors(both + [term(e, donor[t])])) for e in edges])

    # Paired calendar-day resampling of fixed validation predictions.
    days = times[t[val]].normalize()
    daily = pd.DataFrame({'same': actual[0], 'cross': actual[1], 'n': 1}, index=days).groupby(level=0).sum()
    draws = rng.integers(len(daily), size=(2000, len(daily)))
    sums = daily.to_numpy()[draws].sum(1)
    delta = np.sqrt(sums[:, 1]/sums[:, 2]) - np.sqrt(sums[:, 0]/sums[:, 2])
    lo, hi_ci = np.quantile(delta, [.025, .975])
    row = dict(fold=fold, horizon=h, max_gap_km=tolerance, n_train=train.sum(), n_val=val.sum(),
               eligible_val=mask[codes == 1].sum(), stations=len(np.unique(node[val])), days=len(daily),
               mean_gap_km=abs(dist[left[val]]-dist[right[val]]).mean(),
               local=rmse(errors(base)), both=rmse(static),
               cross_minus_same=rmse(actual[1])-rmse(actual[0]), ci_low=lo, ci_high=hi_ci)
    for k, group in enumerate(['same', 'cross']):
        row[group+'_only'] = rmse(errors(base + [diffs[k]]))
        row[group+'_wind'] = rmse(actual[k])
        row[group+'_random_median'] = np.median(np.array(fake)[:, k])
    return row


def main():
    a = dict(np.load(DEV/'dev_arrays.npz'))
    windows = dict(np.load(DEV/'dev_windows.npz'))
    nodes = pd.read_csv(DEV/'node_order.csv')
    np.testing.assert_array_equal(nodes.node_id, a['node_ids'])
    times = pd.DatetimeIndex(a['timestamps'])
    assert len(times) == 4637 and times.max() < pd.Timestamp('2026-06-07 20:00')
    wind = weather(nodes, times)
    first_train = windows['fold_1__codes'] == 0
    _, groups = np.unique(wind[first_train].transpose(1, 0, 2), axis=0, return_inverse=True)
    src, dst = a['edge_src'], a['edge_dst']
    same = groups[src] == groups[dst]
    np.testing.assert_array_equal(same, (wind[:, src] == wind[:, dst]).all(axis=(0, 2)))
    edges = pd.DataFrame({'source': nodes.dataset_name.values[src], 'target': nodes.dataset_name.values[dst],
                          'source_group': groups[src], 'target_group': groups[dst], 'same': same,
                          'km': a['edge_distance_km'], 'valid_hours': a['edge_valid'].sum(0)})
    edges.to_csv(OUT/'edges.csv', index=False)
    print(edges.groupby('same').agg({'km':['size','median'], 'valid_hours':'mean'}))
    pairs = match(dst, same, a['edge_distance_km'], a['edge_valid'])
    rows = [evaluate(a, windows, times, wind, pairs, f, h, gap)
            for gap in (0.5, np.inf) for h in (6, 1) for f in (1, 2, 3)]
    table = pd.DataFrame(rows)
    table.to_csv(OUT/'metrics.csv', index=False, float_format='%.7f')
    print(table.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
