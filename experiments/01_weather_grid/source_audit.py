"""Optional live Open-Meteo audit and one-hour Ridge comparison on frozen Policy B."""
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
GRAPH = ROOT / 'data/processed/graph'
POLICY = GRAPH / 'policy_b'
OUT = ROOT / 'reports/weather_graph_audit'
COLS = ['temperature', 'humidity', 'dew_point', 'pressure', 'wind_speed',
        'wind_direction', 'precipitation']


def archive(m):
    day = '2026-02-10'
    params = {k: ','.join(m[k].astype(str)) for k in ('latitude', 'longitude')}
    params.update(start_date=day, end_date=day, timezone='Asia/Kathmandu',
                  hourly='wind_speed_10m,wind_direction_10m,temperature_2m')
    for mode in ['default', 'nearest']:
        response = requests.get('https://archive-api.open-meteo.com/v1/archive',
                                params=params, timeout=45)
        response.raise_for_status()
        rows = response.json()
        assert len(rows) == len(m)
        m[mode] = [f"{x['latitude']},{x['longitude']}" for x in rows]
        lat, lon = [np.array([x[k] for x in rows]) for k in ('latitude', 'longitude')]
        m[mode + '_km'] = np.hypot((lat-m.latitude)*111.2,
                                     (lon-m.longitude)*111.2*np.cos(np.radians(m.latitude)))
        if mode == 'default':
            m['elevation_m'] = [x['elevation'] for x in rows]
            for i, row in zip(m.index, rows):
                h = row['hourly']
                stored = pd.read_csv(next((ROOT/'data/raw/weather'/m.at[i,'dataset_name']).glob('*2026.csv')),
                                     index_col='timestamp').loc[h['time']]
                m.at[i,'matched_hours'] = (stored[COLS[4:6]+['temperature']].values ==
                    np.array([h[k] for k in params['hourly'].split(',')]).T).all(axis=1).sum()
        params['cell_selection'] = 'nearest'


def weather(m, z, edges):
    times = pd.DatetimeIndex(z['timestamps'][z['split_codes'] < 2])
    frames = []
    for i, row in m.iterrows():
        folder = ROOT/'data/raw/weather'/row.dataset_name
        df = pd.concat(pd.read_csv(next(folder.glob(f'*{y}.csv')), parse_dates=['timestamp'])
                       for y in times.year.unique()).set_index('timestamp').loc[times]
        assert np.allclose(df[['latitude','longitude']], [row.latitude, row.longitude], rtol=0, atol=1e-6)
        frames.append(df[COLS].to_numpy())
    a = np.stack(frames)
    assert np.isfinite(a).all()
    ids = m.index.get_indexer(z['node_ids'])
    assert min(ids) >= 0
    m['context'] = m.index.isin(z['node_ids'])
    m['supervised'] = m.index.isin(z['node_ids'][z['supervised_node_mask']])
    for label, cols in [('wind',[4,5]), ('all',range(7))]:
        m[label+'_group'] = np.unique(a[:,:,cols],axis=0,return_inverse=True)[1]+1
    print(m.groupby('default').agg({'context':['size','sum'],'supervised':'sum',
          'wind_group':'nunique','matched_hours':'min'}).to_string())
    print(m.groupby('context')[['default_km','nearest_km']].describe().to_string())
    m.to_csv(OUT/'stations.csv',float_format='%.7f')
    a = a[ids]
    src, dst = edges
    print('nearest groups',m.loc[m.context,'nearest'].value_counts().to_dict())
    for name, cols in [(k,[j]) for j,k in enumerate(COLS)]+[('wind',[4,5]),('all',range(7))]:
        b = a[:,:,cols]
        print(name,'distinct series',len(np.unique(b,axis=0)), 'identical edges',
              (b[src]==b[dst]).all(axis=(1,2)).sum())
    winds = np.radians(a[:,:,5])
    uv = -a[:,:,4,None]*np.stack([np.sin(winds),np.cos(winds)],axis=-1)
    valid = z['input_valid_mask'][:len(times)]
    actual = z['node_features'][:len(times)]
    print('max wind component discrepancy',abs(actual[:,:,9:][valid]-uv.transpose(1,0,2)[valid]).max())
    for j, k in enumerate(COLS[:4]):
        print(k,'median edge correlation',np.median(np.corrcoef(a[:,:,j])[src,dst]))


def compare(z, edges, distances):
    w = pd.read_csv(POLICY/'policy_b_window_index.csv').query("split != 'test'")
    end = w.end_idx.to_numpy()
    valid = z['window_sequence_input_valid_mask'][w.window_id]
    mask = z['window_target_valid_mask'][w.window_id]
    assert not (mask & ~valid).any() and np.array_equal(mask.sum(1), w.supervised_target_node_count)
    train = (w.split.to_numpy()=='train')[np.where(mask)[0]]
    x = z['node_features']
    pm = x[:,:,0].astype(float)
    y = z['residual_targets'][end][mask].astype(float)
    local = np.column_stack([pm[end-i][mask] for i in range(24)])
    base = np.column_stack([local,x[end][mask][:,1:]])
    src,dst = edges
    scores = []

    def score(label, data):
        model = make_pipeline(StandardScaler(),Ridge(alpha=1.0))
        pred = model.fit(data[train], y[train]).predict(data[~train]) if data is not None else 0
        err = pred-y[~train]
        scores.append([label,abs(err).mean(),np.sqrt(np.mean(err**2))])

    score('Persistence',None)
    score('Local PM + calendar',base[:,:28])
    score('Local PM + calendar + weather',base)
    for split in ['train', 'validation']:
        use = (w.split == split).to_numpy()
        pm_now = pm[end]
        pairs = valid[:,src] & mask[:,dst] & use[:,None]
        print(split, 'median absolute neighbor PM gap',
              np.median(abs(pm_now[:,src]-pm_now[:,dst])[pairs]),
              'median supervised nodes', np.median(mask[use].sum(axis=1)))
    wind = z['edge_weights'][end]
    available = valid[:,src] & z['edge_valid_mask'][end]
    incoming = np.zeros(valid.shape)
    np.add.at(incoming.T,dst,np.where(available,wind,0.).T)
    fallback = np.where(incoming[:,dst]>0,wind,1.)
    for name, weight in [('Equal',np.ones_like(distances)),('Inverse distance',1/distances),
                         ('Wind',wind), ('Wind with equal fallback',fallback)]:
        weights = np.where(available,weight,0.)
        total = np.zeros(valid.shape)
        np.add.at(total.T,dst,weights.T)
        has = (total>0)[mask]
        print(name,'coverage train/val',has[train].mean(),has[~train].mean())
        features = [has]
        for lag in [0,1,2]:
            v = pm[end-lag]
            sums = np.zeros_like(total)
            np.add.at(sums.T,dst,(weights*np.where(weights>0,v[:,src],0.)).T)
            features.append(np.where(has,sums[mask]/np.where(has,total[mask],1)-v[mask],0))
        score(name+' availability only',np.column_stack([base,has]))
        score(name+' neighbor differences',np.column_stack([base,*features]))
        if name == 'Equal':
            equal = features
        if name == 'Wind':
            score('Equal and wind as separate features',np.column_stack([base,*equal,*features]))
    table = pd.DataFrame(scores,columns=['model','validation_mae','validation_rmse'])
    print(table.to_string(index=False))
    table.to_csv(OUT/'validation.csv',index=False)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    mapping = pd.read_csv(ROOT/'data/metadata/station_mapping.csv',index_col='node_id').query('model_usable').copy()
    arrays = np.load(POLICY/'policy_b_graph_arrays.npz')
    nodes = pd.Index(arrays['node_ids'])
    pairs = [arrays['edge_'+k+'_node_ids'] for k in ['source','target']]
    indices = [nodes.get_indexer(x) for x in pairs]
    assert min(map(min,indices)) >= 0
    graph = pd.read_csv(GRAPH/'static_graph.csv').set_index(['source_node_id','target_node_id'])
    dist = graph.loc[list(zip(*pairs)),'distance_km'].to_numpy()
    print('edge km',np.percentile(dist,[0,50,100]))
    archive(mapping)
    weather(mapping, arrays, indices)
    compare(arrays, indices, dist)
