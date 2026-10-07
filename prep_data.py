"""Build standardized region arrays for the BTM PV + battery study.

Outputs (in ./data):
  nextgen5.npz   5-min NextGen ACT (100 homes, 2018): L, P, B (real battery, + = charging), S (SoC kWh), specs
  nextgen{15,30,60}.npz  15-, 30- and 60-min aggregates of the same
  cyprus30.npz   Cyprus energy community (20 prosumers, 2016): L, P
  uk30.npz       Great Britain region: Sheffield Solar PV systems (2013) + London smart-meter loads (2013)
All arrays are (T, N) float32 in kW, with NaN for missing; `utc` holds int64 epoch seconds of interval starts.
"""
import glob, json, os, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data')
RAW = os.environ.get('UNCLAMP_RAW_DIR', os.path.join(HERE, 'raw'))   # downloaded source files (see README)
os.makedirs(OUT, exist_ok=True)


def nextgen():
    fs = sorted(glob.glob(f'{RAW}/nextgen/*.csv'), key=lambda f: int(os.path.basename(f).split('-')[0]))
    grid = pd.date_range('2017-12-31 13:00', '2018-12-31 12:55', freq='5min', tz='UTC')
    L, P, B, S, spec, ids = [], [], [], [], [], []
    for f in fs:
        d = pd.read_csv(f)
        d.index = pd.to_datetime(d['original index'], unit='s', utc=True)
        d = d[~d.index.duplicated()].reindex(grid)
        L.append(d['load power (kW)'].values); P.append(-d['solar power (kW)'].values)
        B.append(d['battery power (kW)'].values); S.append(d['battery SoC (kWh)'].values)
        first = d.dropna(subset=['solar capacity (kW)']).iloc[0]
        spec.append([first['solar capacity (kW)'], first['battery capacity (kWh)'], first['battery peak power (kW)']])
        ids.append(os.path.basename(f).split('.')[0])
    L, P, B, S = [np.stack(a, 1).astype(np.float32) for a in (L, P, B, S)]
    P = np.where(np.isnan(P), np.nan, np.clip(P, 0, None))
    utc = grid.as_unit('s').asi8.astype(np.int64)
    meta = dict(name='NextGen ACT', lat=-35.28, lon=149.13, tz='Australia/Sydney', ids=ids)
    np.savez_compressed(f'{OUT}/nextgen5.npz', L=L, P=P, B=B, S=S, spec=np.array(spec, np.float32), utc=utc, meta=json.dumps(meta))
    # 15/30/60-min aggregation: an interval is valid only when all of its 5-min samples are present
    T5, N = L.shape
    for res in (15, 30, 60):
        k = res // 5; Tk = T5 // k
        def agg(X):
            Y = X[:Tk * k].reshape(Tk, k, N)
            m = np.isnan(Y).any(1)
            return np.where(m, np.nan, np.nanmean(Y, 1)).astype(np.float32)
        Sk = S[:Tk * k].reshape(Tk, k, N)[:, -1, :]                 # SoC at end of the interval
        np.savez_compressed(f'{OUT}/nextgen{res}.npz', L=agg(L), P=agg(P), B=agg(B), S=Sk, spec=np.array(spec, np.float32),
                            utc=utc[::k][:Tk], meta=json.dumps(meta))
        print('nextgen', res, 'min', agg(L).shape, 'missing frac', np.isnan(agg(L) + agg(P) + agg(B)).mean().round(4))


def cyprus():
    x = pd.read_excel(f'{RAW}/cyprus/cyprus20.xlsx', sheet_name=None)
    grid = pd.date_range('2015-12-31 22:00', '2016-12-31 21:30', freq='30min', tz='UTC')
    L, P, ids = [], [], []
    for k, v in x.items():
        v.columns = [c.strip() for c in v.columns]
        t = pd.DatetimeIndex(pd.to_datetime(v['Timestamp']))
        amb = ~pd.Series(t).duplicated(keep='first').values   # first occurrence of a repeated hour = DST
        loc = t.tz_localize('Asia/Nicosia', ambiguous=amb, nonexistent='NaT')
        v = v.set_index(loc); v = v[v.index.notna()]; v = v[~v.index.duplicated()]
        v.index = v.index.tz_convert('UTC')
        v = v.reindex(grid)
        L.append(v['Consumption Energy (kWh)'].values / 1000 * 2); P.append(v['Production Energy (kWh)'].values / 1000 * 2); ids.append(k)
    L, P = np.stack(L, 1).astype(np.float32), np.stack(P, 1).astype(np.float32)
    meta = dict(name='Cyprus', lat=35.0, lon=33.3, tz='Asia/Nicosia', ids=ids)
    np.savez_compressed(f'{OUT}/cyprus30.npz', L=L, P=np.clip(P, 0, None), utc=grid.as_unit('s').asi8.astype(np.int64),
                        meta=json.dumps(meta))
    print('cyprus', L.shape, 'missing', np.isnan(L + P).mean().round(4), 'mean L', np.nanmean(L).round(3), 'max P', np.nanmax(P, 0).round(2))


def uk(radius_km=25.0, n_homes=100, seed=0):
    m = pd.read_csv(f'{RAW}/ukpv/metadata.csv', parse_dates=['start_datetime_GMT', 'end_datetime_GMT'])
    m = m[(m.start_datetime_GMT < '2013-01-01') & (m.end_datetime_GMT > '2014-01-01') & (m.kWp > 0.8) & (m.kWp < 6)]
    bad = pd.read_csv(f'{RAW}/ukpv/bad_data.csv')
    m = m[~m.ss_id.isin(bad.ss_id)]
    # densest disc: count systems within radius of each candidate centre
    lat, lon = np.radians(m.latitude_rounded.values), np.radians(m.longitude_rounded.values)
    def dist(a, b, c, d): return 6371 * 2 * np.arcsin(np.sqrt(np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2))
    cnt = np.array([(dist(lat[i], lon[i], lat, lon) < radius_km).sum() for i in range(len(m))])
    c = int(np.argmax(cnt)); sel = m[dist(lat[c], lon[c], lat, lon) < radius_km]
    print('UK centre', m.latitude_rounded.values[c], m.longitude_rounded.values[c], 'systems in disc', len(sel))
    grid = pd.date_range('2013-01-01 00:00', '2013-12-31 23:30', freq='30min', tz='UTC')
    import pyarrow.parquet as pq
    parts = []
    for mm in range(1, 13):
        t = pq.read_table(f'{RAW}/ukpv/2013_{mm:02d}.parquet', filters=[('ss_id', 'in', sel.ss_id.tolist())]).to_pandas()
        parts.append(t)
    d = pd.concat(parts)
    d['t'] = pd.to_datetime(d['datetime_GMT'], utc=True) - pd.Timedelta('30min')         # period-ending -> period start
    W = d.pivot_table(index='t', columns='ss_id', values='generation_Wh').reindex(grid) * 2 / 1000   # kW
    cov = W.notna().mean(); kWp = sel.set_index('ss_id').kWp
    # plausibility: coverage, no long stuck/zero periods in summer, peak not far above nameplate
    ok = (cov > 0.97) & (W.max() < 1.3 * kWp.reindex(W.columns)) & (W.loc['2013-06'].sum() > 0)
    W = W.loc[:, ok]
    ratio = W.sum() / kWp.reindex(W.columns) / 2                    # kWh per kWp
    W = W.loc[:, (ratio > 500) & (ratio < 1300)]
    rng = np.random.default_rng(seed)
    cols = rng.choice(W.columns.values, size=min(n_homes, W.shape[1]), replace=False)
    W = W[cols]
    # London loads: households covering 2013, 30-min kWh -> kW
    lc = pd.read_parquet(f'{RAW}/lcl/lcl0.parquet')
    st = pd.to_datetime(lc['start'], format='%Y-%m-%d %H-%M-%S')
    lens = lc['target'].map(len)
    i0 = ((pd.Timestamp('2013-01-01') - st) / pd.Timedelta('30min')).astype(int)
    okl = (i0 >= 0) & (i0 + len(grid) <= lens)
    cand = np.where(okl.values)[0]
    Ls = []
    for j in rng.permutation(cand):
        x = np.asarray(lc['target'].iloc[j], np.float32)[i0.iloc[j]: i0.iloc[j] + len(grid)] * 2
        if np.isnan(x).mean() > 0.02 or np.nanmean(x) < 0.12 or (x == 0).mean() > 0.05: continue
        Ls.append(x)
        if len(Ls) == W.shape[1]: break
    L = np.stack(Ls, 1)
    meta = dict(name='Great Britain', lat=float(m.latitude_rounded.values[c]), lon=float(m.longitude_rounded.values[c]), tz='Europe/London',
                ids=[int(x) for x in W.columns], pv_lat=sel.set_index('ss_id').latitude_rounded.reindex(W.columns).tolist(),
                pv_lon=sel.set_index('ss_id').longitude_rounded.reindex(W.columns).tolist(),
                orientation=sel.set_index('ss_id').orientation.reindex(W.columns).tolist(), tilt=sel.set_index('ss_id').tilt.reindex(W.columns).tolist(),
                kWp=kWp.reindex(W.columns).tolist())
    np.savez_compressed(f'{OUT}/uk30.npz', L=L.astype(np.float32), P=np.clip(W.values, 0, None).astype(np.float32),
                        utc=grid.as_unit('s').asi8.astype(np.int64), meta=json.dumps(meta))
    print('uk', L.shape, W.shape, 'missing P', np.isnan(W.values).mean().round(4), 'mean L', np.nanmean(L).round(3), 'mean kWp', np.mean(meta['kWp']).round(2))


if __name__ == '__main__':
    import sys
    which = sys.argv[1:] or ['nextgen', 'cyprus', 'uk']
    for w in which: globals()[w]()
