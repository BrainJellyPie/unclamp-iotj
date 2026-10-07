"""Hyper-parameter selection for the label-free low-rank and Neighbor PV (PRX) baselines on the NextGen dev homes
(even indices). Cyprus and Great Britain are never used for tuning.

usage:  python tuning/tune_baselines.py <stage> [output.json]
stage 1 and stage 2 evaluate two successive grids; the selected values are the defaults in baselines.py.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from common import *
import baselines as BL

GRIDS = {1: dict(K=[1, 2], lam_up=[1.5, 2.0, 3.0, 4.0], prx_lam_up=[1.0, 2.0, 3.0]),
         2: dict(K=[1, 2, 3], lam_up=[6.0, 8.0, 12.0], prx_lam_up=[4.0, 6.0, 8.0])}

stage = int(sys.argv[1]) if len(sys.argv) > 1 else 2
out = sys.argv[2] if len(sys.argv) > 2 else f'tune_baselines_stage{stage}.json'
g = GRIDS[stage]
R = Region('nextgen'); dev = np.arange(0, R.N, 2)
scen = [('real', 1.0), ('real', 0.5), ('sim', 1.0)]
ys = [make_scenario(R, a, seed=0, source=src)['y'] for src, a in scen]
res = []
for nm, f in [('LR', BL.lowrank_brown), ('LRM', BL.lowrank_masked)]:
    for K in g['K']:
        for lu in g['lam_up']:
            v = [float(np.nanmean(nmae_homes(f(R, y, K=K, lam_up=lu), R.P, R.day, dev))) for y in ys]
            res.append(dict(m=nm, K=K, lam_up=lu, vals=v, mean=float(np.mean(v)))); print(res[-1], flush=True)
for lu in g['prx_lam_up']:
    v = [float(np.nanmean(nmae_homes(BL.proxy_pv(R, y, 1, lam_up=lu), R.P, R.day, dev))) for y in ys]
    res.append(dict(m='PRX', lam_up=lu, vals=v, mean=float(np.mean(v)))); print(res[-1], flush=True)
json.dump(res, open(out, 'w'), indent=1)
