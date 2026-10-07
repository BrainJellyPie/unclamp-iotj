"""Hyper-parameter development on NextGen dev homes (even indices) only: real batteries (adoption 1.0, 0.5) and
simulated batteries on the same homes (adoption 1.0). Cyprus and Great Britain are never used for tuning.

usage:  python tuning/tune_unclamp.py '[{"tau_q": 0.3}, {"tau_q": 0.4}]' tune_unclamp.json
(the first argument is a JSON list of configuration overrides of method.DEFAULT; mean dev-home NMAE is written to the output file)
"""
import os, sys, time, json, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from common import *
import method as M
R = Region('nextgen'); dev = np.arange(0, R.N, 2)
scen = [('real', 1.0), ('real', 0.5), ('sim', 1.0)]
data = []
for src, a in scen:
    sc = make_scenario(R, a, seed=0, source=src); data.append((sc['y'], M.decode_all(R, sc['y'], dict(M.DEFAULT))))
grid = json.loads(sys.argv[1])
out = sys.argv[2]
res = []
for cf in grid:
    t0 = time.time(); vals = []
    for (src, a), (y, dec) in zip(scen, data):
        d = dec if ('K_tap' not in cf and 'eps' not in cf) else M.decode_all(R, y, dict(M.DEFAULT, **cf))
        o = M.fit(R, y, cf, decoded=d)
        vals.append(float(np.nanmean(nmae_homes(o['P'], R.P, R.day, dev))))
    res.append(dict(cfg=cf, vals=vals, mean=float(np.mean(vals))))
    print(json.dumps(res[-1]), f'{time.time()-t0:.0f}s', flush=True)
    json.dump(res, open(out, 'w'), indent=1)
