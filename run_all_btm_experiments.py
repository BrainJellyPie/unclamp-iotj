"""Full experiment driver for label-free BTM PV / battery disaggregation under battery-induced censoring.

usage:  python run_all_btm_experiments.py <experiment> [worker_id n_workers]
experiments: main, supervised, ablation, region_size, history, battery_size, controller (includes the export limit),
             resolution, examples
Each task writes results/<experiment>/<task-key>.json (skipped if present), so runs are resumable/parallel.
"""
import sys, os, json, time, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import method as M
import baselines as BL

OUT = os.path.join(HERE, 'results')
DATASETS = {'ng-real': ('nextgen', 'real'), 'ng-sim': ('nextgen', 'sim'), 'cyp-sim': ('cyprus', 'sim'), 'uk-sim': ('uk', 'sim')}
ADOPT = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = [0, 1, 2, 3, 4]
UNSUP = ['Ours', 'PH', 'LR', 'LRM', 'OSD', 'CSSS', 'PRX']
_REG = {}


def region(name, res=30):
    if (name, res) not in _REG: _REG[(name, res)] = Region(name, res)
    return _REG[(name, res)]


def seeds_for(a):
    return [0] if a in (0.0, 1.0) else SEEDS


def evaluate(R, sc, out, homes):
    P = R.P; day = R.day
    e = nmae_homes(out['P'], P, day, homes)
    hb = sc['hasb'][homes]
    res = dict(nmae=float(np.nanmean(e)), nmae_home=[None if not np.isfinite(x) else float(x) for x in e],
               nmae_batt=float(np.nanmean(e[hb])) if hb.any() else None, nmae_nobatt=float(np.nanmean(e[~hb])) if (~hb).any() else None,
               energy=float(np.nanmean(daily_energy_err(out['P'], P, R, homes))))
    agg_t = np.nansum(out['P'][:, homes], 1); agg_p = np.nansum(np.nan_to_num(P[:, homes]), 1)
    res['nmae_aggregate'] = float(np.abs(agg_t - agg_p)[day].sum() / agg_p[day].sum())
    if 'B' in out and hb.any():
        bh = homes[hb]; Bt = sc['B'][:, bh]; Bh = out['B'][:, bh]; m = np.isfinite(Bt)
        res['nmae_battery'] = float(np.abs(Bh[m] - Bt[m]).sum() / np.abs(Bt[m]).sum())
        bt = np.nan_to_num(Bt); bp = np.nan_to_num(Bh)
        res['corr_battery'] = float(np.mean([np.corrcoef(bp[:, k], bt[:, k])[0, 1] for k in range(len(bh)) if bp[:, k].std() > 0]))
    if 'L' in out:
        Lh = out['L'][:, homes]; Lt = R.L[:, homes]; m = np.isfinite(Lh) & np.isfinite(Lt) & day[:, None]
        res['nmae_load_day'] = float(np.abs(Lh[m] - Lt[m]).sum() / Lt[m].sum())
    if 'flag' in out:
        res['detect_acc'] = float(np.mean(out['flag'] == sc['hasb']))
    return res


def run_method(meth, R, sc, seed, ds, a, cfg=None):
    y = sc['y']; N = R.N
    homes = np.arange(N)
    t0 = time.time()
    if meth == 'Ours':
        o = M.fit(R, y, cfg)
        out = dict(P=o['P'], B=o['B'], L=o['L'], flag=o['flag'])
    elif meth == 'PH': out = dict(P=BL.perhome_clearsky(R, y))
    elif meth == 'LR': out = dict(P=BL.lowrank_brown(R, y))
    elif meth == 'LRM': out = dict(P=BL.lowrank_masked(R, y))
    elif meth in ('OSD', 'CSSS'):
        Ph = np.zeros_like(y); Bh = np.zeros_like(y)
        for i in range(N):
            spec = tuple(sc['specs'][i, :2]) if sc['hasb'][i] else None
            tag = f'{DATASETS[ds][1]}-b' if spec else 'n'
            Ph[:, i], Bh[:, i] = BL.convex_cached(R, y[:, i], i, meth.lower(), spec, tag)
        out = dict(P=Ph, B=Bh)
    elif meth == 'PRX':
        px = int(np.random.default_rng(100 + seed).integers(N))
        out = dict(P=BL.proxy_pv(R, y, px)); homes = np.setdiff1d(homes, [px])
    else:
        raise ValueError(meth)
    res = evaluate(R, sc, out, homes)
    res['sec'] = time.time() - t0
    return res, out


def task_file(exp, key):
    d = os.path.join(OUT, exp); os.makedirs(d, exist_ok=True)
    return os.path.join(d, key + '.json')


def save(exp, key, res):
    json.dump(res, open(task_file(exp, key), 'w'))


def done(exp, key):
    return os.path.exists(task_file(exp, key))


# ------------------------------------------------------------------------------------------------------------------
def exp_main(wid, nw):
    tasks = [(ds, a, s, m) for ds in DATASETS for a in ADOPT for s in seeds_for(a) for m in UNSUP]
    for k, (ds, a, s, m) in enumerate(tasks):
        if k % nw != wid: continue
        key = f'{ds}_a{a}_s{s}_{m}'
        if done('main', key): continue
        name, src = DATASETS[ds]; R = region(name)
        sc = make_scenario(R, a, s, source=src)
        res, _ = run_method(m, R, sc, s, ds, a)
        res.update(ds=ds, adoption=a, seed=s, method=m); save('main', key, res)
        print(key, round(res['nmae'], 3), f"{res['sec']:.0f}s", flush=True)


def exp_supervised(wid, nw, models=('LGBM', 'S2P')):
    """Same-region k-fold over homes (labels in the target region) and cross-region transfer (labels elsewhere)."""
    tasks = []
    for ds in DATASETS:
        for a in ADOPT:
            for s in seeds_for(a)[:3]:
                tasks.append((ds, a, s, 'LGBM-CV')); tasks.append((ds, a, s, 'LGBM-TR'))
                if a in (0.0, 0.5, 1.0) and s == 0: tasks.append((ds, a, s, 'S2P-CV')); tasks.append((ds, a, s, 'S2P-TR'))
    others = {'ng-real': ['cyp-sim', 'uk-sim'], 'ng-sim': ['cyp-sim', 'uk-sim'], 'cyp-sim': ['ng-real', 'uk-sim'], 'uk-sim': ['ng-real', 'cyp-sim']}
    for k, (ds, a, s, m) in enumerate(tasks):
        if k % nw != wid: continue
        key = f'{ds}_a{a}_s{s}_{m}'
        if done('main', key): continue
        name, src = DATASETS[ds]; R = region(name); sc = make_scenario(R, a, s, source=src); y = sc['y']
        t0 = time.time(); Ph = np.zeros_like(y)
        fit_pred = BL.lgbm_fit_predict if m.startswith('LGBM') else BL.s2p_fit_predict
        if m.endswith('CV'):
            folds = np.array_split(np.random.default_rng(s).permutation(R.N), 3)
            for f in folds:
                tr = np.setdiff1d(np.arange(R.N), f)
                Pf = fit_pred([R], [y], [tr], R, y, f, seed=s)
                Ph[:, f] = Pf[:, f]
        else:
            Rs, Ys, Hs = [], [], []
            for o in others[ds]:
                n2, s2 = DATASETS[o]; R2 = region(n2); sc2 = make_scenario(R2, a, s, source=s2)
                Rs.append(R2); Ys.append(sc2['y']); Hs.append(np.arange(R2.N))
            Ph = fit_pred(Rs, Ys, Hs, R, y, np.arange(R.N), seed=s)
        res = evaluate(R, sc, dict(P=Ph), np.arange(R.N)); res['sec'] = time.time() - t0
        res.update(ds=ds, adoption=a, seed=s, method=m); save('main', key, res)
        print(key, round(res['nmae'], 3), f"{res['sec']:.0f}s", flush=True)


ABL = {'Ours': {}, 'no-ratelimit': dict(use_rl=False), 'no-hinge': dict(use_hinge=False), 'symmetric-loss': dict(tau_q=0.5),
       'GHI-only': dict(use_basis=False), 'const-load': dict(use_profile=False), 'per-home-field': dict(shared=False),
       'no-decoding': dict(no_decode=True), 'mask-only': dict(use_rl=False, use_hinge=False)}


def exp_ablation(wid, nw):
    tasks = [(ds, 1.0, 0, v) for ds in DATASETS for v in ABL]
    tasks += [(ds, 0.5, s, v) for ds in ('ng-real', 'uk-sim') for s in (0, 1, 2) for v in ABL]
    for k, (ds, a, s, v) in enumerate(tasks):
        if k % nw != wid: continue
        key = f'{ds}_a{a}_s{s}_{v}'
        if done('ablation', key): continue
        name, src = DATASETS[ds]; R = region(name); sc = make_scenario(R, a, s, source=src)
        cfg = dict(ABL[v])
        t0 = time.time()
        if cfg.pop('no_decode', False):
            o = M.fit(R, sc['y'], cfg, hasb=np.zeros(R.N, bool))
        else:
            o = M.fit(R, sc['y'], cfg)
        res = evaluate(R, sc, dict(P=o['P'], B=o['B'], L=o['L'], flag=o['flag']), np.arange(R.N)); res['sec'] = time.time() - t0
        res.update(ds=ds, adoption=a, seed=s, variant=v); save('ablation', key, res)
        print(key, round(res['nmae'], 3), flush=True)


def exp_region_size(wid, nw):
    sizes = [1, 2, 5, 10, 20, 50, 100]
    tasks = [(ds, n, r) for ds in ('ng-real', 'uk-sim') for n in sizes for r in range(5 if n < 100 else 1)]
    for k, (ds, n, r) in enumerate(tasks):
        if k % nw != wid: continue
        key = f'{ds}_n{n}_r{r}'
        if done('region_size', key): continue
        name, src = DATASETS[ds]; R = region(name); sc = make_scenario(R, 1.0, 0, source=src)
        n_ = min(n, R.N)                                   # n = 100 means every home of the region
        homes = np.sort(np.random.default_rng(1000 * n + r).choice(R.N, n_, replace=False))
        Rs = subset_region(R, homes)
        o = M.fit(Rs, sc['y'][:, homes])
        so = dict(sc); so['hasb'] = sc['hasb'][homes]; so['B'] = sc['B'][:, homes]
        res = evaluate(Rs, so, dict(P=o['P']), np.arange(n_))
        lr = BL.lowrank_masked(Rs, sc['y'][:, homes]); res['nmae_LRM'] = float(np.nanmean(nmae_homes(lr, Rs.P, Rs.day)))
        res.update(ds=ds, n=n, rep=r); save('region_size', key, res)
        print(key, round(res['nmae'], 3), flush=True)


def subset_region(R, homes=None, tsel=None):
    """shallow copy of a region restricted to some homes and/or a contiguous block of days"""
    import copy
    Rs = copy.copy(R)
    if homes is not None:
        Rs.L, Rs.P = R.L[:, homes], R.P[:, homes]; Rs.N = len(homes)
    if tsel is not None:
        for a in ['L', 'P']: setattr(Rs, a, getattr(Rs, a)[tsel])
        for a in ['ghi', 'CS', 'basis', 'day', 'hod', 'month', 'dates', 'dow']: setattr(Rs, a, getattr(R, a)[tsel])
        Rs.utc = R.utc[tsel]; Rs.local = R.local[tsel]; Rs.T = len(tsel)
        Rs.dates = Rs.dates - Rs.dates.min()
    return Rs


def exp_history(wid, nw):
    lengths = [14, 30, 60, 120, 365]
    tasks = [(ds, Ld, r) for ds in ('ng-real', 'uk-sim') for Ld in lengths for r in range(4 if Ld < 365 else 1)]
    for k, (ds, Ld, r) in enumerate(tasks):
        if k % nw != wid: continue
        key = f'{ds}_d{Ld}_r{r}'
        if done('history', key): continue
        name, src = DATASETS[ds]; R = region(name); sc = make_scenario(R, 1.0, 0, source=src)
        nd = R.dates.max() + 1
        d0 = 0 if Ld >= nd else int(np.random.default_rng(10 * Ld + r).integers(0, nd - Ld))
        tsel = np.where((R.dates >= d0) & (R.dates < d0 + Ld))[0]
        Rs = subset_region(R, None, tsel)
        o = M.fit(Rs, sc['y'][tsel])
        so = dict(sc); so['B'] = sc['B'][tsel]
        res = evaluate(Rs, so, dict(P=o['P']), np.arange(R.N))
        lr = BL.lowrank_masked(Rs, sc['y'][tsel]); res['nmae_LRM'] = float(np.nanmean(nmae_homes(lr, Rs.P, Rs.day)))
        res.update(ds=ds, days=Ld, rep=r, d0=d0); save('history', key, res)
        print(key, round(res['nmae'], 3), flush=True)


def exp_battery_size(wid, nw):
    tasks = [(ds, cs, m) for ds in ('ng-sim', 'cyp-sim', 'uk-sim') for cs in (0.5, 1.0, 1.5, 2.0) for m in ('Ours', 'LRM', 'LR')]
    for k, (ds, cs, m) in enumerate(tasks):
        if k % nw != wid: continue
        key = f'{ds}_c{cs}_{m}'
        if done('battery_size', key): continue
        name, src = DATASETS[ds]; R = region(name); sc = make_scenario(R, 1.0, 0, source=src, cap_scale=cs)
        res, _ = run_method(m, R, sc, 0, ds, 1.0)
        res['censored_frac'] = float(np.nanmean(np.abs(sc['y'][R.day]) < 0.05))
        res.update(ds=ds, cap_scale=cs, method=m); save('battery_size', key, res)
        print(key, round(res['nmae'], 3), flush=True)


def exp_controller(wid, nw):
    tasks = [(ds, ct, m) for ds in ('ng-sim', 'cyp-sim', 'uk-sim') for ct in ('sc', 'reserve', 'tou', 'vpp') for m in ('Ours', 'LRM', 'LR')]
    tasks += [(ds, 'export-limit', m) for ds in ('ng-real', 'ng-sim', 'cyp-sim', 'uk-sim') for m in ('Ours', 'LRM', 'LR')]
    for k, (ds, ct, m) in enumerate(tasks):
        if k % nw != wid: continue
        key = f'{ds}_{ct}_{m}'
        if done('controller', key): continue
        name, src = DATASETS[ds]; R = region(name)
        if ct == 'export-limit':
            lim = {'nextgen': 3.0, 'cyprus': 3.0, 'uk': 1.5}[name]
            sc = make_scenario(R, 1.0, 0, source=src, export_limit=lim)
        else:
            sc = make_scenario(R, 1.0, 0, source=src, controller=ct)
        res, _ = run_method(m, R, sc, 0, ds, 1.0)
        res.update(ds=ds, controller=ct, method=m); save('controller', key, res)
        print(key, round(res['nmae'], 3), flush=True)


def exp_resolution(wid, nw):
    tasks = [(res_, a, m) for res_ in (5, 15, 30, 60) for a in (1.0, 0.5) for m in ('Ours', 'LRM', 'LR')]
    for k, (res_, a, m) in enumerate(tasks):
        if k % nw != wid: continue
        key = f'ng-real_r{res_}_a{a}_{m}'
        if done('resolution', key): continue
        R = region('nextgen', res_); sc = make_scenario(R, a, 0, source='real')
        res, _ = run_method(m, R, sc, 0, 'ng-real', a)
        res.update(res_min=res_, adoption=a, method=m); save('resolution', key, res)
        print(key, round(res['nmae'], 3), flush=True)


def exp_examples(wid, nw):
    """Full outputs for reconstruction figures and decoder analysis (NextGen real batteries, all homes have one)."""
    if wid != 0: return
    d = os.path.join(OUT, 'examples'); os.makedirs(d, exist_ok=True)
    fn = os.path.join(d, 'ng-real_a1.0.npz')
    if os.path.exists(fn): return
    R = region('nextgen'); sc = make_scenario(R, 1.0, 0, source='real'); y = sc['y']
    o = M.fit(R, y)
    lrm = BL.lowrank_masked(R, y)
    cs = np.zeros_like(y); osd = np.zeros_like(y); csb = np.zeros_like(y); osb = np.zeros_like(y)
    for i in range(R.N):
        spec = tuple(sc['specs'][i, :2])
        cs[:, i], csb[:, i] = BL.convex_cached(R, y[:, i], i, 'csss', spec, 'real-b')
        osd[:, i], osb[:, i] = BL.convex_cached(R, y[:, i], i, 'osd', spec, 'real-b')
    # daily energies
    dd = R.dates; nd = dd.max() + 1
    def daily(X): return np.stack([np.bincount(dd, weights=np.nan_to_num(X[:, i]), minlength=nd) * R.dt for i in range(R.N)], 1)
    np.savez_compressed(fn, y=y.astype(np.float32), P=R.P.astype(np.float32), L=R.L.astype(np.float32), B=sc['B'].astype(np.float32),
                        S=sc['S'].astype(np.float32), Ph=o['P'].astype(np.float32), Bh=o['B'].astype(np.float32), Lh=o['L'].astype(np.float32),
                        Sh=o['SoC'].astype(np.float32), Eh=o['E'], spec=R.spec, code=o['code'], csign=o['csign'], kidx=M.decode_all(R, y, dict(M.DEFAULT))[2],
                        tau=o['tau'], rho=o['rho'], phat=o['phat'], W=o['W'], kappa=o['kappa'], P_lrm=lrm.astype(np.float32), P_csss=cs.astype(np.float32),
                        P_osd=osd.astype(np.float32), B_csss=csb.astype(np.float32), B_osd=osb.astype(np.float32),
                        dP=daily(R.P), dPh=daily(o['P']), dP_lrm=daily(lrm), utc=R.utc.asi8, hod=R.hod, day=R.day, dates=R.dates, month=R.month)
    print('examples saved', flush=True)
    # battery-detection score (share of daytime/evening intervals inside clamp runs) for every region at 50% adoption
    out = {}
    for ds, (name, src) in DATASETS.items():
        R2 = region(name); sc2 = make_scenario(R2, 0.5, 0, source=src); y2 = sc2['y']
        ev = R2.day | ((R2.local.hour >= 17) & (R2.local.hour < 23)); run = 3; sc_ = []
        for i in range(R2.N):
            c = np.abs(np.nan_to_num(y2[:, i], nan=9.0)) < 0.05
            d_ = np.diff(np.r_[0, c.astype(np.int8), 0]); st, en = np.where(d_ == 1)[0], np.where(d_ == -1)[0]
            inrun = np.zeros(R2.T, bool)
            for a_, b_ in zip(st, en):
                if b_ - a_ >= run: inrun[a_:b_] = True
            sc_.append(float(inrun[ev].mean()))
        out[ds] = dict(score=sc_, hasb=sc2['hasb'].tolist())
    json.dump(out, open(os.path.join(d, 'detect_scores.json'), 'w'))


if __name__ == '__main__':
    exp = sys.argv[1]
    wid, nw = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    globals()[f'exp_{exp}'](wid, nw)
