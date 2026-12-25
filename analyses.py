"""Validation of the decoded types, convergence of the estimation, and conditions of use of two components.

usage: python analyses.py <phases | corrected | quantiles | updates | starts | conditions> [setting ...]
settings: act-real, act-sim, cyprus (100% battery adoption). Every analysis writes results/analyses/<name>_<setting>.json.
"""
import sys, os, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common
from common import *
import method as M
from reference import Objective, starting_values, reference_updates

OUT = os.path.join(HERE, 'results', 'analyses'); os.makedirs(OUT, exist_ok=True)
RAW = os.environ.get('UNCLAMP_RAW_DIR', os.path.join(HERE, 'raw'))
SETTINGS = {'act-real': ('nextgen', 'real'), 'act-sim': ('nextgen', 'sim'), 'cyprus': ('cyprus', 'sim')}


def load(name):
    reg, src = SETTINGS[name]; R = Region(reg); sc = make_scenario(R, 1.0, 0, source=src)
    return R, sc, sc['y'], M.decode_all(R, sc['y'], dict(M.DEFAULT))


def nmae(P, R): return float(np.nanmean(nmae_homes(P, R.P, R.day)))


def total_error(P, R):
    m = R.day[:, None] & np.isfinite(R.P); return float((P - R.P)[m].sum() / R.P[m].sum())


def write(kind, name, r):
    json.dump(r, open(f'{OUT}/{kind}_{name}.json', 'w'), indent=1); print(kind, name, json.dumps(r)[:1600], flush=True)


def phases(name):
    """battery operation, state of charge, and constraint validity in each decoded type"""
    R, sc, y, dec = load(name); flag, code, _, csg, _ = dec; B, S, P = sc['B'], sc['S'], R.P; day = R.day[:, None]; v = np.isfinite(y); hb = (flag & sc['hasb'])[None]
    ex = np.isin(code, (M.EQ, M.TP)) & v & hb; dv = v & day & hb; r = dict(homes=int(hb.sum()))
    types = {'exact': ex & day, 'charging clamp': (csg > 0) & dv, 'discharging clamp': (csg < 0) & dv}
    for k, m in types.items():
        b = B[m]; r[k] = dict(share=float(m.sum() / dv.sum()), idle=float(np.mean(np.abs(b) <= .1)), charging=float(np.mean(b > .1)), discharging=float(np.mean(b < -.1)))
    b = B[types['exact']]; p = P[types['exact']].sum(); r['net_energy'], r['absolute_energy'] = float(b.sum() / p), float(np.abs(b).sum() / p)
    r['above_0.5kW'], r['above_1kW'] = float(np.mean(np.abs(b) > .5)), float(np.mean(np.abs(b) > 1)); r['night_idle'] = float(np.mean(np.abs(B[ex & ~day]) <= .1))
    for k, m in (('exact imports', ex & day & (y > 0)), ('exact exports', ex & day & (y < 0))): r[k] = dict(idle=float(np.mean(np.abs(B[m]) <= .1)), absolute_energy=float(np.abs(B[m]).sum() / p))
    lo, hi = np.nanquantile(S, .01, 0), np.nanquantile(S, .99, 0); q = (S - lo) / (hi - lo); ee = types['exact'] & (y < 0)
    r['imports_bottom_tenth'], r['exports_top_tenth'] = float(np.nanmean(q[ex & (y > 0)] <= .1)), float(np.nanmean(q[ee] >= .9))
    st, en = R.day_bounds(); step = np.zeros_like(ee); anyx = dv & (y < -.05)
    for i in np.where(hb[0])[0]:
        for s, t in zip(st, en):
            E, f = np.where(anyx[s:t, i])[0], np.where(ee[s:t, i])[0]
            if len(E) and len(f) and f[0] > E[0]: step[s:t, i] = True
    for k, m in (('days_with_step', ee & step), ('days_without_step', ee & ~step)): r[k] = dict(share=float(m.sum() / ee.sum()), net_energy=float(B[m].sum() / P[m].sum()))
    cl = dv & (np.abs(y) < .05); r['clamps_with_phase'] = float(((csg != 0) & cl).sum() / cl.sum()); r['true_phase_found'] = [float(np.mean((csg > 0)[cl & (B > .1)])), float(np.mean((csg < 0)[cl & (B < -.1)]))]
    def limits(m):
        lo, hi = np.full(R.N, np.nan), np.full(R.N, np.nan)
        for i in range(R.N):
            if m[:, i].sum() > 50: lo[i], hi[i] = np.quantile(y[m[:, i], i], [.05, .95])
        return lo, hi
    lo, hi = limits(ex & ~day); l2, h2 = limits(ex & ~day & (np.abs(np.nan_to_num(B, nan=9)) <= .1)); r['median_limits'] = [float(np.nanmedian(lo)), float(np.nanmedian(hi))]; r['median_change_with_idle_nights_only'] = [float(np.nanmedian(np.abs(lo - l2))), float(np.nanmedian(np.abs(hi - h2)))]
    c, d = types['charging clamp'], types['discharging clamp']; r['load_within_limits'] = [float(np.mean((R.L >= lo[None])[c])), float(np.mean((R.L <= hi[None])[d]))]
    vl, vh = c & (P < lo[None]), d & (P > hi[None]); r['violations_with_opposite_phase'] = [float(np.mean(B[vl] < -.1)), float(np.mean(B[vh] > .1))]
    Ph = M.fit(R, y, None, decoded=dec)['P']; r['constraints_violated_by_estimate'] = [float(np.mean((Ph < lo[None])[c])), float(np.mean((Ph > hi[None])[d]))]
    a, b = (lo[None] - P)[types['charging clamp']], (P - hi[None])[types['discharging clamp']]; r['median_violation'] = [float(np.median(a[a > 0])), float(np.median(b[b > 0]))]
    if name.startswith('act'):                                              # homes that were not used to select the settings
        h = (np.arange(R.N) % 2 == 1)[None]; r['held_out'] = [float(np.mean(np.abs(B[types['exact'] & h]) <= .1)), float(np.mean(B[types['charging clamp'] & h] > .1)), float(np.mean(B[types['discharging clamp'] & h] < -.1))]
    write('phases', name, r)


def quantiles(name):
    """validity of the one-sided constraints and NMAE for different quantiles of the night load"""
    R, sc, y, dec = load(name); flag, code, _, csg, _ = dec; v = np.isfinite(y); dv = v & R.day[:, None] & (flag & sc['hasb'])[None]; r = {}
    for a, b in ((.02, .98), (.05, .95), (.10, .90), (.25, .75)):
        lo, hi = np.full(R.N, np.nan), np.full(R.N, np.nan)
        for i in range(R.N):
            m = (code[:, i] == M.EQ) & v[:, i] & ~R.day
            if m.sum() > 50: lo[i], hi[i] = np.quantile(y[m, i], [a, b])
        r[f'{a}-{b}'] = dict(lower=float(np.mean((R.P >= lo[None])[(csg > 0) & dv])), upper=float(np.mean((R.P <= hi[None])[(csg < 0) & dv])), nmae=nmae(M.fit(R, y, dict(hinge_q=(a, b)), decoded=dec)['P'], R))
    write('quantiles', name, r)


def corrected(name):
    """NMAE with decoded types corrected by the battery power"""
    R, sc, y, dec = load(name); flag, code, kidx, csg, phat = dec; B = np.nan_to_num(sc['B']); hb = sc['hasb'][None]; r = {}
    code = np.where(np.isin(code, (M.TP, M.RL)), M.EQ, code); sg = np.where(B > .05, 1, np.where(B < -.05, -1, 0))
    c2 = np.where(hb & (code == M.EQ) & (np.abs(B) > .1), M.NA, code); s2 = np.where((csg != 0) & hb, sg, csg)
    for k, c, s in (('decoded', code, csg), ('exact corrected', c2, csg), ('clamps corrected', code, s2), ('both corrected', c2, s2)):
        r[k] = nmae(M.fit(R, y, None, decoded=(flag, c.astype(np.int8), kidx, s.astype(np.int8), phat))['P'], R)
    v = np.isfinite(y); clamp = v & (np.abs(np.nan_to_num(y, nan=9)) < .05); idle = v & (np.abs(B) <= .1) & ~clamp   # every interval with an idle battery as exact
    c3 = np.where(hb, np.where(idle, M.EQ, np.where(clamp, M.CL, M.NA)), code); r['all idle intervals'] = nmae(M.fit(R, y, None, decoded=(flag, c3.astype(np.int8), kidx, csg, phat))['P'], R)
    c5 = np.where(hb & idle & R.day[:, None], M.EQ, code); r['idle daytime intervals added'] = nmae(M.fit(R, y, None, decoded=(flag, c5.astype(np.int8), kidx, csg, phat))['P'], R)
    ex = v & (y < -.05) & R.day[:, None]; c4 = code.copy(); st, en = R.day_bounds()                                   # exports of days without a full-charge step excluded
    for i in np.where(flag)[0]:
        for s_, e_ in zip(st, en):
            E = np.where(ex[s_:e_, i])[0]
            if len(E) and c4[s_ + E[0], i] == M.EQ: c4[s_ + E, i] = M.NA
    r['days without step excluded'] = nmae(M.fit(R, y, None, decoded=(flag, c4.astype(np.int8), kidx, csg, phat))['P'], R)
    write('corrected', name, r)


def updates(name):
    """effect of the approximations and convergence of the updates of UNCLAMP and of the reference updates"""
    R, sc, y, dec = load(name); O = Objective(R, y, dec); P30 = M.fit(R, y, None, decoded=dec)['P']; r = {'UNCLAMP, 30': dict(nmae=nmae(P30, R))}
    def last(it, kap, W, mu, wt):
        if it == 30: O.beta = float(np.median(wt[(wt > 0) & R.day[:, None]]))
    M.fit(R, y, dict(callback=last), decoded=dec); r['beta'] = O.beta
    for k, cfg in (('no scale step', dict(rescale=False)), ('bounded problem for kappa', dict(exact_kappa=True)), ('both', dict(rescale=False, exact_kappa=True)), ('bounded problem for mu', dict(exact_mu=True)),
                   ('constant beta', dict(beta=O.beta)), ('all four changes', dict(rescale=False, exact_kappa=True, exact_mu=True, beta=O.beta)), ('UNCLAMP, 100', dict(iters=100))):
        P = M.fit(R, y, cfg, decoded=dec)['P']; r[k] = dict(nmae=nmae(P, R), change=float(np.abs(P - P30).sum() / P30.sum()))
    tr, ref = [], []
    def trace(it, kap, W, mu, wt): P = O.pv(kap, W); tr.append((it, O.value(kap, W, mu, P), nmae(P, R)))
    M.fit(R, y, dict(iters=100, callback=trace), decoded=dec)
    reference_updates(O, *starting_values(O), iters=150, callback=lambda it, k, W, mu: ref.append((it, O.value(k, W, mu), nmae(O.pv(k, W), R))))
    P100 = M.fit(R, y, dict(iters=100), decoded=dec)['P']; k, W, _ = reference_updates(O, *starting_values(O), iters=150); r['UNCLAMP 100 against reference 150'] = float(np.abs(P100 - O.pv(k, W)).sum() / O.pv(k, W).sum())
    r['UNCLAMP'], r['reference'] = tr, ref; r['increases'] = [int((np.diff([t[1] for t in x]) > 0).sum()) for x in (tr, ref)]
    write('updates', name, r)


def starts(name):
    """perturbed starting values of UNCLAMP, and widely scattered starting values of the reference updates"""
    R, sc, y, dec = load(name); r = []
    for k in range(5):
        def f(kap, W, mu, rg=np.random.default_rng(k)):
            kap = np.where(R.day, np.clip(kap * rg.uniform(.7, 1.3) * (1 + rg.normal(0, .2, R.T)), .05, 1.4), 0.0)
            return kap, W * rg.uniform(.5, 1.5, (R.N, 1)), np.clip(mu * rg.uniform(.7, 1.3, (1, R.N)), .02, None)
        r.append(nmae(M.fit(R, y, dict(start=f), decoded=dec)['P'], R))
    O = Objective(R, y, dec); w = []
    def last(it, kap, W, mu, wt):
        if it == 30: O.beta = float(np.median(wt[(wt > 0) & R.day[:, None]]))
    M.fit(R, y, dict(callback=last), decoded=dec)
    for q in range(5):
        rng = np.random.default_rng(q); rng.uniform(.3, 1.1); rng.normal(0, .2, R.T); k, W, mu = starting_values(O, None if q == 0 else float(rng.uniform(.3, 1.1)))
        k = np.where(R.day, np.clip(k + rng.normal(0, .25, R.T), .05, 1.4), 0.0); W = W * rng.uniform(.3, 2, W.shape) + rng.uniform(0, .5, W.shape); mu = np.clip(mu * rng.uniform(.5, 1.5, (1, R.N)), .02, None)
        k, W, mu = reference_updates(O, k, W, mu, iters=60); w.append((O.value(k, W, mu), nmae(O.pv(k, W), R)))
    write('starts', name, dict(unclamp=r, reference=w))


def london_loads(n, seed=0):
    lc = pd.read_parquet(os.path.join(RAW, 'lcl', 'lcl0.parquet')); st = pd.to_datetime(lc['start'], format='%Y-%m-%d %H-%M-%S'); T = 17520; out = []
    i0 = ((pd.Timestamp('2013-01-01') - st) / pd.Timedelta('30min')).astype(int); ok = np.where(((i0 >= 0) & (i0 + T <= lc['target'].map(len))).values)[0]
    for j in np.random.default_rng(seed).permutation(ok):
        x = np.asarray(lc['target'].iloc[j], np.float32)[i0.iloc[j]:i0.iloc[j] + T] * 2
        if np.isnan(x).mean() > .02 or np.nanmean(x) < .12 or (x == 0).mean() > .05: continue
        out.append(x)
        if len(out) == n: break
    return np.stack(out, 1).astype(float)


def conditions(name):
    """full-charge test for smaller PV systems (act-sim, cyprus) and load loss with London loads (act-sim)"""
    reg, _ = SETTINGS[name]; R = Region(reg); P0 = R.P.copy(); r = {}; cache = common.CACHE
    def case(key, adoption=1.0):
        common.CACHE = os.path.join(cache, key); os.makedirs(common.CACHE, exist_ok=True); sc = make_scenario(R, adoption, 0, source='sim'); y = sc['y']; o = {}
        sur = np.nanquantile(np.where(R.day[:, None], R.P - R.L, np.nan), .999, axis=0); o['homes_surplus_above_rating'] = float(np.mean(sur > sc['specs'][:, 1])) if adoption == 1 else None
        for tag, cfg in (('full', {}), ('no full-charge test', dict(use_rl=False)), ('symmetric load loss', dict(tau_q=.5))):
            P = M.fit(R, y, cfg, decoded=M.decode_all(R, y, {**M.DEFAULT, **cfg}))['P']; o[tag] = dict(nmae=nmae(P, R), total_error=total_error(P, R))
        r[key] = o; print(key, o, flush=True)
    for s in (1.0, .7, .5, .35): R.P = P0 * s; case(f'pv{s}')
    if reg == 'nextgen':
        X = london_loads(R.N); doy = (R.local.dayofyear.values - 1 + 182) % 365; R.L = X[doy * 48 + R.hod]; R.P = P0 * .4   # winter aligned with winter
        for a in (1.0, .5, 0.0): case(f'london{a}', a)
    common.CACHE = cache; write('conditions', name, r)


if __name__ == '__main__':
    kind = sys.argv[1]
    for n in sys.argv[2:] or (['act-sim', 'cyprus'] if kind == 'conditions' else list(SETTINGS)): globals()[kind](n)
