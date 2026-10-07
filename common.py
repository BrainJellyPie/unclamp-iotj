"""Shared utilities: region loading, clear-sky / plane-of-array basis, battery simulation, metrics."""
import json, os, warnings, zlib, numpy as np, pandas as pd
import pvlib
from numba import njit

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
CACHE = os.path.join(HERE, 'cache'); os.makedirs(CACHE, exist_ok=True)

# tilt of the orientation basis and equator-facing azimuth (pvlib convention: degrees east of north)
GEO = {'nextgen': dict(tilt=22.0, eq_az=0.0), 'cyprus': dict(tilt=27.0, eq_az=180.0), 'uk': dict(tilt=35.0, eq_az=180.0)}


def clearsky_basis(utc_start, step_min, lat, lon, tilt, eq_az, sub=6):
    """Interval-averaged clear-sky GHI and plane-of-array irradiance for four orientations
    (east, equator-facing, west, horizontal). Returns ghi (T,), basis (T, 4), both in W/m2."""
    T = len(utc_start)
    off = pd.to_timedelta((np.arange(sub) + 0.5) * step_min / sub, unit='min')
    tt = pd.DatetimeIndex(np.repeat(utc_start.values, sub)) + np.tile(off, T)
    loc = pvlib.location.Location(lat, lon)
    sp = loc.get_solarposition(tt)
    cs = loc.get_clearsky(tt, model='ineichen', solar_position=sp)
    cols = []
    for tl, az in [(tilt, (eq_az - 90) % 360), (tilt, eq_az), (tilt, (eq_az + 90) % 360), (0.0, 180.0)]:
        poa = pvlib.irradiance.get_total_irradiance(tl, az, sp['apparent_zenith'], sp['azimuth'], cs['dni'], cs['ghi'], cs['dhi'],
                                                    model='isotropic')
        aoi = pvlib.irradiance.aoi(tl, az, sp['apparent_zenith'], sp['azimuth'])
        beam = np.nan_to_num(poa['poa_direct'].values) * np.nan_to_num(pvlib.iam.physical(aoi.values))   # glass reflection
        cols.append(beam + 0.95 * np.nan_to_num(poa['poa_diffuse'].values))
    Bm = np.stack(cols, 1).reshape(T, sub, -1).mean(1)
    ghi = cs['ghi'].values.reshape(T, sub).mean(1)
    return ghi, np.clip(Bm, 0, None)


class Region:
    """Container for one region at one resolution. Arrays are (T, N)."""

    def __init__(self, name, res=30, quality=True):
        self.name, self.res = name, res
        f = {'nextgen': f'nextgen{res}.npz', 'cyprus': 'cyprus30.npz', 'uk': 'uk30.npz'}[name]
        d = np.load(os.path.join(DATA, f), allow_pickle=False)
        self.meta = json.loads(str(d['meta']))
        self.L, self.P = d['L'].astype(np.float64), d['P'].astype(np.float64)
        self.B_real = d['B'].astype(np.float64) if 'B' in d else None
        self.S_real = d['S'].astype(np.float64) if 'S' in d else None
        self.spec = d['spec'].astype(np.float64) if 'spec' in d else None   # PV kW, battery kWh, battery kW
        self.utc = pd.to_datetime(d['utc'], unit='s', utc=True)
        keep = ~np.isnan(self.L + self.P).all(0)                              # (one Cyprus prosumer has no data)
        self.orig_idx = np.where(keep)[0]
        self._select(keep)
        self.T, self.N = self.L.shape
        self.dt = res / 60.0
        g = GEO[name]
        ck = os.path.join(CACHE, f'cs_{name}_{res}.npz')
        if os.path.exists(ck):
            z = np.load(ck); ghi, basis = z['ghi'], z['basis']
        else:
            ghi, basis = clearsky_basis(self.utc, res, self.meta['lat'], self.meta['lon'], g['tilt'], g['eq_az'])
            np.savez(ck, ghi=ghi, basis=basis)
        self.ghi = ghi
        self.CS = ghi / ghi.max()
        self.basis = basis / basis.max(0, keepdims=True)
        self.day = ghi > 10.0
        lt = self.utc.tz_convert(self.meta['tz'])
        self.local = lt
        self.hod = (lt.hour * (60 // res) + lt.minute // res).values.astype(np.int64)
        self.nh = 24 * 60 // res
        self.month = (lt.month - 1).values.astype(np.int64)
        self.dates = pd.factorize(lt.normalize())[0].astype(np.int64)
        self.dow = lt.dayofweek.values
        # data quality: drop PV systems with an outage (daily PV < 2% of the regional median on producing days)
        # lasting at least 7 consecutive days; such labels describe a broken inverter, not the household
        if quality:
            d = self.dates; nd = d.max() + 1
            dayE = np.stack([np.bincount(d, weights=np.nan_to_num(self.P[:, i]) * self.day, minlength=nd) for i in range(self.N)], 1)
            reg = np.nanmedian(dayE, 1)
            ok = np.ones(self.N, bool)
            for i in range(self.N):
                z = (dayE[:, i] < 0.02 * np.maximum(reg, 1e-6)) & (reg > 0.5)
                run = mx = 0
                for v in z:
                    run = run + 1 if v else 0; mx = max(mx, run)
                ok[i] = mx < 7
            self.dropped = self.orig_idx[~ok].tolist()
            self.orig_idx = self.orig_idx[ok]
            self._select(ok)
            self.N = self.L.shape[1]

    def _select(self, keep):
        self.L, self.P = self.L[:, keep], self.P[:, keep]
        for a in ('B_real', 'S_real'):
            if getattr(self, a) is not None: setattr(self, a, getattr(self, a)[:, keep])
        if self.spec is not None: self.spec = self.spec[keep]
        for k in ('ids', 'pv_lat', 'pv_lon', 'orientation', 'tilt', 'kWp'):
            if k in self.meta: self.meta[k] = [x for x, kk in zip(self.meta[k], keep) if kk]

    def day_bounds(self):
        d = self.dates
        s = np.r_[0, np.where(np.diff(d))[0] + 1]
        return s, np.r_[s[1:], len(d)]


# ----------------------------------------------------------------------------------------------------------------
# Battery simulation (used for the semi-synthetic regions). Sign convention: b > 0 charging.
# ----------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _sim(L, P, dt, E, pc, pd_, eta, smin, scv, soc0, mode, res_soc, tou_start, tou_end, tou_target, hod, vpp, noise):
    T = L.shape[0]; b = np.zeros(T); s = np.zeros(T); soc = soc0 * E
    for t in range(T):
        x = P[t] - L[t]
        if np.isnan(x):
            b[t] = np.nan; s[t] = soc; continue
        lo = smin * E
        if mode == 1: lo = res_soc * E                                  # backup reserve
        # charge limit with constant-voltage taper above scv
        frac = soc / E
        cmax = pc
        if frac > scv: cmax = pc * max(0.0, (1.0 - frac) / (1.0 - scv))
        cmax = min(cmax, (E - soc) / (eta * dt))
        dmax = min(pd_, max(0.0, (soc - lo) * eta / dt))
        if mode == 2 and (hod[t] >= tou_start or hod[t] < tou_end) and frac < tou_target:   # off-peak grid charging
            c = min(pc, (tou_target * E - soc) / (eta * dt)); bt = max(c, 0.0)
        elif mode == 3 and vpp[t] > 0:                                  # aggregator dispatch: discharge at rated power
            bt = -dmax
        elif x > 0:
            bt = min(x, cmax)
        else:
            bt = -min(-x, dmax)
        if bt != 0.0: bt += noise[t]
        if bt > 0: soc += eta * bt * dt
        else: soc += bt * dt / eta
        soc = min(max(soc, 0.0), E)
        b[t] = bt; s[t] = soc
    return b, s


def simulate_battery(L, P, dt, E, pc, pd_=None, eta=0.96, smin=0.05, scv=0.9, soc0=0.5, controller='sc', hod=None,
                     res_soc=0.3, tou=(46, 12, 0.8), vpp=None, noise_kw=0.0, rng=None):
    """Self-consumption controller with CC-CV taper; optional reserve / time-of-use grid charging / VPP dispatch.
    L, P: (T,) kW at step dt (h). Returns battery power b (kW, + charge) and SoC (kWh, end of step)."""
    pd_ = pc if pd_ is None else pd_
    mode = {'sc': 0, 'reserve': 1, 'tou': 2, 'vpp': 3}[controller]
    T = len(L)
    hod = np.zeros(T, np.int64) if hod is None else hod.astype(np.int64)
    vpp = np.zeros(T) if vpp is None else vpp.astype(np.float64)
    noise = np.zeros(T) if noise_kw <= 0 else rng.normal(0, noise_kw, T)
    return _sim(np.asarray(L, np.float64), np.asarray(P, np.float64), dt, E, pc, pd_, eta, smin, scv, soc0, mode, res_soc,
                tou[0], tou[1], tou[2], hod, vpp, noise)


BATT_MENU = [(6.4, 2.4), (6.5, 3.3), (9.8, 5.0), (10.0, 3.3), (13.5, 5.0), (7.7, 3.0), (9.5, 3.6), (5.2, 2.6)]


def draw_battery(rng, scale=1.0):
    E, p = BATT_MENU[rng.integers(len(BATT_MENU))]
    return E * scale, p, float(rng.uniform(0.85, 0.95)), float(rng.uniform(0.03, 0.12))


def home_battery_spec(name, i, cap_scale=1.0):
    """Battery fitted to home i of a semi-synthetic region: fixed per home (independent of the adoption seed)."""
    rs = np.random.default_rng(zlib.crc32(name.encode()) % 10007 * 1000 + i)
    E, p, scv, smin = draw_battery(rs, cap_scale)
    return E, p, scv, smin, rs


def make_scenario(R, adoption, seed, source='sim', controller='sc', cap_scale=1.0, export_limit=None, noise_kw=0.02, homes=None):
    """Net load y (T, N), battery flags, true battery power and SoC for one scenario.
    source='real' uses the measured NextGen battery operation; 'sim' simulates a battery per home on the measured load
    and PV (battery size fixed per home; the seed only decides which homes have one)."""
    rng = np.random.default_rng(seed)
    N = R.N
    hasb = np.zeros(N, bool)
    k = int(round(adoption * N)); hasb[rng.permutation(N)[:k]] = True
    Bt = np.zeros_like(R.L); St = np.full_like(R.L, np.nan); specs = np.full((N, 3), np.nan)
    if source == 'real':
        Bt[:, hasb] = np.nan_to_num(R.B_real[:, hasb]) * np.isfinite(R.B_real[:, hasb]) + np.where(np.isfinite(R.B_real[:, hasb]), 0, np.nan)
        St[:, hasb] = R.S_real[:, hasb]; specs[hasb] = R.spec[hasb][:, [1, 2, 2]]
    else:
        key = f'{R.name}-{controller}-{cap_scale}-{noise_kw}'
        for i in np.where(hasb)[0]:
            oi = int(R.orig_idx[i])
            ck = os.path.join(CACHE, 'batt', f'{R.name}_{R.res}_{controller}_{cap_scale}_{noise_kw}_{oi}.npz')
            if os.path.exists(ck):
                z = np.load(ck); b, s, sp = z['b'], z['s'], z['sp']
            else:
                E, p, scv, smin, rs = home_battery_spec(R.name, oi, cap_scale)
                vpp = None
                if controller == 'vpp':                                      # ~3 evening events per month, 1-2 h each
                    vpp = np.zeros(R.T)
                    ev = rs.choice(np.where((R.hod >= 34) & (R.hod <= 38))[0], size=int(R.T / R.nh / 10), replace=False)
                    for e in ev: vpp[e:e + rs.integers(2, 5)] = 1
                b, s = simulate_battery(np.nan_to_num(R.L[:, i], nan=0.3), np.nan_to_num(R.P[:, i]), R.dt, E, p, smin=smin, scv=scv,
                                        controller=controller, hod=R.hod, vpp=vpp, noise_kw=noise_kw, rng=rs)
                sp = np.array([E, p, p])
                os.makedirs(os.path.dirname(ck), exist_ok=True); np.savez(ck, b=b, s=s, sp=sp)
            Bt[:, i] = b; St[:, i] = s; specs[i] = sp
    y = R.L - R.P + Bt
    if export_limit is not None:
        y = np.maximum(y, -export_limit)
    return dict(y=y, hasb=hasb, B=Bt, S=St, specs=specs)


# ----------------------------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------------------------
def nmae_homes(Ph, P, day, homes=None):
    """Daytime normalized MAE per home: sum|Ph - P| / sum P over valid daytime steps."""
    homes = np.arange(P.shape[1]) if homes is None else homes
    out = np.full(len(homes), np.nan)
    for j, i in enumerate(homes):
        m = day & ~np.isnan(P[:, i]) & ~np.isnan(Ph[:, i])
        if P[m, i].sum() > 0: out[j] = np.abs(Ph[m, i] - P[m, i]).sum() / P[m, i].sum()
    return out


def daily_energy_err(Ph, P, R, homes=None):
    homes = np.arange(P.shape[1]) if homes is None else homes
    out = []
    for i in homes:
        m = ~np.isnan(P[:, i]) & ~np.isnan(Ph[:, i])
        e = pd.DataFrame({'h': np.where(m, Ph[:, i], np.nan), 'p': np.where(m, P[:, i], np.nan), 'd': R.dates}).groupby('d').sum()
        e = e[e.p > 0.5]
        out.append(np.abs(e.h - e.p).sum() / e.p.sum())
    return np.array(out)
