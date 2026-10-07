"""Baselines for behind-the-meter PV disaggregation from net load (label-free unless stated).

PH     per-home clear-sky regression: night baseline + fixed clear-sky scale
LR     shared low-rank factorisation of (night baseline - y): regional shared solar coefficients (Brown-style)
LRM    LR with near-zero (clamped) entries masked out
CSSS   contextually supervised source separation (Wytock & Kolter): PV ~ clear-sky regressors, load ~ hour-of-week
       regressors, battery component with power/energy constraints (battery specification given), per home
OSD    optimal signal decomposition (Meyers & Boyd style): PV = clear-sky x smooth per-home clear-sky index, load =
       daily-periodic smooth + sparse spikes, battery component with power/energy constraints, per home
PRX    proxy regression with one metered PV system in the region (one label), clamped entries masked
LGBM   gradient boosting on net-load windows (supervised; same-region k-fold or cross-region transfer)
S2P    sequence-to-point CNN on net-load windows (supervised; same-region k-fold or cross-region transfer)
"""
import os, time, numpy as np
from common import CACHE

N_THREADS = 1   # a fixed thread count keeps the LightGBM and Seq2Point results reproducible


def night_base(y, day):
    T, N = y.shape
    return np.array([np.nanmedian(y[~day, i]) if np.isfinite(y[~day, i]).any() else 0.3 for i in range(N)])


def perhome_clearsky(R, y):
    day = R.day; base = night_base(y, day)
    Ph = np.zeros_like(y)
    for i in range(R.N):
        m = day & np.isfinite(y[:, i])
        z = base[i] - y[m, i]; c = max(0.0, (R.CS[m] * z).sum() / (R.CS[m] ** 2).sum())
        Ph[day, i] = c * R.CS[day]
    return Ph


def lowrank(R, y, mask, base, K=1, lam_up=2.0, iters=80, seed=0):
    """Weighted NMF of Z = base - y on the entries in `mask` with an asymmetric (upper-quantile-like) weight."""
    day = R.day; T, N = y.shape
    Z = np.clip(base[None] - np.nan_to_num(y, nan=0.0), 0, None)
    Mk = (mask & np.isfinite(y)).astype(float)
    rng = np.random.default_rng(seed)
    G = np.abs(rng.normal(size=(T, K))) * R.CS[:, None] + 1e-3; A = np.abs(rng.normal(size=(N, K))) + 0.1
    for _ in range(iters):
        M = G @ A.T; Wt = np.where(Z > M, lam_up, 1.0) * Mk
        G *= ((Wt * Z) @ A) / ((Wt * M) @ A + 1e-9); G *= day[:, None]
        M = G @ A.T; Wt = np.where(Z > M, lam_up, 1.0) * Mk
        A *= ((Wt * Z).T @ G) / ((Wt * M).T @ G + 1e-9)
    return G @ A.T


def lowrank_brown(R, y, K=3, lam_up=12.0):
    base = night_base(y, R.day)
    return lowrank(R, y, np.repeat(R.day[:, None], y.shape[1], 1), base, K, lam_up)


def lowrank_masked(R, y, K=3, lam_up=12.0, eps=0.05):
    base = night_base(y, R.day)
    return lowrank(R, y, R.day[:, None] & (np.abs(y) > eps), base, K, lam_up)


def proxy_pv(R, y, proxy_idx, eps=0.05, lam_up=6.0, iters=30):
    """One metered PV system in the region: P_i = a_i * P_proxy, a_i by asymmetric LS on unclamped daytime entries."""
    day = R.day; base = night_base(y, day)
    pr = np.nan_to_num(R.P[:, proxy_idx]); pr = pr / max(pr.max(), 1e-6)
    Ph = np.zeros_like(y)
    for i in range(R.N):
        m = day & np.isfinite(y[:, i]) & (np.abs(y[:, i]) > eps)
        z = base[i] - y[m, i]; x = pr[m]; a = max((x * z).sum() / max((x * x).sum(), 1e-9), 0)
        for _ in range(iters):
            w = np.where(z > a * x, lam_up, 1.0)
            a = max((w * x * z).sum() / max((w * x * x).sum(), 1e-9), 0)
        Ph[:, i] = a * pr * day
    return Ph


# ----------------------------------------------------------------------------------------------------------------
# convex per-home decompositions (monthly chunks, cvxpy + Clarabel)
# ----------------------------------------------------------------------------------------------------------------
def _chunks(R):
    m = R.month
    b = np.r_[0, np.where(np.diff(m))[0] + 1, len(m)]
    return [(b[k], b[k + 1]) for k in range(len(b) - 1)]


def convex_home(R, yi, kind, spec=None, alpha=None):
    """Per-home convex source separation. kind in {'csss', 'osd'}. spec=(E, p) for a battery home, None otherwise.
    Returns P_hat (T,), b_hat (T,)."""
    import cvxpy as cp
    T = len(yi); Ph = np.zeros(T); bh = np.zeros(T); dt = R.dt
    Bk = R.basis; nh = R.nh
    chunks = [(0, T)] if kind == 'csss' else _chunks(R)        # CSSS needs the seasonal variation of the clear-sky shape
    for s, e in chunks:
        idx = np.arange(s, e); n = len(idx)
        yy = yi[idx]; v = np.isfinite(yy); yv = np.nan_to_num(yy)
        dmask = R.day[idx].astype(float)
        P = cp.Variable(n, nonneg=True); L = cp.Variable(n, nonneg=True)
        cons = [cp.multiply(1 - dmask, P) == 0]
        obj = 0
        if spec is not None:
            E, p = spec
            bc = cp.Variable(n, nonneg=True); bd = cp.Variable(n, nonneg=True); S = cp.Variable(n + 1)
            cons += [bc <= p, bd <= p, S[1:] == S[:-1] + dt * (0.96 * bc - bd / 0.96), S >= 0.05 * E, S <= E]
            b = bc - bd
            obj += 0.02 * cp.sum(bc + bd)
        else:
            b = 0
        r = yv - (L - P + b)
        if kind == 'csss':
            th = cp.Variable(Bk.shape[1], nonneg=True)
            hw = (R.hod[idx] + nh * (R.dow[idx] >= 5)).astype(int)
            import scipy.sparse as sps
            X = sps.csr_matrix((np.ones(n), (np.arange(n), hw)), shape=(n, 2 * nh))
            Xm = sps.csr_matrix((np.ones(n), (np.arange(n), R.month[idx])), shape=(n, 12))
            tl = cp.Variable(2 * nh); tm = cp.Variable(12)
            obj += 50 * cp.sum_squares(cp.multiply(v, r)) + 1.0 * cp.sum_squares(P - Bk[idx] @ th) + 0.5 * cp.norm1(L - X @ tl - Xm @ tm)
        else:                                                 # osd
            g = cp.Variable(n, nonneg=True)
            cs = R.CS[idx]
            per = cp.Variable(nh); Lper = per[R.hod[idx]]
            sp = cp.Variable(n, nonneg=True)
            cons += [P == cp.multiply(cs, g) * 1.0, L == Lper + sp, g <= 12.0]
            dg = cp.multiply(dmask[1:] * dmask[:-1], g[1:] - g[:-1])
            obj += 20 * cp.norm1(cp.multiply(v, r)) + 5.0 * cp.sum_squares(dg) + 1.0 * cp.norm1(sp) + 0.5 * cp.sum_squares(cp.diff(per, 2))
        prob = cp.Problem(cp.Minimize(obj), cons)
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception:
            prob.solve(solver=cp.SCS, max_iters=5000)
        if P.value is not None:
            Ph[idx] = np.clip(P.value, 0, None)
            if spec is not None and bc.value is not None: bh[idx] = bc.value - bd.value
    return Ph * R.day, bh


def convex_cached(R, yi, i, kind, spec, tag):
    ck = os.path.join(CACHE, 'convex', f'{R.name}_{R.res}_{kind}_{tag}_{int(R.orig_idx[i])}.npz')
    if os.path.exists(ck):
        z = np.load(ck); return z['P'], z['b']
    t0 = time.time()
    Ph, bh = convex_home(R, yi, kind, spec)
    os.makedirs(os.path.dirname(ck), exist_ok=True); np.savez(ck, P=Ph, b=bh, sec=time.time() - t0)
    return Ph, bh


# ----------------------------------------------------------------------------------------------------------------
# supervised references
# ----------------------------------------------------------------------------------------------------------------
def home_features(R, yi):
    """Per-interval features of one home computed from its own net load only (no labels)."""
    v = np.isfinite(yi); y = np.nan_to_num(yi)
    lags = [np.roll(y, k) for k in (-4, -3, -2, -1, 1, 2, 3, 4)]
    nb = np.nanmedian(yi[~R.day]) if np.isfinite(yi[~R.day]).any() else 0.3
    scale = max(-np.nanpercentile(yi, 1), 0.5)
    dd = R.dates
    dmin = np.bincount(dd, weights=np.where(R.day, y, 0)) / np.maximum(np.bincount(dd, weights=R.day.astype(float)), 1)
    dclamp = np.bincount(dd, weights=(np.abs(y) < 0.05) * R.day) / np.maximum(np.bincount(dd, weights=R.day.astype(float)), 1)
    dex = np.zeros(dd.max() + 1); np.minimum.at(dex, dd, y)
    F = np.c_[y, np.stack(lags, 1), R.basis, R.CS, R.hod, R.month, np.full(len(y), nb), np.full(len(y), scale),
              dmin[dd], dclamp[dd], dex[dd], (np.abs(y) < 0.05).astype(float)]
    return F, v


def lgbm_fit_predict(R_tr, Y_tr, homes_tr, R_te, Y_te, homes_te, n_estimators=300, seed=0, max_rows=600000):
    from lightgbm import LGBMRegressor
    Xs, ys = [], []
    for Rr, Y, hs in zip(R_tr, Y_tr, homes_tr):
        for i in hs:
            F, v = home_features(Rr, Y[:, i]); m = Rr.day & v & np.isfinite(Rr.P[:, i])
            Xs.append(F[m]); ys.append(Rr.P[m, i])
    X = np.concatenate(Xs); t = np.concatenate(ys)
    if len(t) > max_rows:
        sel = np.random.default_rng(seed).choice(len(t), max_rows, replace=False); X, t = X[sel], t[sel]
    mdl = LGBMRegressor(n_estimators=n_estimators, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=N_THREADS).fit(X, t)
    Ph = np.zeros_like(Y_te)
    for i in homes_te:
        F, v = home_features(R_te, Y_te[:, i])
        Ph[:, i] = np.clip(mdl.predict(F), 0, None) * R_te.day
    return Ph


def s2p_fit_predict(R_tr, Y_tr, homes_tr, R_te, Y_te, homes_te, win=24, epochs=3, seed=0, max_rows=120000):
    """Sequence-to-point CNN: window of the home's net load (+-win steps) and clear-sky basis -> PV at the centre."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); torch.set_num_threads(N_THREADS)

    def windows(Rr, yi):
        scale = max(-np.nanpercentile(yi, 1), 0.5)
        y = np.nan_to_num(yi) / scale
        pad = np.pad(y, win, mode='edge'); bp = np.pad(Rr.basis, ((win, win), (0, 0)), mode='edge')
        idx = np.arange(len(y))[:, None] + np.arange(2 * win + 1)[None, :]
        X = np.concatenate([pad[idx][:, None, :], bp[idx].transpose(0, 2, 1)], 1).astype(np.float32)
        return X, scale

    Xs, ts = [], []
    for Rr, Y, hs in zip(R_tr, Y_tr, homes_tr):
        for i in hs:
            X, sc = windows(Rr, Y[:, i]); m = Rr.day & np.isfinite(Y[:, i]) & np.isfinite(Rr.P[:, i])
            Xs.append(X[m]); ts.append((Rr.P[m, i] / sc).astype(np.float32))
    X = np.concatenate(Xs); t = np.concatenate(ts)
    rng = np.random.default_rng(seed)
    if len(t) > max_rows:
        sel = rng.choice(len(t), max_rows, replace=False); X, t = X[sel], t[sel]
    C = X.shape[1]
    net = nn.Sequential(nn.Conv1d(C, 30, 9, padding=4), nn.ReLU(), nn.Conv1d(30, 30, 7, padding=3), nn.ReLU(),
                        nn.Conv1d(30, 40, 5, padding=2), nn.ReLU(), nn.Conv1d(40, 50, 5, padding=2), nn.ReLU(),
                        nn.Flatten(), nn.Linear(50 * (2 * win + 1), 256), nn.ReLU(), nn.Linear(256, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    Xt, tt = torch.from_numpy(X), torch.from_numpy(t)
    for ep in range(epochs):
        perm = torch.randperm(len(tt))
        for k in range(0, len(tt), 512):
            b = perm[k:k + 512]
            loss = nn.functional.l1_loss(net(Xt[b]).squeeze(1), tt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    Ph = np.zeros_like(Y_te)
    with torch.no_grad():
        for i in homes_te:
            X, sc = windows(R_te, Y_te[:, i])
            out = np.concatenate([net(torch.from_numpy(X[k:k + 4096])).squeeze(1).numpy() for k in range(0, len(X), 4096)])
            Ph[:, i] = np.clip(out * sc, 0, None) * R_te.day
    return Ph
