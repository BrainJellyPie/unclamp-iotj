"""UNCLAMP: label-free, censoring-aware joint estimation of behind-the-meter PV, home-battery power and load from
smart-meter net load in a region.

Net import of home i at interval t:  y = L - P + b   (b > 0 charging).
Solar field      P_it = kappa_t * c_it ,  c_it = sum_k W_ik B_k(t)   (shared clear-sky index x orientation/capacity mix)
Load profile     L_it = mu_i(h_t, m_t) + e_it                         (half-hour x month profile, right-skewed residual)

Battery homes are detected from runs of near-zero net load. A finite-state phase decoder
(empty -> charging -> rate-limited -> full -> discharging -> empty) labels every interval of a battery home as
    EQ  exact observation (battery idle: empty before the morning charge, or full after the full-charge point)  y = L - P
    --  exports before a detected full-charge step (the battery may still charge at its power limit) keep the NA
        code and are excluded; the RL code and its offset rho_i are therefore not used in the default configuration
    CL  clamp (|y| < eps): one-sided bound fixed by the charging phase (P >= L_lo charging, P <= L_hi discharging)
    NA  ambiguous / partial intervals (excluded)
EQ entries enter an asymmetric-Laplace (quantile) likelihood through IRLS; CL entries enter as squared hinge
penalties that are active only when violated; L_lo / L_hi are night-time load quantiles (no PV, empty battery).
Each block update is convex: NNLS for (W_i, rho_i), a small ridge/second-difference LS per day for kappa, and a
smoothed weighted LS for mu_i.  Battery power, load, state of charge and usable capacity follow from the fit.
(Taper offsets and a selection filter are kept as options for analysis; they are off in the default configuration.)
"""
import numpy as np
from scipy.optimize import nnls, lsq_linear

EQ, CL, TP, NA, RL = 0, 1, 2, 3, 4

DEFAULT = dict(eps=0.05, K_tap=6, iters=30, tau_q=0.3, delta=0.05, lam_kappa=3.0, lam_kappa0=0.05, kappa0=0.7,
               lam_h=3.0, lam_m=1.0, lam_tau=2.0, batt_thr=0.10, kappa_max=1.4,
               use_basis=True, use_profile=True, use_taper=False, use_rl=True, use_sel=False, use_hinge=True,
               sel_q=(0.05, 0.95), hinge_q=(0.05, 0.95), lam_hinge=1.0, shared=True,
               use_weekend=False, lam_we=1.0, use_dayoff=False, lam_day=20.0,
               rescale=True, exact_kappa=False, exact_mu=False, beta=None, start=None, callback=None)   # options of analyses.py


# ------------------------------------------------------------------------------------------------------------------
# 1. battery detection and phase decoding
# ------------------------------------------------------------------------------------------------------------------
def detect_battery(R, y, eps, thr):
    """A home has a battery when a sizeable share of its daytime and evening intervals lies in runs of at least
    three consecutive near-zero net-load intervals (a clamping controller), which ordinary PV-load crossings do not
    produce."""
    T, N = y.shape
    ev = R.day | ((R.local.hour >= 17) & (R.local.hour < 23))
    run = max(3, int(round(3 * 30 / R.res)))
    out = np.zeros(N, bool)
    for i in range(N):
        c = np.abs(np.nan_to_num(y[:, i], nan=9.0)) < eps
        if not c.any(): continue
        d = np.diff(np.r_[0, c.astype(np.int8), 0])
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        inrun = np.zeros(T, bool)
        for a, b in zip(st, en):
            if b - a >= run: inrun[a:b] = True
        out[i] = inrun[ev].mean() > thr
    return out


def _drops(yy, j):
    d1 = yy[j - 1] - yy[j] if j >= 1 else 0.0
    d2 = yy[j - 2] - yy[j] if j >= 2 else 0.0
    return d1, d2


def decode_home(y, day, starts, ends, eps, K_tap, use_rl=True, pre=4):
    """Phase decoding for one battery home. Returns code (T,), taper index kidx (T,), clamp sign csign (T,)
    (+1 charging phase, -1 discharging phase, 0 unknown) and the charge-power estimate p_hat."""
    T = len(y)
    code = np.full(T, NA, np.int8); kidx = np.full(T, -1, np.int16); csign = np.zeros(T, np.int8)
    v = np.isfinite(y)
    yy = np.where(v, y, 0.0)
    clamp = v & (np.abs(yy) < eps); exp_ = v & (yy < -eps); imp = v & (yy > eps)
    code[clamp] = CL
    nh = int(np.max(ends - starts))
    jumps = []                                            # charge-power estimate from full-charge steps
    for s, e in zip(starts, ends):
        ex = np.where(exp_[s:e] & day[s:e])[0]
        if len(ex) < 3: continue
        best = max([_drops(yy, s + j)[0] for j in ex[1:] if exp_[s + j - 1]] or [0.0])
        if best > 0.8: jumps.append(best)
    p_hat = float(np.median(jumps)) if (use_rl and len(jumps) >= 15) else np.nan
    for s, e in zip(starts, ends):
        dd = day[s:e]
        ex = np.where(exp_[s:e] & dd)[0]
        act = np.where((clamp[s:e] | exp_[s:e]) & dd)[0]
        full_at = None
        if len(ex):
            k0 = ex[0]
            if np.isfinite(p_hat):
                for j in ex[1:]:
                    d1, d2 = _drops(yy, s + j)
                    if 0.6 * p_hat <= d1 <= 1.5 * p_hat and exp_[s + j - 1]:
                        full_at = j; break
                    if 0.6 * p_hat <= d2 <= 1.5 * p_hat and j >= 2 and exp_[s + j - 2] and d1 < 0.6 * p_hat:
                        full_at = j; code[s + j - 1] = NA; break
            if full_at is not None:
                for j in ex:
                    if j < full_at and code[s + j] != NA: code[s + j] = RL
                k0 = full_at
            for j in ex:
                if j < k0: continue
                k = j - k0
                if k < K_tap: code[s + j] = TP; kidx[s + j] = k
                else: code[s + j] = EQ
        cl_d = np.where(clamp[s:e] & dd)[0]
        if not len(act): continue
        m0 = s + act[0]
        j = m0 - 1; run = []                              # imports since the previous clamp: battery empty
        while j >= 0 and v[j] and not clamp[j] and (m0 - j) < nh:
            run.append(j); j -= 1
        hit_clamp = j >= 0 and clamp[j]
        for r in (run[1:-1] if hit_clamp else run[1:]):
            if imp[r]: code[r] = EQ
        empty_start = len(run) >= 2 and imp[m0 - 1]
        for j in cl_d:                                    # charging phase: after an empty start, before export onset
            if len(ex) and j < ex[0] and (empty_start or ex[0] - j <= pre): csign[s + j] = 1
            elif not len(ex) and empty_start and s + j >= m0:
                dl = np.where(dd)[0]
                if j < dl[len(dl) // 2]: csign[s + j] = 1
            if len(ex) and j > ex[-1]: csign[s + j] = -1  # discharging phase after the last export
    return code, kidx, csign, p_hat


def decode_all(R, y, c, hasb=None):
    T, N = y.shape; starts, ends = R.day_bounds()
    KT = max(1, int(round(c['K_tap'] * 30 / R.res)))
    v = np.isfinite(y)
    flag = detect_battery(R, y, c['eps'], c['batt_thr']) if hasb is None else np.asarray(hasb).copy()
    code = np.full((T, N), NA, np.int8); kidx = np.full((T, N), -1, np.int16); csg = np.zeros((T, N), np.int8)
    phat = np.full(N, np.nan)
    for i in range(N):
        if flag[i]:
            code[:, i], kidx[:, i], csg[:, i], phat[i] = decode_home(y[:, i], R.day, starts, ends, c['eps'], KT, c['use_rl'], pre=max(1, int(round(4 * 30 / R.res))))
        else:
            code[:, i] = np.where(v[:, i], EQ, NA)
    return flag, code, kidx, csg, phat


# ------------------------------------------------------------------------------------------------------------------
# 2. estimator
# ------------------------------------------------------------------------------------------------------------------
def box_solve(A, r, lo, hi, maxit=60):
    """Minimizer of 0.5 x'Ax - r'x on lo <= x <= hi (primal-dual active set, checked by the optimality conditions)."""
    x = np.linalg.solve(A, r)
    if (x >= lo - 1e-12).all() and (x <= hi + 1e-12).all(): return np.clip(x, lo, hi)
    aL, aU = x < lo, x > hi
    for _ in range(maxit):
        F = ~(aL | aU); x = np.where(aL, lo, np.where(aU, hi, 0.0))
        if F.any(): x[F] = np.linalg.solve(A[np.ix_(F, F)], r[F] - A[np.ix_(F, ~F)] @ x[~F])
        g = A @ x - r
        nL = (F & (x < lo - 1e-10)) | (aL & (g > -1e-10)); nU = (F & (x > hi + 1e-10)) | (aU & (g < 1e-10))
        if (nL == aL).all() and (nU == aU).all(): return np.clip(x, lo, hi)
        aL, aU = nL, nU
    Lc = np.linalg.cholesky(A)
    return lsq_linear(Lc.T, np.linalg.solve(Lc, r), (lo, hi), method='bvls').x


def _d2(n):
    D = np.zeros((max(n - 2, 0), n))
    for r in range(n - 2): D[r, r:r + 3] = [1, -2, 1]
    return D


def fit(R, y, cfg=None, hasb=None, verbose=False, decoded=None, Loracle=None):
    c = dict(DEFAULT); c.update(cfg or {})
    T, N = y.shape; day = R.day
    starts, ends = R.day_bounds()
    v = np.isfinite(y); y0 = np.nan_to_num(y)
    flag, code, kidx, csg, phat = decoded if decoded is not None else decode_all(R, y, c, hasb)
    code = code.copy()
    if c.get('taper_mode', 'offset') == 'drop': code[(code == TP) & (kidx < c.get('K_drop', 2))] = NA; code[code == TP] = EQ
    if not c['use_taper']: code[code == TP] = EQ
    if not c['use_rl']: code[code == RL] = EQ
    Bk = R.basis if c['use_basis'] else R.CS[:, None]
    K = Bk.shape[1]; KT = max(1, int(round(c['K_tap'] * 30 / R.res)))
    hcell = (R.hod * R.res) // 30                           # load-profile cells are half-hours at every resolution
    nh = 48
    hm = hcell * 12 + R.month
    ncell = nh * 12
    cols = np.arange(N)[None, :]
    eqm = ((code == EQ) | (code == TP) | (code == RL)) & v
    isX, isR = code == TP, code == RL
    tk = np.clip(kidx, 0, KT - 1).astype(np.int64)
    bhome = flag[None, :] & day[:, None]
    # night-time load quantiles (no PV, empty battery) for selection filtering and hinge bounds
    nq = np.zeros((4, N))
    for i in range(N):
        m = eqm[:, i] & ~day & (code[:, i] == EQ)
        nq[:, i] = np.quantile(y0[m, i], [c['sel_q'][0], c['sel_q'][1], c['hinge_q'][0], c['hinge_q'][1]]) if m.sum() > 50 else (0.1, 2.0, 0.1, 2.0)
    hsg = csg * (v & day[:, None]) if c['use_hinge'] else np.zeros_like(csg)
    mlev = np.array([np.median(y0[eqm[:, i] & ~day, i]) if (eqm[:, i] & ~day).sum() > 20 else np.nan for i in range(N)])
    # ---------------- initialisation
    mu = np.zeros((ncell, N))
    dayh = np.unique(hcell[day])
    for i in range(N):
        m = v[:, i] & (code[:, i] == EQ) & ~day
        base = np.median(y0[m, i]) if m.sum() > 20 else 0.3
        prof = np.full(nh, base)
        for h in range(nh):
            mh = m & (hcell == h)
            if mh.sum() > 10: prof[h] = np.median(y0[mh, i])
        prof[dayh] = np.minimum(prof[dayh], base)
        mu[:, i] = np.repeat(prof, 12)
    kap = np.where(day, c['kappa0'], 0.0)
    KAP = np.repeat(kap[:, None], N, 1) if not c['shared'] else None
    W = np.zeros((N, K)); tau = np.zeros((N, KT)); rho = np.where(np.isfinite(phat), phat, 0.0)
    Mu = mu[hm[:, None], cols]
    for i in range(N):
        m = day & (code[:, i] == EQ) & v[:, i]
        if m.sum() > 10: W[i] = nnls(kap[m, None] * Bk[m], Mu[m, i] - y0[m, i])[0]
        if W[i].sum() == 0: W[i, -1] = 1.0
    if c['start'] is not None: kap, W, mu = c['start'](kap, W, mu)   # modified starting values
    wt = eqm.astype(float)
    fmask = eqm.copy(); fmask_mu = eqm.copy()
    D2cache = {}
    nday = int(R.dates.max()) + 1
    dayoff = np.zeros((nday, N)); wko = np.zeros((nh, N)); wkend = R.dow >= 5

    def offsets():
        return np.where(isX, tau[cols, tk], 0.0) + np.where(isR, rho[None, :], 0.0)

    def Kmat():
        return kap[:, None] if c['shared'] else KAP

    for it in range(c['iters']):
        # ---- selection filter: keep battery-home equalities whose mode did not depend on the load realisation
        if c['use_sel'] and it >= 2:
            Pc = Kmat() * (Bk @ W.T)
            bad_imp = bhome & (code == EQ) & (y0 > c['eps']) & (Pc > nq[0][None, :])
            bad_exp = bhome & ((code == EQ) | (code == TP)) & (y0 < -c['eps']) & (Pc < nq[1][None, :])
            fmask = eqm & ~bad_imp & ~bad_exp
            if c.get('sel_target', 'both') == 'mu': fmask_mu = fmask; fmask = eqm.copy()
            else: fmask_mu = fmask
        Mu = (mu[hm[:, None], cols] + wko[hcell] * wkend[:, None] + dayoff[R.dates]) if Loracle is None else Loracle
        C = Bk @ W.T
        P_ = Kmat() * C
        # hinge bounds of clamped entries:  charging  P >= L_lo ,  discharging  P <= L_hi   (active only when violated)
        hl = (hsg > 0) & (P_ < nq[2][None, :]); hu = (hsg < 0) & (P_ > nq[3][None, :])
        htgt = np.where(hl, nq[2][None, :], np.where(hu, nq[3][None, :], 0.0)); hact = hl | hu
        # ---- (a) per home: orientation/capacity weights W, taper offsets tau, rate-limit offset rho (NNLS)
        KK = Kmat()
        for i in range(N):
            ki = KK[:, 0] if c['shared'] else KK[:, i]
            m = day & fmask[:, i]; mh_ = hact[:, i]
            if m.sum() < 5: continue
            sw = np.sqrt(wt[m, i]); nm_ = m.sum()
            blocks = [ki[m, None] * Bk[m]]
            ntap = KT if (flag[i] and c['use_taper'] and isX[m, i].any()) else 0
            nrl = 1 if (flag[i] and isR[m, i].any()) else 0
            if ntap:
                Ik = np.zeros((nm_, ntap)); kk = np.where(isX[m, i], kidx[m, i], -1)
                for k in range(ntap): Ik[:, k] = -(kk == k).astype(float)
                blocks.append(Ik)
            if nrl: blocks.append(-isR[m, i].astype(float)[:, None])
            A = np.hstack(blocks) * sw[:, None]; bvec = (Mu[m, i] - y0[m, i]) * sw
            rows, rhs = [A], [bvec]; ncol = A.shape[1]
            if ntap:
                Rr = np.zeros((ntap, ncol)); Rr[:, K:K + ntap] = np.eye(ntap) * np.sqrt(c['lam_tau'] * nm_ / 100)
                rows.append(Rr); rhs.append(np.zeros(ntap))
            if nrl and np.isfinite(phat[i]):
                Rr = np.zeros((1, ncol)); lr = np.sqrt(c['lam_tau'] * nm_ / 100); Rr[0, K + ntap] = lr
                rows.append(Rr); rhs.append(np.array([lr * phat[i]]))
            if mh_.any():
                wh = np.sqrt(c['lam_hinge'] * (np.median(wt[m, i]) if c['beta'] is None else c['beta']))
                Hh = np.zeros((mh_.sum(), ncol)); Hh[:, :K] = ki[mh_, None] * Bk[mh_] * wh
                rows.append(Hh); rhs.append(htgt[mh_, i] * wh)
            sol = nnls(np.vstack(rows), np.concatenate(rhs), maxiter=5000)[0]
            W[i] = sol[:K]
            if ntap: tau[i] = sol[K:K + ntap]
            if nrl: rho[i] = sol[K + ntap]
        C = Bk @ W.T
        off = offsets()
        Z = Mu - y0 + off                                   # equals P on equality entries
        # ---- (b) clear-sky index: shared (one small dense system per day) or per home
        lk = c['lam_kappa'] * N / 10; l0 = c['lam_kappa0'] * N / 10
        wmed = c['beta'] if c['beta'] is not None else np.median(wt[fmask & day[:, None]]) if (fmask & day[:, None]).any() else 1.0
        for d, (s, e) in enumerate(zip(starts, ends)):
            dd = np.where(day[s:e])[0]
            if len(dd) == 0: continue
            ix = s + dd; n = len(ix)
            if n not in D2cache: D = _d2(n); D2cache[n] = D.T @ D
            Wm = wt[ix] * fmask[ix]; Wh = c['lam_hinge'] * wmed * hact[ix]
            if c['shared']:
                A = np.diag((Wm * C[ix] ** 2).sum(1) + (Wh * C[ix] ** 2).sum(1)) + lk * D2cache[n] + l0 * np.eye(n)
                r = (Wm * C[ix] * Z[ix]).sum(1) + (Wh * C[ix] * htgt[ix]).sum(1) + l0 * c['kappa0']
                kap[ix] = box_solve(A, r, 0, c['kappa_max']) if c['exact_kappa'] else np.clip(np.linalg.solve(A, r), 0, c['kappa_max'])
            else:
                for i in range(N):
                    A = np.diag(Wm[:, i] * C[ix, i] ** 2 + Wh[:, i] * C[ix, i] ** 2) + (lk / N) * D2cache[n] + (l0 / N) * np.eye(n)
                    r = Wm[:, i] * C[ix, i] * Z[ix, i] + Wh[:, i] * C[ix, i] * htgt[ix, i] + (l0 / N) * c['kappa0']
                    KAP[ix, i] = np.clip(np.linalg.solve(A, r), 0, c['kappa_max'])
        P_ = Kmat() * C
        # ---- (c) per-home load profile: robust weighted LS with smoothness over half-hours and months
        if Loracle is None:
            if c['use_profile']:
                Hs = c['lam_h'] * _smooth_h(nh) + c['lam_m'] * _smooth_m(nh)
                mfit = fmask_mu | (eqm & ~day[:, None])
                for i in range(N):
                    m = mfit[:, i]
                    Lt = y0[m, i] + P_[m, i] - off[m, i] - dayoff[R.dates[m], i]
                    ww = wt[m, i]; cell = hm[m]
                    if c['use_weekend']:                     # half-hour x month profile + weekend half-hour offset
                        cw = ncell + hcell[m]; we = wkend[m]
                        idx = np.r_[cell, cw[we]]; wv = np.r_[ww, ww[we]]
                        Dg = np.zeros((ncell + nh, ncell + nh))
                        np.add.at(Dg, (cell, cell), ww); np.add.at(Dg, (cw[we], cw[we]), ww[we])
                        np.add.at(Dg, (cell[we], cw[we]), ww[we]); np.add.at(Dg, (cw[we], cell[we]), ww[we])
                        rb = np.zeros(ncell + nh); np.add.at(rb, cell, ww * Lt); np.add.at(rb, cw[we], ww[we] * Lt[we])
                        Hx = np.zeros((ncell + nh, ncell + nh)); Hx[:ncell, :ncell] = Hs; Hx[ncell:, ncell:] = c['lam_we'] * np.eye(nh) * max(np.median(ww), 1e-3) * 50
                        sol = np.linalg.solve(Dg + 1e-6 * np.eye(ncell + nh) + Hx, rb)
                        mu[:, i] = sol[:ncell]; wko[:, i] = sol[ncell:]
                    else:
                        Dg = np.bincount(cell, weights=ww, minlength=ncell); rb = np.bincount(cell, weights=ww * Lt, minlength=ncell)
                        if c.get('lam_level', 0) > 0:          # weak prior: profile level near the home's observed load level
                            lv = mlev[i] if np.isfinite(mlev[i]) else 0.5
                            rr = c['lam_level'] * np.mean(Dg[Dg > 0]) if (Dg > 0).any() else 0.0
                            Dg = Dg + rr; rb = rb + rr * lv
                        mu[:, i] = box_solve(np.diag(Dg + 1e-6) + Hs, rb, 0.02, np.inf) if c['exact_mu'] else np.linalg.solve(np.diag(Dg + 1e-6) + Hs, rb)
                mu = np.clip(mu, 0.02, None)
                if c['use_dayoff']:                          # shrunken per home-day load level offset
                    Mb = mu[hm[:, None], cols] + wko[hcell][:, :] * wkend[:, None]
                    r_ = (y0 + P_ - off) - Mb
                    for i in range(N):
                        m = mfit[:, i]
                        num = np.bincount(R.dates[m], weights=wt[m, i] * r_[m, i], minlength=nday)
                        den = np.bincount(R.dates[m], weights=wt[m, i], minlength=nday)
                        dayoff[:, i] = num / (den + c['lam_day'] * max(np.median(wt[m, i]), 1e-3))
            else:                                           # constant baseload (night median) for every half-hour
                for i in range(N):
                    m = eqm[:, i] & ~day
                    mu[:, i] = np.median(y0[m, i]) if m.sum() > 20 else 0.3
        # ---- (d) IRLS weights of the asymmetric Laplace load residual
        Mu = (mu[hm[:, None], cols] + wko[hcell] * wkend[:, None] + dayoff[R.dates]) if Loracle is None else Loracle
        res = (y0 + P_ - off) - Mu
        q = c['tau_q']
        wt = np.where(res > 0, q, 1 - q) / np.maximum(np.abs(res), c['delta']) * eqm
        if c['shared']:
            s95 = np.percentile(kap[day], 95)
            if s95 > 0 and c['rescale']: kap /= s95; W *= s95
        if c['callback'] is not None: c['callback'](it + 1, kap, W, mu, wt)
        if verbose and (it % 10 == 0 or it == c['iters'] - 1):
            print('  it', it, 'kappa mean', kap[day].mean().round(3))
    C = Bk @ W.T
    Ph = Kmat() * C * day[:, None]
    Mu = mu[hm[:, None], cols] + wko[hcell] * wkend[:, None] + dayoff[R.dates]; off = offsets()
    res = (y0 + Ph - off) - Mu                              # mean-minus-median load offset per half-hour
    mres = np.zeros((nh, N))
    for i in range(N):
        m = fmask[:, i] & (code[:, i] == EQ)
        if m.sum() > 50:
            sm = np.bincount(hcell[m], weights=res[m, i], minlength=nh); cn = np.bincount(hcell[m], minlength=nh)
            mres[:, i] = np.where(cn > 5, sm / np.maximum(cn, 1), 0.0)
    Lbar = Mu + mres[hcell]
    # battery power: 0 when idle, offsets on taper / rate-limited exports, y - L + P elsewhere (projected on the phase sign)
    bh = np.where(flag[None, :] & v & (code != EQ), y0 - Lbar + Ph, 0.0)
    bh = np.where(isX | isR, off, bh)
    bh = np.where(csg > 0, np.maximum(bh, 0), np.where(csg < 0, np.minimum(bh, 0), bh))
    bh = np.where(flag[None, :] & v, bh, 0.0)
    Lh = np.where(v, np.clip(y0 + Ph - bh, 0, None), np.nan)
    soc, Ecap = reconstruct_soc(R, bh, code, flag, y0, v)
    return dict(P=Ph, kappa=kap, W=W, mu=mu, tau=tau, rho=rho, phat=phat, flag=flag, code=code, csign=csg, Mu=Mu, Lbar=Lbar,
                B=bh, L=Lh, SoC=soc, E=Ecap, fmask=fmask)


def reconstruct_soc(R, bh, code, flag, y0, v):
    """Integrate the reconstructed battery power between anchors: empty (EQ import with the battery present) and
    full (EQ export after the taper). The usable capacity is the median charged energy from an empty anchor to the
    next full anchor; between anchors the integrated trajectory is re-anchored with a linear drift correction."""
    T, N = bh.shape; dt = R.dt
    soc = np.full((T, N), np.nan); Ecap = np.full(N, np.nan)
    for i in np.where(flag)[0]:
        emp = (code[:, i] == EQ) & (y0[:, i] > 0.05) & v[:, i]
        ful = (code[:, i] == EQ) & (y0[:, i] < -0.05) & v[:, i] & R.day
        cum = np.cumsum(np.nan_to_num(bh[:, i])) * dt
        gains = []; last_e = None
        for t in np.where(emp | ful)[0]:
            if emp[t]: last_e = t
            elif last_e is not None and t - last_e < R.nh:
                gains.append(cum[t] - cum[last_e]); last_e = None
        if len(gains) < 5: continue
        E = float(np.median(gains)); Ecap[i] = E
        anc_t = np.where(emp | ful)[0]; anc_v = np.where(emp[anc_t], 0.0, E)
        s = np.full(T, np.nan)
        for k in range(len(anc_t) - 1):
            a, b = anc_t[k], anc_t[k + 1]
            seg = np.arange(a, b + 1)
            raw = anc_v[k] + (cum[seg] - cum[a])
            drift = raw[-1] - anc_v[k + 1]
            s[seg] = raw - drift * (seg - a) / max(b - a, 1)
        soc[:, i] = np.clip(s, 0, E)
    return soc, Ecap


_SH = {}
def _smooth_h(nh):
    """second differences over half-hours (cyclic) within each month; cells indexed h * 12 + m"""
    if ('h', nh) not in _SH:
        n = nh * 12; D = np.zeros((n, n)); r = 0
        for m in range(12):
            for h in range(nh):
                D[r, h * 12 + m] += 1; D[r, ((h + 1) % nh) * 12 + m] -= 2; D[r, ((h + 2) % nh) * 12 + m] += 1; r += 1
        _SH[('h', nh)] = D.T @ D
    return _SH[('h', nh)]


def _smooth_m(nh):
    """first differences over months (cyclic) for each half-hour"""
    if ('m', nh) not in _SH:
        n = nh * 12; D = np.zeros((n, n)); r = 0
        for h in range(nh):
            for m in range(12):
                D[r, h * 12 + m] += 1; D[r, h * 12 + (m + 1) % 12] -= 1; r += 1
        _SH[('m', nh)] = D.T @ D
    return _SH[('m', nh)]
