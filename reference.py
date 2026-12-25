"""Objective of the estimation step and its reference updates.

Objective            the smoothed check loss of the load residuals, the one-sided constraints with a constant weight, and
                     the penalties on the clear-sky index kappa and on the load profiles mu
reference_updates()  block updates without approximations. Quadratic functions that lie above the check loss and the
                     constraint terms are minimized exactly over W >= 0, 0 <= kappa <= kappa_max, and mu >= mu_min, and
                     the common scale of kappa and W minimizes the penalties. The objective never increases.
"""
import numpy as np
from scipy.optimize import nnls
import method as M
from method import box_solve

MU_MIN = 0.02


class Objective:
    def __init__(self, R, y, decoded, beta=None, cfg=None):
        c = dict(M.DEFAULT); c.update(cfg or {}); self.c, self.R, self.beta = c, R, beta
        flag, code, kidx, csg, phat = decoded
        self.v = np.isfinite(y); self.y0 = np.nan_to_num(y); self.T, self.N = y.shape; self.day = R.day
        self.exact = np.isin(code, (M.EQ, M.TP, M.RL)) & self.v
        self.B = R.basis; self.K = self.B.shape[1]
        self.hc = (R.hod * R.res) // 30; self.hm = self.hc * 12 + R.month; self.cols = np.arange(self.N)[None, :]
        self.l, self.u = np.zeros(self.N), np.zeros(self.N)
        for i in range(self.N):
            m = self.exact[:, i] & ~self.day
            self.l[i], self.u[i] = np.quantile(self.y0[m, i], c['hinge_q']) if m.sum() > 50 else (0.1, 2.0)
        self.sign = csg * (self.v & self.day[:, None])
        self.lk, self.l0 = 0.5 * c['lam_kappa'] * self.N / 10, 0.5 * c['lam_kappa0'] * self.N / 10
        self.H = 0.5 * (c['lam_h'] * M._smooth_h(48) + c['lam_m'] * M._smooth_m(48) + 1e-6 * np.eye(576))
        st, en = R.day_bounds(); self.ix = [s + np.where(R.day[s:e])[0] for s, e in zip(st, en)]
        self.D = {n: M._d2(n).T @ M._d2(n) for n in {len(i) for i in self.ix if len(i)}}

    def pv(self, kap, W): return kap[:, None] * (self.B @ W.T) * self.day[:, None]

    def value(self, kap, W, mu, P=None):
        c = self.c; P = self.pv(kap, W) if P is None else P; d = c['delta']; h = 0.5 * self.beta
        r = (self.y0 + P - mu[self.hm[:, None], self.cols])[self.exact]; a = np.abs(r)
        loss = (0.5 * np.where(a < d, a * a / (2 * d) + d / 2, a) + (c['tau_q'] - 0.5) * r).sum()
        cons = (np.clip(self.l[None] - P, 0, None)[self.sign > 0] ** 2).sum() + (np.clip(P - self.u[None], 0, None)[self.sign < 0] ** 2).sum()
        pen = sum(self.lk * kap[i] @ self.D[len(i)] @ kap[i] for i in self.ix if len(i)) + self.l0 * ((kap[self.day] - c['kappa0']) ** 2).sum()
        return float(loss + h * cons + pen + np.einsum('ij,ij->', mu, self.H @ mu))

    def best_scale(self, kap):
        """factor of kappa that minimizes its two penalties within the upper bound (the PV estimate does not change)"""
        kd = kap[self.day]; A = sum(self.lk * kap[i] @ self.D[len(i)] @ kap[i] for i in self.ix if len(i))
        return min(self.l0 * self.c['kappa0'] * kd.sum() / (A + self.l0 * (kd ** 2).sum()), self.c['kappa_max'] / kd.max())


def starting_values(O, kappa0=None):
    """starting values of UNCLAMP: load profiles from the exact night intervals, constant kappa, and fitted weights W"""
    c, y0, N = O.c, O.y0, O.N; mu = np.zeros((576, N)); dayh = np.unique(O.hc[O.day])
    for i in range(N):
        m = O.exact[:, i] & ~O.day; base = np.median(y0[m, i]) if m.sum() > 20 else 0.3; prof = np.full(48, base)
        for h in range(48):
            mh = m & (O.hc == h)
            if mh.sum() > 10: prof[h] = np.median(y0[mh, i])
        prof[dayh] = np.minimum(prof[dayh], base); mu[:, i] = np.repeat(prof, 12)
    kap = np.where(O.day, c['kappa0'] if kappa0 is None else kappa0, 0.0); W = np.zeros((N, O.K)); Mu = mu[O.hm[:, None], O.cols]
    for i in range(N):
        m = O.day & O.exact[:, i]
        if m.sum() > 10: W[i] = nnls(kap[m, None] * O.B[m], Mu[m, i] - y0[m, i])[0]
        if W[i].sum() == 0: W[i, -1] = 1.0
    return kap, W, np.clip(mu, MU_MIN, None)


def reference_updates(O, kap, W, mu, iters=150, callback=None):
    c = O.c; q = 1 - 2 * c['tau_q']; d = c['delta']; h = 0.5 * O.beta; e = O.exact; kap, W, mu = kap.copy(), W.copy(), mu.copy()
    for it in range(iters):
        Mu = mu[O.hm[:, None], O.cols]; P = O.pv(kap, W)
        m_ = np.maximum(np.abs(O.y0 + P - Mu), d); w = e / (4 * m_); shift = q * m_
        tgt = np.where(O.sign > 0, np.maximum(P, O.l[None]), np.minimum(P, O.u[None])); wh = h * (O.sign != 0)
        Z = np.where(e, Mu - O.y0 + shift, 0.0); wt = (w + wh) * O.day[:, None]; Zt = w * Z + wh * tgt
        X = kap[:, None] * O.B
        for i in range(O.N):                                                       # orientation weights
            G = X.T @ (wt[:, i, None] * X) + 1e-10 * np.eye(O.K); Lc = np.linalg.cholesky(G)
            W[i] = nnls(Lc.T, np.linalg.solve(Lc, X.T @ (Zt[:, i] * O.day)))[0]
        C = O.B @ W.T; dg = (wt * C * C).sum(1); rh = (Zt * C).sum(1)
        for ix in O.ix:                                                            # clear-sky index of each day
            n = len(ix)
            if n: kap[ix] = box_solve(np.diag(dg[ix]) + O.lk * O.D[n] + O.l0 * np.eye(n), rh[ix] + O.l0 * c['kappa0'], 0.0, c['kappa_max'])
        P = O.pv(kap, W)
        for i in range(O.N):                                                       # load profile of each home
            m = e[:, i]; Dg = np.bincount(O.hm[m], weights=w[m, i], minlength=576)
            b = np.bincount(O.hm[m], weights=w[m, i] * (O.y0[m, i] + P[m, i] - shift[m, i]), minlength=576)
            mu[:, i] = box_solve(np.diag(Dg) + O.H, b, MU_MIN, np.inf)
        s = O.best_scale(kap); kap *= s; W /= s
        if callback: callback(it + 1, kap, W, mu)
    return kap, W, mu
