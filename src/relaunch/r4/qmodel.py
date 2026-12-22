"""R4 AC-error model q (PREREG_R4 section 3): 10-NN residuals in standardised ln-spectrum space, centred, scaled by lambda."""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

GRID = np.round(np.arange(1.0, 3.0001, 0.1), 1)


class QModel:
    def __init__(self, k: int = 10, lam: float = 1.0):
        self.k, self.lam = k, lam

    def fit(self, X, R):
        L = np.log(np.maximum(np.asarray(X, float), 1e-9))
        self.mu_, self.sd_ = L.mean(0), L.std(0) + 1e-9
        self.R_ = np.asarray(R, float)
        self.small_ = len(L) < 30  # prereg: global residual bootstrap if fewer than 30 pairs
        self.nn_ = NearestNeighbors(n_neighbors=min(self.k, len(L))).fit((L - self.mu_) / self.sd_)
        return self

    def neighbours(self, X):
        if self.small_:
            return np.broadcast_to(self.R_[None], (len(X),) + self.R_.shape)
        L = (np.log(np.maximum(np.asarray(X, float), 1e-9)) - self.mu_) / self.sd_
        return self.R_[self.nn_.kneighbors(L)[1]]

    def draw(self, X, rng):
        Rn = self.neighbours(X)
        m = Rn.mean(1)
        pick = Rn[np.arange(len(Rn)), rng.integers(0, Rn.shape[1], len(Rn))]
        return m + self.lam * (pick - m)  # centred on the neighbour mean, scaled by lambda, plus the mean

    def perturb(self, X, rng):
        return np.maximum(np.asarray(X, float), 1e-9) * np.exp(self.draw(X, rng))


def lowbo_lambda(X, R, groups, k=10, target=0.80):
    """Leave-one-water-body-out: smallest lambda on the grid whose central 80% band covers >= 0.80 of held-out
    residuals (pooled over pairs and bands); 3.0 if none. Returns (lambda, coverage-by-grid array)."""
    X, R, groups = np.asarray(X, float), np.asarray(R, float), np.asarray(groups)
    hit = np.zeros(len(GRID)); tot = 0
    for g in np.unique(groups):
        te = groups == g
        if (~te).sum() < 2:
            continue
        Rn = QModel(k).fit(X[~te], R[~te]).neighbours(X[te])
        m = Rn.mean(1)
        c = Rn - m[:, None, :]
        lo, hi = np.quantile(c, 0.1, axis=1), np.quantile(c, 0.9, axis=1)
        for j, lam in enumerate(GRID):
            hit[j] += ((R[te] >= m + lam * lo) & (R[te] <= m + lam * hi)).sum()
        tot += R[te].size
    cov = hit / max(tot, 1)
    ok = np.flatnonzero(cov >= target)
    return float(GRID[ok[0]] if len(ok) else GRID[-1]), cov
