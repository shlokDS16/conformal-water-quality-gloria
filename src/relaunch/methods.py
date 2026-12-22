"""Pilot building blocks (v0): AC-error model q, soft optical water types, conditional calibration, anchor step.

All scores are normalised, S = |y - f(x)| / sigma(x). Intervals are f(x) +- t * sigma(x) in log10 space.
GCC (Gibbs, Cherian, Candes): threshold function class F = span of soft memberships Phi(x) (K columns, rows sum
to 1, so the constant is in the class). `gcc_multiplier` implements the standard augmented-fit set
{s : s <= g_s(x)}, g_s = quantile-regression fit on the calibration scores plus the test point with imputed score s,
located by bisection (the set is [0, s*] because g_s(x) is non-decreasing in s with slope <= 1). Not randomised
(ties are measure-zero for continuous scores). `qr_fit` alone is the "exact-in-class, non-augmented" version used
as the Stage A threshold function g_sim of O5.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from src.conformal.core import conformal_quantile


# ----------------------------------------------------------------------------- quantile regression in class
def qr_fit(Phi: np.ndarray, s: np.ndarray, tau: float, nonneg: bool = False) -> np.ndarray:
    """Pinball-loss fit of s on span(Phi) (no extra intercept; Phi rows sum to 1). Returns coefficients a.
    nonneg=True restricts 0 <= a <= max(s) (a box, capped because a class with no calibration mass otherwise gets an arbitrary huge coefficient: seen in run 2, 4.9e8; a cone, not a linear space: no exact in-class guarantee; used for shape only)."""
    n, K = Phi.shape
    c = np.r_[np.zeros(K), tau * np.ones(n), (1 - tau) * np.ones(n)]
    A = np.hstack([Phi, np.eye(n), -np.eye(n)])
    res = linprog(c, A_eq=A, b_eq=s, bounds=[(0, float(np.max(s))) if nonneg else (None, None)] * K + [(0, None)] * (2 * n), method="highs")
    if res.status != 0:
        raise RuntimeError(f"QR LP failed: {res.message}")
    return res.x[:K]


def gcc_multiplier(Phi_cal: np.ndarray, S_cal: np.ndarray, phi: np.ndarray, alpha: float, iters: int = 14, nonneg: bool = False):
    """Largest s with s <= g_s(phi); returns (s*, is_infinite)."""
    tau = 1 - alpha
    hi = 3.0 * float(np.max(S_cal)) + 1.0
    Pa = np.vstack([Phi_cal, phi[None, :]])

    def h(s):
        a = qr_fit(Pa, np.r_[S_cal, s], tau, nonneg)
        return float(phi @ a) - s

    if h(hi) >= 0:
        return np.inf, True
    if h(0.0) < 0:
        return 0.0, False
    lo = 0.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if h(mid) >= 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), False


def anchor_quantile(S_anchor: np.ndarray, alpha: float) -> float:
    q, _ = conformal_quantile(S_anchor, alpha)
    return q


# ----------------------------------------------------------------------------- AC-error model q
def norm_feats(X: np.ndarray) -> np.ndarray:
    """log of area-normalised spectrum (shape) plus log total (magnitude)."""
    X = np.maximum(X, 1e-6)
    tot = X.sum(1, keepdims=True)
    return np.hstack([np.log(X / tot), np.log(tot)])


class ACResidualModel:
    """k-nearest-neighbour residual bootstrap: r = log(Rrs_sat) - log(Rrs_insitu) given in situ spectrum."""

    def __init__(self, k: int = 15, seed: int = 0):
        self.k, self.seed = k, seed

    def fit(self, X_ins: np.ndarray, R: np.ndarray):
        F = norm_feats(X_ins)
        self.mu_, self.sd_ = F.mean(0), F.std(0) + 1e-9
        self.R_ = np.asarray(R, float)
        self.nn_ = NearestNeighbors(n_neighbors=min(self.k, len(F))).fit((F - self.mu_) / self.sd_)
        return self

    def _nbrs(self, X):
        return self.nn_.kneighbors((norm_feats(X) - self.mu_) / self.sd_)[1]

    def mean_residual(self, X):
        return self.R_[self._nbrs(X)].mean(1)

    def draw(self, X, rng: np.random.Generator):
        idx = self._nbrs(X)
        pick = idx[np.arange(len(idx)), rng.integers(0, idx.shape[1], len(idx))]
        return self.R_[pick]

    def perturb(self, X, rng):
        return np.maximum(X, 1e-6) * np.exp(self.draw(X, rng))


# ----------------------------------------------------------------------------- soft optical water types
class SoftOWT:
    """GMM on log area-normalised spectra of training water bodies; K in (4, 5) by BIC."""

    def __init__(self, ks=(4, 5), seed=0):
        self.ks, self.seed = ks, seed

    @staticmethod
    def _f(X):
        X = np.maximum(X, 1e-6)
        return np.log(X / X.sum(1, keepdims=True))

    def fit(self, X):
        F = self._f(X)
        self.mu_, self.sd_ = F.mean(0), F.std(0) + 1e-9
        Z = (F - self.mu_) / self.sd_
        best = None
        self.bic_ = {}
        for k in self.ks:
            gm = GaussianMixture(k, covariance_type="full", n_init=3, reg_covar=1e-4, random_state=self.seed).fit(Z)
            self.bic_[k] = float(gm.bic(Z))
            if best is None or self.bic_[k] < best[0]:
                best = (self.bic_[k], gm)
        self.gm_ = best[1]
        self.K = self.gm_.n_components
        raw = self.gm_.means_ * self.sd_ + self.mu_
        self.perm_ = np.argsort(raw[:, 2] - raw[:, 1])  # order classes by green/blue shape (B3 vs B2) for stable labels
        return self

    def memberships(self, X):
        return self.gm_.predict_proba((self._f(X) - self.mu_) / self.sd_)[:, self.perm_]

    def hard(self, X):
        return self.memberships(X).argmax(1)


def mondrian_quantile(S_cal, cls_cal, cls_test, alpha, min_units):
    """Mondrian split conformal quantile per hard class; classes with < min_units calibration units fall back to pooled."""
    qp, _ = conformal_quantile(S_cal, alpha)
    q = np.full(len(cls_test), qp)
    fb = 0
    for c in np.unique(cls_test):
        m = cls_cal == c
        if m.sum() >= min_units:
            q[cls_test == c] = conformal_quantile(S_cal[m], alpha)[0]
        else:
            fb += int((cls_test == c).sum())
    return q, fb
