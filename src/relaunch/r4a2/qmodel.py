"""R4A2 transported-residual model (G1_DECISION s.1.3, PREREG_R4_A2 A2-1): whole-vector ln residuals of radiometric match-ups,
scene-distinct K nearest neighbours in standardised ln in situ space, own-water-body exclusion, lambda = 1.
Variants for the ablations: trc (main), iid (bands drawn independently), gauss (kNN mean + shrunk covariance Gaussian), lam (R4 centred
lambda scaling, lambda by leave-one-water-body-out). Pools with fewer than SMALL pairs use all pairs of other water bodies (global bootstrap)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

SMALL = 30


class TransportQ:
    def __init__(self, k: int = 10, variant: str = "trc", lam: float = 1.0, shrink: float = 0.5):
        assert variant in ("trc", "iid", "gauss", "lam")
        self.k, self.variant, self.lam, self.shrink = k, variant, lam, shrink

    def fit(self, X_ins, X_sat, wb, scene):
        Li = np.log(np.maximum(np.asarray(X_ins, float), 1e-9))
        self.mu_, self.sd_ = Li.mean(0), Li.std(0) + 1e-9
        self.Z_ = (Li - self.mu_) / self.sd_
        self.R_ = np.log(np.maximum(np.asarray(X_sat, float), 1e-9)) - Li
        self.wb_, self.scene_ = np.asarray(wb), np.asarray(scene)
        _, inv = np.unique(self.scene_, return_inverse=True)
        self.scene_idx_ = [np.flatnonzero(inv == s) for s in range(inv.max() + 1)] if len(inv) else []
        self.small_ = len(Li) < SMALL
        self.cov_ = np.cov(self.R_.T) if len(Li) > 2 else np.eye(self.R_.shape[1]) * 1e-4
        return self

    def neighbours(self, X, own_wb=None):
        """(n, W) pool indices, valid first, -1 padded. W = K (kNN mode) or pool size (small mode)."""
        n = len(X); P = len(self.Z_)
        if P == 0:
            return -np.ones((n, 1), int)
        Zq = (np.log(np.maximum(np.asarray(X, float), 1e-9)) - self.mu_) / self.sd_
        D = cdist(Zq, self.Z_, "sqeuclidean")
        if own_wb is not None:
            D[np.asarray(own_wb)[:, None] == self.wb_[None, :]] = np.inf
        if self.small_:
            order = np.argsort(D, axis=1)
            nb = np.where(np.take_along_axis(D, order, 1) < np.inf, order, -1)
            return nb
        ns = len(self.scene_idx_); ar = np.arange(n)
        bd = np.empty((n, ns)); bj = np.empty((n, ns), int)
        for s, ix in enumerate(self.scene_idx_):
            sub = D[:, ix]; a = sub.argmin(1)
            bd[:, s] = sub[ar, a]; bj[:, s] = ix[a]
        k = min(self.k, ns)
        sel = np.argsort(bd, axis=1)[:, :k]
        nb = np.take_along_axis(bj, sel, 1); nd = np.take_along_axis(bd, sel, 1)
        nb[~np.isfinite(nd)] = -1
        return nb

    def draw_r(self, nb, rng):
        """ln residual vectors (n, B) from neighbour sets nb. Rows with no valid neighbour get the zero shift (counted in .n_empty_)."""
        n = len(nb); v = (nb >= 0).sum(1); self.n_empty_ = int((v == 0).sum())
        B = self.R_.shape[1] if len(self.R_) else 0
        out = np.zeros((n, B))
        ok = v > 0
        if not ok.any():
            return out
        Rn = self.R_[np.clip(nb, 0, None)]                      # (n, W, B)
        mask = (nb >= 0)[:, :, None]
        vv = np.maximum(v, 1)
        if self.variant == "trc":
            j = np.floor(rng.random(n) * vv).astype(int)
            out = Rn[np.arange(n), j]
        elif self.variant == "iid":
            j = np.floor(rng.random((n, B)) * vv[:, None]).astype(int)
            out = np.take_along_axis(Rn, j[:, None, :], 1)[:, 0, :]
        else:
            m = (Rn * mask).sum(1) / vv[:, None]
            if self.variant == "lam":
                j = np.floor(rng.random(n) * vv).astype(int)
                out = m + self.lam * (Rn[np.arange(n), j] - m)
            else:  # gauss
                c = (Rn - m[:, None, :]) * mask
                cov = np.einsum("nki,nkj->nij", c, c) / np.maximum(v - 1, 1)[:, None, None]
                cov = (1 - self.shrink) * cov + self.shrink * self.cov_[None] + 1e-8 * np.eye(B)[None]
                L = np.linalg.cholesky(cov)
                out = m + np.einsum("nij,nj->ni", L, rng.standard_normal((n, B)))
        out = np.where(ok[:, None], out, 0.0)
        return out

    def perturb(self, X, own_wb, rng, nb=None):
        nb = self.neighbours(X, own_wb) if nb is None else nb
        return np.maximum(np.asarray(X, float), 1e-9) * np.exp(self.draw_r(nb, rng))


def lowbo_lambda(X_ins, R, groups, k=10, target=0.80):
    from src.relaunch.r4.qmodel import lowbo_lambda as f
    return f(X_ins, R, groups, k, target)
