"""Test of enet.py on simulated women.

1. Ridge fits (a = 0) are compared with scikit-learn's newton-cholesky solver.
2. Elastic-net fits are checked against the conditions that hold only at the minimum:
   the gradient equals -lam*(a*s*sign(b) + (1-a)*s^2*b) for a nonzero coefficient, and is
   at most lam*a*s in absolute value for a zero coefficient.
3. Bootstrap refits with fixed second derivatives are compared with full refits.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.linear_model import LogisticRegression
import enet


def women(n, p=12, levels=5, seed=1):
    g = np.random.default_rng(seed)
    X = np.stack([g.choice(levels, n, p=g.dirichlet(np.ones(levels) * 3)) for _ in range(p)], 1)
    Z = (X + np.arange(p) * levels).astype(np.int32)
    b = g.normal(0, .35, p * levels)
    y = (g.random(n) < 1 / (1 + np.exp(-(-2.5 + b[Z].sum(1))))).astype(np.float64)
    w = g.gamma(2, .5, n)
    return Z, y, w, p * levels


def gradient(Z, y, w, k, b0, b):
    r = w * (1 / (1 + np.exp(-(b0 + b[Z].sum(1)))) - y) / w.sum()
    return r.sum(), np.array([np.bincount(Z[:, j], weights=r, minlength=k) for j in range(Z.shape[1])]).sum(0)


def main(n_big):
    Z, y, w, k = women(6000)
    use = np.ones(len(y), dtype=bool)
    s = np.asarray(enet.spread(Z, w, use, k))
    for lam in (3e-2, 3e-3, 3e-4):
        b0, b, H = enet.fit(Z, y, w, use, k, lam, 0.0)
        D = np.zeros((len(y), k)); D[np.arange(len(y))[:, None], Z] = 1
        m = LogisticRegression(C=1 / (lam * w.sum()), solver="newton-cholesky", tol=1e-10, max_iter=500).fit(D * (1 / np.where(s > 0, s, 1)), y, sample_weight=w)
        # the ridge penalty on s*b is the ridge penalty on the coefficient of column/s
        gap = np.abs(enet.predict(Z, b0, b) - m.decision_function(D / np.where(s > 0, s, 1))).max()
        print(f"ridge lam {lam}: largest difference from scikit-learn {gap:.1e}"); assert gap < 1e-3
    for lam in (1e-2, 3e-3, 3e-4):
        for a in (0.1, 0.5, 1.0):
            b0, b, H = enet.fit(Z, y, w, use, k, lam, a)
            g0, g = gradient(Z, y, w, k, b0, b)
            nz = b != 0
            e1 = np.abs(g + lam * (a * s * np.sign(b) + (1 - a) * s * s * b))[nz].max() if nz.any() else 0
            e2 = np.maximum(np.abs(g) - lam * a * s, 0)[~nz].max() if (~nz).any() else 0
            print(f"lam {lam} a {a}: nonzero {nz.sum():2d}/{k}, largest violation {max(e1, e2, abs(g0)):.1e} (gradient scale {lam*s.max():.1e})")
            assert max(e1, e2, abs(g0)) < 2e-2 * lam * s.max()
    for n in (5000, n_big):
        Z, y, w, k = women(n, p=26, levels=5, seed=2); use = np.ones(n, dtype=bool)
        t = time.time(); b0, b, H = enet.fit(Z, y, w, use, k, 1e-4, .5); t1 = time.time() - t
        g = np.random.default_rng(3); wb = w * g.poisson(1, n)
        t = time.time(); c0, c, _ = enet.fit(Z, y, wb, use, k, 1e-4, .5, start=(b0, b), H=H); t2 = time.time() - t
        t = time.time(); d0, d, _ = enet.fit(Z, y, wb, use, k, 1e-4, .5); t3 = time.time() - t
        e = np.abs(enet.predict(Z, c0, c) - enet.predict(Z, d0, d)).max()
        print(f"n {n}: full fit {t1:.2f}s, bootstrap refit {t2:.2f}s, full bootstrap fit {t3:.2f}s, largest difference {e:.1e}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100000)
    print("all checks passed")
