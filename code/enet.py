"""Elastic-net logistic regression for categorical predictors.

Every predictor is a category, so a woman is stored as the list of the columns
that equal 1 for her. A fit on 360,000 women then takes well under a second,
which makes 1,000 bootstrap samples with refitted models possible.

The function minimises

    sum(w * logloss) / sum(w) + lam * (a * sum(s|b|) + (1 - a) / 2 * sum(s^2 b^2))

where s is the weighted standard deviation of a column, so that the penalty is
the same as with standardised predictors. The intercept has no penalty.
test_enet.py compares the solution with scikit-learn.

For speed, the predictors are combined in small groups. A group has one table
entry for every combination of categories, so the sum of the coefficients of a
woman needs one look-up per group.
"""
import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _eta(Z, b0, b, out):
    n, m = Z.shape
    for i in range(n):
        s = b0
        for j in range(m):
            s += b[Z[i, j]]
        out[i] = s


class Groups:
    """The matrix Z with the predictors combined in groups of at most `limit` combinations of categories."""

    def __init__(self, Z, limit=600):
        lo, size = Z.min(0), Z.max(0) - Z.min(0) + 1
        groups, now, n = [], [], 1
        for j in range(Z.shape[1]):
            if now and n * size[j] > limit:
                groups.append(now)
                now, n = [], 1
            now.append(j)
            n *= size[j]
        groups.append(now)
        self.Z, codes, self.parts, first = Z, [], [], 0
        for js in groups:
            shape = [int(size[j]) for j in js]
            n = int(np.prod(shape))
            codes.append(np.ravel_multi_index([Z[:, j] - lo[j] for j in js], shape) + first)
            entry = np.arange(first, first + n)
            for j, c in zip(js, np.unravel_index(np.arange(n), shape)):
                self.parts.append((entry, c + lo[j]))    # table entries and the column of predictor j in each
            first += n
        self.n = first
        self.code = np.column_stack(codes).astype(np.uint16 if first < 65536 else np.int32)

    def table(self, b):
        """Sum of the coefficients for every combination of categories."""
        t = np.zeros(self.n)
        for entry, col in self.parts:
            t[entry] += b[col]
        return t

    def columns(self, t, k):
        """Totals by combination of categories turned into totals by column."""
        return sum(np.bincount(col, weights=t[entry], minlength=k) for entry, col in self.parts)


@njit(cache=True, fastmath=True)
def _pass(code, y, w, b0, t, use, g):
    """Weighted gradient by combination of categories and log loss over the women with use = 1."""
    n, m = code.shape
    g0 = 0.0
    loss = 0.0
    for i in range(n):
        wi = w[i]
        if not use[i] or wi == 0.0:
            continue
        s = b0
        for j in range(m):
            s += t[code[i, j]]
        e = np.exp(-abs(s))
        if s > 0:
            p = 1.0 / (1.0 + e)
            loss += wi * (np.log1p(e) + (1.0 - y[i]) * s)
        else:
            p = e / (1.0 + e)
            loss += wi * (np.log1p(e) - y[i] * s)
        r = wi * (p - y[i])
        g0 += r
        for j in range(m):
            g[code[i, j]] += r
    return g0, loss


def _grad(Z, y, w, b0, b, use, g):
    """Weighted gradient and log loss over the women with use = 1."""
    t = np.zeros(Z.n)
    g0, loss = _pass(Z.code, y, w, b0, Z.table(b), use, t)
    g[:] = Z.columns(t, len(b))
    return g0, loss


@njit(cache=True)
def _totals(code, w, use, t):
    n, m = code.shape
    for i in range(n):
        if use[i] and w[i] != 0.0:
            for j in range(m):
                t[code[i, j]] += w[i]


@njit(cache=True, fastmath=True)
def _hess(Z, w, b0, b, use, H):
    """Second derivatives; the last row and column belong to the intercept."""
    n, m = Z.shape
    k = b.size
    H[:, :] = 0.0
    for i in range(n):
        wi = w[i]
        if not use[i] or wi == 0.0:
            continue
        s = b0
        for j in range(m):
            s += b[Z[i, j]]
        p = 1.0 / (1.0 + np.exp(-s))
        h = wi * p * (1.0 - p)
        H[k, k] += h
        for j in range(m):
            a = Z[i, j]
            H[a, k] += h
            for l in range(j, m):
                H[a, Z[i, l]] += h
    for a in range(k):
        H[k, a] = H[a, k]
        for c in range(a + 1, k):
            t = H[a, c] + H[c, a]
            H[a, c] = t
            H[c, a] = t


@njit(cache=True, fastmath=True)
def _solve(H, g, g0, b, l1, l2, d, sweeps, tol):
    """Coordinate descent for the quadratic step d (last entry: intercept)."""
    k = b.size
    d[:] = 0.0
    r = np.empty(k + 1)
    r[:k] = g
    r[k] = g0
    for _ in range(sweeps):
        big = 0.0
        for j in range(k + 1):
            hjj = H[j, j]
            if j < k:
                hj = hjj + l2[j]
                if hj <= 1e-14:
                    continue
                cur = b[j] + d[j]
                z = hjj * cur - (r[j])
                if z > l1[j]:
                    new = (z - l1[j]) / hj
                elif z < -l1[j]:
                    new = (z + l1[j]) / hj
                else:
                    new = 0.0
                st = new - cur
            else:
                st = -r[k] / hjj
            if st != 0.0:
                d[j] += st
                for c in range(k + 1):
                    r[c] += H[c, j] * st
                a = abs(st) * np.sqrt(hjj)
                if a > big:
                    big = a
        if big < tol:
            break


def spread(Z, w, use, k):
    """Weighted standard deviation of every column."""
    Z = Z if isinstance(Z, Groups) else Groups(Z)
    t = np.zeros(Z.n)
    _totals(Z.code, w, use, t)
    m = Z.columns(t, k) / w[use].sum()
    return np.sqrt(np.clip(m * (1 - m), 0, None))


def _objective(loss, b, l1, l2):
    return loss + (l1 * np.abs(b)).sum() + 0.5 * (l2 * b * b).sum()


def fit(Z, y, w, use, k, lam, a, start=None, H=None, sd=None, max_iter=60, tol=1e-7, step_tol=1e-3):
    """Return (intercept, coefficients, second derivatives).

    With H given, the second derivatives stay fixed and only gradients are
    recomputed. The solution is the same, because the gradient sets the solution.
    """
    Z = Z if isinstance(Z, Groups) else Groups(Z)
    y = y.astype(np.float64)
    W = float(w[use].sum())
    w = w / W
    sd = spread(Z, w, use, k) if sd is None else sd
    l1, l2 = lam * a * sd, lam * (1 - a) * sd ** 2
    # columns without variation get a very large penalty and a coefficient of zero
    dead = sd < 1e-8
    l1, l2 = np.where(dead, 1e6, l1), np.where(dead, 1e6, l2)
    if start is None:
        p = np.clip((w * y)[use].sum(), 1e-9, 1 - 1e-9)
        b0, b = float(np.log(p / (1 - p))), np.zeros(k)
    else:
        b0, b = float(start[0]), np.where(dead, 0.0, start[1])
    g, d = np.zeros(k), np.zeros(k + 1)
    fixed = H is not None
    HH = H if fixed else np.zeros((k + 1, k + 1))
    g0, loss = _grad(Z, y, w, b0, b, use, g)
    f = _objective(loss, b, l1, l2)
    for it in range(max_iter):
        if not fixed and it < 12:
            _hess(Z.Z, w, b0, b, use, HH)
        _solve(HH, g, g0, b, l1, l2, d, 500, 1e-8)
        step, ok = 1.0, False
        for _ in range(12):
            nb0, nb = b0 + step * d[k], b + step * d[:k]
            ng = np.zeros(k)
            ng0, nl = _grad(Z, y, w, nb0, nb, use, ng)
            nf = _objective(nl, nb, l1, l2)
            if nf <= f + 1e-13:
                ok = True
                break
            step *= 0.5
        if not ok:
            break
        gain = f - nf
        b0, b, g, g0, f = nb0, nb, ng, ng0, nf
        if gain < tol * max(abs(f), 1e-6) and np.abs(d).max() * step < step_tol:
            break
    return b0, b, HH


def predict(Z, b0, b):
    out = np.empty(len(Z))
    _eta(Z, b0, b, out)
    return out
