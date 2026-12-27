"""Completions of an incomplete evidence graph with every assumption as an argument.

``routes.counterfactual`` fixes the assumptions to those of ``claims.py``.  The prior studies vary them, so
that this module takes the median loadings, their spread, the hidden-edge rate, the probability that an input serves
both experiments and the prior of the edge density as arguments.  With the default arguments the random numbers are
drawn in the same order and the routes are identical to those of ``routes.py`` (checked by ``test_completions.py``).

The significance after a failure is computed from the inverse null correlation of all legs: if the legs S fail,
Z^2(rest) = Z^2 - u_S' (P_SS)^-1 u_S with P = R^-1 and u = P z.  This replaces one linear system per failure.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from claims import HIDDEN, MAX_SHARED, MEDIAN_LOADING, P_COMMON, SPREAD, THRESHOLD


class Prior(NamedTuple):
    medians: np.ndarray = MEDIAN_LOADING
    spread: float = SPREAD
    hidden: float = HIDDEN
    p_common: np.ndarray = P_COMMON
    beta: tuple = (1.3, 3.2)              # beta prior of the edge density; (0, 0): uniform prior, evaluated on a grid


@njit(cache=True)
def _solve_small(A, b, n):
    """b' A^-1 b for the leading n x n block of a positive definite A (Cholesky, destroys A and b)."""
    q = 0.0
    for i in range(n):
        for j in range(i):
            s = A[i, j]
            for k in range(j):
                s -= A[i, k] * A[j, k]
            A[i, j] = s / A[j, j]
        s = A[i, i]
        for k in range(i):
            s -= A[i, k] ** 2
        A[i, i] = np.sqrt(s)
        t = b[i]
        for k in range(i):
            t -= A[i, k] * b[k]
        b[i] = t / A[i, i]
        q += b[i] ** 2
    return q


@njit(cache=True)
def remainders(z, Lam, B):
    """Z^2 of all legs and what is left after each single failure; same convention as claims.unit_remainders."""
    K, M = B.shape
    R = np.eye(K)
    for i in range(K):
        for j in range(i):
            s = 0.0
            for m in range(M):
                s += Lam[i, m] * Lam[j, m]
            R[i, j] = R[j, i] = s
    P = np.linalg.inv(R)
    u = P @ z
    full = z @ u
    out = np.full(K + M, np.inf)
    for k in range(K):
        out[k] = full - u[k] ** 2 / P[k, k]
    A, b = np.empty((K, K)), np.empty(K)
    index = np.empty(K, np.int64)
    for m in range(M):
        n = 0
        for k in range(K):
            if B[k, m]:
                index[n] = k
                n += 1
        if 0 < n < K:
            for i in range(n):
                b[i] = u[index[i]]
                for j in range(i + 1):
                    A[i, j] = P[index[i], index[j]]
            out[K + m] = full - _solve_small(A, b, n)
    return full, out


@njit(cache=True)
def _density(reported, trials, hidden, a0, b0):
    """One draw of the edge density given the reported edges."""
    if a0 > 0:
        return np.random.beta(a0 + reported / (1 - hidden), b0 + max(trials - reported / (1 - hidden), 0.5))
    grid = np.linspace(0.03, 0.55, 105)                          # discretized posterior under the uniform prior of the generator
    seen = grid * (1 - hidden)
    logp = reported * np.log(seen) + (trials - reported) * np.log(1 - seen)
    w = np.cumsum(np.exp(logp - logp.max()))
    return grid[np.searchsorted(w, np.random.random() * w[-1])]


@njit(cache=True)
def _run(experiment, zr, seen, draws, seed, medians, spread, hidden, p_common, a0, b0, cap, threshold):
    np.random.seed(seed)
    K = len(zr)
    reported = seen.sum()
    Z, W = np.zeros(draws), np.zeros(draws)
    fatal, count = np.zeros(12), np.zeros(3)
    for s in range(draws):
        p = _density(reported, 6 * K, hidden, a0, b0)
        q = p * hidden / (p * hidden + 1 - p)
        B = seen.copy()
        for t in range(6):
            on_a = on_b = False
            for k in range(K):
                if experiment[k] == 1:
                    on_a |= seen[k, 2 * t]
                    on_b |= seen[k, 2 * t + 1]
            common = True if on_a else (False if on_b else np.random.random() < p_common[t])
            for k in range(K):
                col = 2 * t if (common or experiment[k] == 0) else 2 * t + 1
                if not B[k, col] and np.random.random() < q:
                    B[k, col] = True
        Lam = np.zeros((K, 12))
        for k in range(K):
            total = 0.0
            for m in range(12):
                if B[k, m]:
                    Lam[k, m] = medians[m // 2] * np.exp(spread * np.random.standard_normal())
                    total += Lam[k, m] ** 2
            if total > cap:
                Lam[k] *= np.sqrt(cap / total)
        full, rest = remainders(zr, Lam, B)
        worst = min(rest.min(), full)
        Z[s], W[s] = np.sqrt(full), np.sqrt(max(worst, 0.0))
        for m in range(12):
            fatal[m] += full >= threshold and rest[K + m] < threshold
        count[0 if full < threshold else (2 if worst >= threshold else 1)] += 1
    return Z, W, fatal / draws, count / draws


def routes(claim, seed=0, prior=Prior(), draws=128, seen=None):
    """The eight counterfactual routes of one claim and the failure probability of every reported input."""
    zr = np.round(claim.z, 1)
    seen = claim.seen if seen is None else seen
    Z, W, fatal, share = _run(claim.experiment.astype(np.int64), zr, seen, draws, seed, np.asarray(prior.medians, float), float(prior.spread), float(prior.hidden),
                              np.asarray(prior.p_common, float), float(prior.beta[0]), float(prior.beta[1]), MAX_SHARED, THRESHOLD - 1e-9)
    users = seen.sum(0)
    reported = fatal * ((users > 0) & (users < len(zr)))
    return np.r_[Z.mean(), Z.std(), W.mean(), W.std(), share, reported.max()], reported


def table(claims, prior=Prior(), draws=128, seeds=None):
    """Routes and failure probabilities of a list of claims; the seed of a claim is its position."""
    rows = [routes(c, i if seeds is None else int(seeds[i]), prior, draws) for i, c in enumerate(claims)]
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
