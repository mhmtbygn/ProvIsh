"""Synthetic evidence knowledge graphs of collider claims.

A claim has K legs with significances z and M = 12 possible inputs: six types, each with one node for
experiment A (or for both experiments) and one for experiment B.  ``B`` is the membership matrix of
legs and inputs, ``Lam`` holds the loadings and ``seen`` the reported part of ``B``.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

TYPES = ("Lum", "Gen", "PDF", "Jes", "Tag", "Evt")   # luminosity, generator, partons, jet scale, b tag, events
MEDIAN_LOADING = np.array([0.15, 0.30, 0.20, 0.30, 0.25, 0.35])
P_COMMON = np.array([0.3, 0.8, 1.0, 0.0, 0.0, 0.0])  # probability that one node serves both experiments
SPREAD = 0.4                                         # log-normal spread of the loadings
CLASSES = ("sub-threshold", "single-point", "robust")
THRESHOLD = 25.0                                     # five standard deviations, squared
HIDDEN = 0.25                                        # share of edges that is not reported
MAX_SHARED = 0.9                                     # largest shared part of the variance of one leg


class Claim(NamedTuple):
    experiment: np.ndarray
    z: np.ndarray
    B: np.ndarray
    seen: np.ndarray
    Lam: np.ndarray


@njit(cache=True)
def z2(z, Lam, alive):
    """Squared combined significance of the legs marked in ``alive`` (Woodbury form)."""
    M = Lam.shape[1]
    A = np.eye(M)
    b = np.zeros(M)
    total = 0.0
    for k in range(len(z)):
        if not alive[k]:
            continue
        d = 1.0
        for m in range(M):
            d -= Lam[k, m] ** 2
        total += z[k] ** 2 / d
        for m in range(M):
            if Lam[k, m] == 0.0:
                continue
            b[m] += z[k] * Lam[k, m] / d
            for q in range(M):
                A[m, q] += Lam[k, m] * Lam[k, q] / d
    return total - b @ np.linalg.solve(A, b)


@njit(cache=True)
def unit_remainders(z, Lam, B):
    """Squared significance of the claim, and what remains when one leg or one input fails.

    Entries 0..K-1 belong to the legs and K..K+M-1 to the inputs; units that cannot fail on their own,
    unused inputs and inputs of every leg, are returned as infinity.
    """
    K, M = B.shape
    alive = np.ones(K, np.bool_)
    full = z2(z, Lam, alive)
    out = np.full(K + M, np.inf)
    for k in range(K):
        alive[k] = False
        out[k] = z2(z, Lam, alive)
        alive[k] = True
    for m in range(M):
        users = B[:, m].sum()
        if 0 < users < K:
            out[K + m] = z2(z, Lam, ~B[:, m])
    return full, out


def cap_loadings(Lam):
    shared = (Lam ** 2).sum(1)
    high = shared > MAX_SHARED
    Lam[high] *= np.sqrt(MAX_SHARED / shared[high])[:, None]
    return Lam


def draw_structure(rng):
    """Legs, significances, membership and loadings of one claim."""
    K = rng.integers(4, 11)
    experiment = rng.integers(0, 2, K)
    z = rng.uniform(1.5, 3.8, K)
    p = rng.uniform(0.03, 0.55)
    B = np.zeros((K, 12), bool)
    common = rng.random(6) < P_COMMON
    use = rng.random((K, 6)) < p
    for t in range(6):
        B[np.arange(K), 2 * t + (0 if common[t] else experiment)] |= use[:, t]
    Lam = B * np.repeat(MEDIAN_LOADING, 2) * np.exp(SPREAD * rng.standard_normal(B.shape))
    return experiment, z, B, cap_loadings(Lam)


def quadratic(z, Lam):
    """a and b of the critical shift for every input, and Z^2."""
    R = Lam @ Lam.T + np.diag(1 - (Lam ** 2).sum(1))
    S = np.linalg.solve(R, np.c_[z[:, None], Lam])
    return float(z @ S[:, 0]), Lam.T @ S[:, 0], (Lam * S[:, 1:]).sum(0)


def critical_shifts(z, Lam):
    """Infimum of the |delta| per input at which the claim is below the threshold; infinite when no shift does it, zero when it is below already.

    A curve that only touches the threshold (discriminant zero) does not cross it, so that the discriminant has to be positive.
    """
    full, a, b = quadratic(z, Lam)
    if full < THRESHOLD:
        return np.zeros(Lam.shape[1])
    out = np.full(Lam.shape[1], np.inf)
    for m in range(len(a)):
        root = a[m] ** 2 - b[m] * (full - THRESHOLD)
        if b[m] > 0 and root > 0:
            out[m] = (abs(a[m]) - np.sqrt(root)) / b[m]
    return out


def true_class(z, B, Lam):
    full, rest = unit_remainders(z, Lam, B)
    if full < THRESHOLD:
        return 0
    return 2 if rest.min() >= THRESHOLD else 1


def dataset(per_class, hide, rng):
    """Claims that all look like discoveries (naive significance 5-8.5), balanced over the true classes.

    ``hide(claim_without_seen, rng)`` returns the reported edges; a number hides edges at random.
    """
    got = np.zeros(3, int)
    claims, labels = [], []
    while got.min() < per_class:
        experiment, z, B, Lam = draw_structure(rng)
        if not 5 <= np.sqrt((z ** 2).sum()) <= 8.5:
            continue
        c = true_class(z, B, Lam)
        if got[c] >= per_class:
            continue
        got[c] += 1
        if callable(hide):
            seen = hide(experiment, z, B, Lam, rng)
        else:
            seen = B & (rng.random(B.shape) > hide)
        claims.append(Claim(experiment, z, B, seen, Lam))
        labels.append(c)
    return claims, np.array(labels)


def split(labels, rng, train=1500, validation=700, test=1800):
    parts = [[], [], []]
    edges = np.cumsum([0, train, validation, test])
    for c in range(3):
        order = rng.permutation(np.where(labels == c)[0])
        for q in range(3):
            parts[q].extend(order[edges[q]:edges[q + 1]])
    return [np.array(p) for p in parts]


# ------------------------------------------------------------------ ways in which edges go unreported
def _hide_with(probability, B, rng, rate=HIDDEN):
    """Hide edges with the given relative probabilities, scaled to the wanted mean rate over the edges."""
    p = np.where(B, probability, 0.0)
    if B.any():
        for _ in range(20):
            mean = p[B].mean()
            if mean == 0:
                break
            p = np.where(B, np.clip(p * rate / mean, 0, 0.95), 0.0)
    return B & (rng.random(B.shape) > p)


def hide_mcar(experiment, z, B, Lam, rng):
    return _hide_with(np.ones(B.shape), B, rng)


def hide_mar(experiment, z, B, Lam, rng):
    """Weak legs, whose significance is public, are documented less completely."""
    return _hide_with(np.repeat(np.exp(-1.5 * (z - 1.5))[:, None], 12, 1), B, rng)


def hide_mnar(experiment, z, B, Lam, rng):
    """Edges with a large loading, which the reader cannot see, are hidden more often."""
    return _hide_with(Lam ** 2 + 1e-6, B, rng)


def hide_by_degree(experiment, z, B, Lam, rng):
    """Inputs with many users are taken for granted and mentioned less."""
    return _hide_with(np.repeat(B.sum(0)[None].astype(float) ** 1.5, len(z), 0), B, rng)


def hide_by_type(experiment, z, B, Lam, rng):
    """Shared events and generators are reported less often than luminosity."""
    return _hide_with(np.repeat(np.repeat([0.2, 1.5, 0.5, 0.8, 0.8, 2.2], 2)[None], len(z), 0), B, rng)


def hide_critical(experiment, z, B, Lam, rng):
    """The edges of the input whose failure costs most are hidden three times as often as the others."""
    _, rest = unit_remainders(z, Lam, B)
    p = np.ones(B.shape)
    worst = rest[len(z):].argmin()
    if np.isfinite(rest[len(z) + worst]):
        p[:, worst] = 3.0
    return _hide_with(p, B, rng)


def add_false_edges(share):
    """MCAR hiding plus invented edges, ``share`` times the number of true edges."""
    def hide(experiment, z, B, Lam, rng):
        seen = hide_mcar(experiment, z, B, Lam, rng)
        allowed = np.zeros(B.shape, bool)
        for t in range(6):
            own = 2 * t + np.where(B[:, 2 * t + 1].any(), experiment, 0)
            allowed[np.arange(len(z)), own] = True
        free = allowed & ~B
        if free.any():
            seen |= free & (rng.random(B.shape) < share * B.sum() / free.sum())
        return seen
    return hide


MECHANISMS = {"MCAR": hide_mcar, "MAR, weak legs": hide_mar, "MNAR, large loadings": hide_mnar,
              "degree-dependent": hide_by_degree, "type-dependent": hide_by_type, "critical input": hide_critical,
              "MCAR and 5% false edges": add_false_edges(0.05), "MCAR and 15% false edges": add_false_edges(0.15)}
