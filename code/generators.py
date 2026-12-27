"""Five evidence-graph generators that differ from the simulator of claims.py in one assumption each.

The prior inside the counterfactual routes is that of claims.py throughout.  A model that is applied to, or trained
on, one of these generators therefore works with a prior that is wrong in a known way.

hub inputs           a few inputs are used by most legs and the others by hardly any
wide loadings        the log-normal spread of the loadings is 0.8 instead of 0.4
analysis groups      legs come in groups of two or three that use the same inputs
signed loadings      three loadings in ten are negative, so that shared errors can cancel
strong legs share    legs with a larger significance carry larger loadings
"""
from __future__ import annotations

import numpy as np

from claims import HIDDEN, MEDIAN_LOADING, P_COMMON, SPREAD, Claim, cap_loadings, true_class


def _legs(rng):
    K = rng.integers(4, 11)
    return K, rng.integers(0, 2, K), rng.uniform(1.5, 3.8, K)


def _place(use, experiment, rng):
    K, B, common = len(experiment), np.zeros((len(experiment), 12), bool), rng.random(6) < P_COMMON
    for t in range(6):
        B[np.arange(K), 2 * t + (0 if common[t] else experiment)] |= use[:, t]
    return B


def _load(B, rng, spread=SPREAD):
    return B * np.repeat(MEDIAN_LOADING, 2) * np.exp(spread * rng.standard_normal(B.shape))


def hubs(rng):
    K, e, z = _legs(rng)
    B = _place(rng.random((K, 6)) < np.clip(rng.beta(0.35, 0.85, 6), 0.01, 0.95), e, rng)
    return e, z, B, cap_loadings(_load(B, rng))


def wide(rng):
    K, e, z = _legs(rng)
    B = _place(rng.random((K, 6)) < rng.uniform(0.03, 0.55), e, rng)
    return e, z, B, cap_loadings(_load(B, rng, 0.8))


def groups(rng):
    K, e, z = _legs(rng)
    order, group, i, g = rng.permutation(K), np.zeros(K, int), 0, 0
    while i < K:
        size = rng.integers(2, 4)
        group[order[i:i + size]] = g
        i, g = i + size, g + 1
    B = _place((rng.random((g, 6)) < rng.uniform(0.03, 0.55))[group], e, rng)
    return e, z, B, cap_loadings(_load(B, rng))


def signed(rng):
    K, e, z = _legs(rng)
    B = _place(rng.random((K, 6)) < rng.uniform(0.03, 0.55), e, rng)
    return e, z, B, cap_loadings(_load(B, rng) * np.where(rng.random(B.shape) < 0.3, -1.0, 1.0))


def strong_share(rng):
    K, e, z = _legs(rng)
    B = _place(rng.random((K, 6)) < rng.uniform(0.03, 0.55), e, rng)
    return e, z, B, cap_loadings(_load(B, rng) * (z / 2.65)[:, None] ** 1.5)


GENERATORS = {"hub inputs": hubs, "wide loadings": wide, "analysis groups": groups, "signed loadings": signed, "strong legs share": strong_share}


def dataset_from(draw, per_class, rng, hidden=HIDDEN):
    """Claims of one generator, balanced over the true classes, with the same selection as claims.dataset."""
    got, claims, labels = np.zeros(3, int), [], []
    while got.min() < per_class:
        e, z, B, Lam = draw(rng)
        if not 5 <= np.sqrt((z ** 2).sum()) <= 8.5:
            continue
        c = true_class(z, B, Lam)
        if got[c] >= per_class:
            continue
        got[c] += 1
        claims.append(Claim(e, z, B, B & (rng.random(B.shape) > hidden), Lam))
        labels.append(c)
    return claims, np.array(labels)
