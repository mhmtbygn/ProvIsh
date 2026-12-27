"""ProvIsh: readable features of an incomplete evidence graph.

Four groups are computed from the reported edges and the rounded significances alone:

* pair routes (294): directed counts between leg states under seven kinds of sharing,
* coverage routes (20): how much of the squared leg strength each reported input carries,
* motif routes (12): what remains outside the largest inputs, and higher-order sharing,
* counterfactual routes (8): what the claim would lose if one unit failed, averaged over completions of
  the graph that agree with the reported edges.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from claims import HIDDEN, MAX_SHARED, MEDIAN_LOADING, P_COMMON, SPREAD, THRESHOLD, TYPES, cap_loadings, unit_remainders

LAYERS = TYPES + ("none",)
LEG_STATES = ("A1", "A2", "A3", "B1", "B2", "B3")

PAIR = [f"{s} -{layer}-> {t}" for layer in LAYERS for s in ("S",) + LEG_STATES for t in LEG_STATES]
COVERAGE = ([f"{t} -z2-> C" for t in TYPES] + [f"{t} -K-> C" for t in TYPES]
            + ["1st input -z2-> C", "2nd input -z2-> C", "3rd input -z2-> C", "all legs -z2-> C", "all legs -K-> C",
               "1st leg -z2-> C", "2nd leg -z2-> C", "free legs -z2-> C"])
MOTIF = ["rest without 1st input -z2-> C", "rest without 1st and 2nd input -z2-> C", "best two inputs -z2-> C",
         "legs with one input -K-> C", "legs with two inputs -K-> C", "legs with three or more inputs -K-> C",
         "leg pairs with one shared input", "leg pairs with two or more shared inputs", "leg triples on one input",
         "largest linked group -K-> C", "largest linked group -z2-> C", "reported inputs -K-> C"]
COUNTERFACTUAL = ["completed graph -Z-> C", "completed graph -sd Z-> C", "worst failure -Z-> C", "worst failure -sd Z-> C",
                  "P(sub-threshold)", "P(single-point)", "P(robust)", "largest P(fatal) of one input"]


def pair_routes(experiment, zr, B):
    """Seven layers (six input types and 'none') of source x target counts over leg states."""
    state = 1 + 3 * experiment + np.digitize(zr, [2.25, 3.0])
    F = np.zeros((7, 7, 6))
    by_type = B.reshape(len(zr), 6, 2)
    for k in range(len(zr)):
        F[:6, 0, state[k] - 1] += by_type[k].any(1)
        F[6, 0, state[k] - 1] += 1
        for q in range(len(zr)):
            if (zr[k], -k) <= (zr[q], -q):
                continue                                         # direction: stronger leg to weaker leg
            shared = (by_type[k] & by_type[q]).any(1)
            F[:6, state[k], state[q] - 1] += shared
            F[6, state[k], state[q] - 1] += not shared.any()
    return F.ravel()


def coverage_routes(zr, seen):
    w, K = zr ** 2, len(zr)
    strength = (seen.T.astype(float) @ w).reshape(6, 2)
    users = seen.sum(0).reshape(6, 2)
    top = np.sort(np.r_[strength.ravel() * (users.ravel() < K), 0, 0, 0])[::-1][:3]
    ranked = np.sort(w)[::-1]
    return np.r_[strength.max(1), users.max(1), top, w.sum(), K, ranked[:2], w[~seen.any(1)].sum()]


def motif_routes(zr, seen):
    w, K = zr ** 2, len(zr)
    users = seen.sum(0)
    units = seen[:, (users > 0) & (users < K)].T
    if len(units) == 0:
        first = second = two = np.zeros(K, bool)
    else:
        order = np.argsort(-(units @ w), kind="stable")
        first = units[order[0]]
        second = first | (units[order[1]] if len(units) > 1 else first)
        union = units[:, None] | units[None]
        two = union.reshape(-1, K)[int((union @ w).argmax())]
    degree = seen.sum(1)
    local = seen[:, (users > 0) & (users < K)].astype(int)
    shared = (local @ local.T)[np.triu_indices(K, 1)]
    group = np.arange(K)                                         # legs joined by any non-universal input
    for u in units:
        ids = np.unique(group[u])
        group[np.isin(group, ids)] = ids[0] if len(ids) else 0
    sizes = np.bincount(group, minlength=K)
    linked = group == int(np.bincount(group, w, K).argmax())
    c = users[(users > 0) & (users < K)]
    return np.array([w[~first].sum(), w[~second].sum(), w[two].sum(), (degree == 1).sum(), (degree == 2).sum(),
                     (degree >= 3).sum(), (shared == 1).sum(), (shared >= 2).sum(), (c * (c - 1) * (c - 2) / 6).sum(),
                     sizes.max(), w[linked].sum(), len(units)], float)


def plug_in(zr, seen):
    """The theory with median loadings on the reported edges: combined and worst-case significance."""
    Lam = cap_loadings(seen * np.repeat(MEDIAN_LOADING, 2))
    full, rest = unit_remainders(zr, Lam, seen)
    return np.array([np.sqrt((zr ** 2).sum()), len(zr), np.sqrt(full), np.sqrt(min(rest.min(), full))])


@njit(cache=True)
def _completions(experiment, zr, seen, hidden, scale, draws, seed, medians, p_common, spread, cap, threshold):
    """Monte Carlo over graphs that contain the reported edges; see ``counterfactual``."""
    np.random.seed(seed)
    K = len(zr)
    reported = 0
    for k in range(K):
        for m in range(12):
            reported += seen[k, m]
    a, b = 1.3 + reported / (1 - hidden), 3.2 + max(6 * K - reported / (1 - hidden), 0.5)   # Beta posterior of the edge rate
    Z, W = np.zeros(draws), np.zeros(draws)
    fatal, usable = np.zeros(12), np.zeros(12)
    count = np.zeros(3)
    for s in range(draws):
        p = np.random.beta(a, b)
        q = p * hidden / (p * hidden + 1 - p)                   # chance that an unreported edge exists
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
                    Lam[k, m] = scale * medians[m // 2] * np.exp(spread * np.random.standard_normal())
                    total += Lam[k, m] ** 2
            if total > cap:
                Lam[k] *= np.sqrt(cap / total)
        full, rest = unit_remainders(zr, Lam, B)
        worst = min(rest.min(), full)
        Z[s], W[s] = np.sqrt(full), np.sqrt(worst)
        for m in range(12):
            if np.isfinite(rest[K + m]):
                usable[m] += 1
                fatal[m] += full >= threshold and rest[K + m] < threshold
        count[0 if full < threshold else (2 if worst >= threshold else 1)] += 1
    return Z, W, fatal / draws, count / draws


def counterfactual(experiment, zr, seen, hidden=HIDDEN, scale=1.0, draws=128, seed=0):
    """Counterfactual routes and, per input, the probability that its failure alone ends the claim.

    Unreported edges are completed at random with the probability that follows from the assumed
    hidden-edge rate and the reported edge density; loadings are drawn around the median values.
    """
    Z, W, fatal, share = _completions(experiment.astype(np.int64), zr.astype(float), seen, hidden, scale, draws, seed,
                                      MEDIAN_LOADING, P_COMMON, SPREAD, MAX_SHARED, THRESHOLD)
    reported = fatal * ((seen.sum(0) > 0) & (seen.sum(0) < len(zr)))
    return np.r_[Z.mean(), Z.std(), W.mean(), W.std(), share, reported.max()], reported


def featurise(claims, hidden=HIDDEN, scale=1.0):
    """All feature groups of a list of claims, with the fatal probabilities of the inputs."""
    pair, cover, motif, plug, cf, fatal = [], [], [], [], [], []
    for i, c in enumerate(claims):
        zr = np.round(c.z, 1)
        pair.append(pair_routes(c.experiment, zr, c.seen))
        cover.append(coverage_routes(zr, c.seen))
        motif.append(motif_routes(zr, c.seen))
        plug.append(plug_in(zr, c.seen))
        f, p = counterfactual(c.experiment, zr, c.seen, hidden, scale, seed=i)
        cf.append(f), fatal.append(p)
    return {k: np.array(v) for k, v in dict(pair=pair, coverage=cover, motif=motif, plug_in=plug, counterfactual=cf, fatal=fatal).items()}
