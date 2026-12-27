"""Does shared support predict which published claims an independent experiment confirms?

Data: data/literature_claims.npz (see collect_literature.py).  A claim "U activates (inhibits) D" is supported by the
articles that state it.  Its label is the sign of the LINCS L1000 response, which no article and no model has seen.

An article i with n_i references loads on reference m with sqrt(0.9 / n_i), so that the null correlation of two articles
is 0.9 times the cosine of their reference lists (bibliographic coupling); 0.9 is the cap of claims.py and was not tuned.
Articles vote with +1 or -1.  Five measures of support are compared:

  articles          number of articles behind the majority sign (the total number is analysed in literature_coverage.py)
  net votes         |sum of votes| / sqrt(number of articles), the reading as independent legs
  net votes, shared the same with the correlation of the articles, |1' R^-1 v| / sqrt(1' R^-1 1)
  effective legs    1' R^-1 1
  team distance     majority-based team distance: number of articles or shared references whose failure removes the majority,
                    by greedy removal; literature_coverage.py compares it with the exact minimum

The analysis was fixed before the labels were used: claims with two or more articles; primary measure the AUC with which
"net votes, shared" ranks confirmed above contradicted claims, and its difference to "net votes"; intervals from a
bootstrap over upstream genes, because claims about one gene share an experiment.
The limit of 150 articles per claim is technical (size of the matrices); literature_coverage.py repeats the analysis without it.
Writes results/literature.json.
"""
import json
import os

import numpy as np
from scipy.stats import norm, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
SHARED, LARGEST = 0.9, 150
CLEAR = {"GeneWays": 0.305, "Literome": 0.256}           # neutral band of the original study: pi between these values and one minus them


def auc(score, y, weight):
    order = np.argsort(score, kind="stable")
    s, y, w = score[order], y[order], weight[order]
    group = np.cumsum(np.r_[True, s[1:] != s[:-1]]) - 1
    neg, pos = np.bincount(group, w * ~y), np.bincount(group, w * y)
    below = np.r_[0, np.cumsum(neg)[:-1]]
    return float((pos * (below + neg / 2)).sum() / (pos.sum() * neg.sum()))


def team(votes, units):
    """Greedy number of failures (articles or shared references) that take the majority away.

    An upper bound of the exact minimum.  A result of one or two is exact, because the first step removes the unit with the
    largest gain and would have found a single failure that is enough.
    """
    alive, v, removed = np.ones(len(votes), bool), votes * np.sign(votes.sum()), 0
    while (v * alive).sum() > 0:
        gain = [(v * alive * u).sum() for u in units]
        k = int(np.argmax(gain)) if gain else -1
        if k < 0 or gain[k] <= 1:
            alive[np.where(alive & (v > 0))[0][0]] = False
        else:
            alive &= ~units[k]
        removed += 1
    return removed


def claims(D, source, largest=LARGEST, impute=None, details=None):
    """Measures of support per claim.  ``impute`` is the cosine given to a pair of articles of which one has no recorded reference."""
    g = {k.split("|")[1]: D[k] for k in D if k.startswith(source + "|")}
    key = g["up"] * 10 ** 7 + g["down"]
    start = np.r_[0, np.where(np.diff(np.sort(key, kind="stable")))[0] + 1, len(key)]
    order = np.argsort(key, kind="stable")
    where = np.empty(len(key), int)
    claim = np.empty(len(key), int)
    for c in range(len(start) - 1):
        rows = order[start[c]:start[c + 1]]
        where[rows], claim[rows] = np.arange(len(rows)), c
    pairs, edges = [[] for _ in range(len(start) - 1)], [[] for _ in range(len(start) - 1)]
    for a, b, n in zip(g["a"], g["b"], g["common"]):
        pairs[claim[a]].append((where[a], where[b], n / np.sqrt(max(g["references"][a], 1) * max(g["references"][b], 1))))
    for leg, ref in zip(g["leg"], g["reference"]):
        edges[claim[leg]].append((ref, where[leg]))
    rows = []
    for c in range(len(start) - 1):
        r = order[start[c]:start[c + 1]]
        K, v = len(r), g["sign"][r].astype(float)
        if not 2 <= K <= largest or v.sum() == 0:
            continue
        R = np.eye(K)
        for i, j, cosine in pairs[c]:
            R[i, j] = R[j, i] = SHARED * min(cosine, 1.0)
        listed = g["references"][r] > 0
        if impute is not None and not listed.all():
            unknown = ~(listed[:, None] & listed[None]) & ~np.eye(K, dtype=bool)
            R[unknown] = SHARED * impute
            values, vectors = np.linalg.eigh(R)                           # the filled matrix need not be a correlation matrix
            if values[0] < 0.1:                                           # smallest eigenvalue of the unfilled model: 1 - SHARED
                R = (vectors * np.maximum(values, 0.1)) @ vectors.T
                R /= np.sqrt(np.outer(np.diag(R), np.diag(R)))
        one = np.linalg.solve(R, np.ones(K))
        users = {}
        for ref, i in edges[c]:
            users.setdefault(ref, set()).add(i)
        units = {frozenset(u) for u in users.values()}
        units = [np.isin(np.arange(K), list(u)) for u in units if len(u) < K]
        coupling = R[np.triu_indices(K, 1)].mean()
        if details is not None:
            details.append((v, units))
        pi = g["pi"][r[0]]
        rows.append(dict(up=int(g["up"][r[0]]), down=int(g["down"][r[0]]), majority=int(np.sign(v.sum())), fewest=int(g["references"][r].min()), K=K, total=K, articles=max((v > 0).sum(), (v < 0).sum()), net=abs(v.sum()) / np.sqrt(K), shared=abs(one @ v) / np.sqrt(one.sum()), effective=one.sum(),
                         team=team(v, units), coupling=coupling, agreement=abs(v.mean()), known=float(listed.mean()),
                         response=float(np.sign(v.sum()) * norm.ppf(np.clip(pi, 1e-4, 1 - 1e-4))), clear=bool(pi < CLEAR[source] or pi > 1 - CLEAR[source])))
    return {k: np.array([q[k] for q in rows]) for k in rows[0]}


MEASURES = {"articles": "articles", "net votes": "net", "net votes, shared": "shared", "effective legs": "effective", "team distance": "team"}


def analyse(T, rng, draws=2000):
    y = T["response"] > 0
    genes, index = np.unique(T["up"], return_inverse=True)
    weights = [np.bincount(rng.integers(0, len(genes), len(genes)), minlength=len(genes))[index].astype(float) for _ in range(draws)]
    interval = lambda v: [float(q) for q in np.percentile(v, [2.5, 97.5])]                        # noqa: E731
    out = dict(claims=len(y), genes=len(genes), confirmed=float(y.mean()), confirmed_ci=interval([(w * y).sum() / w.sum() for w in weights]), measures={})
    boot = {}
    for name, k in MEASURES.items():
        s = T[k].astype(float)
        boot[name] = np.array([auc(s, y, w) for w in weights])
        out["measures"][name] = dict(auc=auc(s, y, np.ones(len(y))), ci=interval(boot[name]), rank_correlation=float(spearmanr(s, T["response"])[0]), bootstrap=np.round(boot[name][:1000], 5).tolist())
    for a, b in (("net votes, shared", "net votes"), ("effective legs", "articles"), ("team distance", "articles")):
        d = boot[a] - boot[b]
        out["measures"][a][f"minus {b}"] = [out["measures"][a]["auc"] - out["measures"][b]["auc"], *interval(d)]
    # among claims with the same number of articles: are strongly coupled claims confirmed less often?
    rank = np.zeros(len(y))
    for K in np.unique(T["K"]):
        at = T["K"] == K
        rank[at] = (T["coupling"][at] > np.median(T["coupling"][at])).astype(float) if at.sum() > 1 else 0.5
    hi, lo = rank == 1, rank == 0
    diff = [(w * y)[hi].sum() / w[hi].sum() - (w * y)[lo].sum() / w[lo].sum() for w in weights]
    out["coupled"] = dict(strong=float(y[hi].mean()), weak=float(y[lo].mean()), difference=[float(y[hi].mean() - y[lo].mean()), *interval(diff)], claims=[int(hi.sum()), int(lo.sum())])
    t = np.minimum(T["team"], 4)
    out["by_team"] = {}
    for k in np.unique(t):
        share = [(w * y)[t == k].sum() / max(w[t == k].sum(), 1) for w in weights]
        out["by_team"][int(k)] = dict(claims=int((t == k).sum()), confirmed=float(y[t == k].mean()), ci=interval(share), bootstrap=np.round(share[:1000], 5).tolist())
    out["effective_share"] = float(np.median(T["effective"] / T["K"]))
    out["several_articles_one_failure"] = float((T["team"][T["articles"] >= 3] == 1).mean())
    return out


def main():
    with np.load(os.path.join(HERE, "..", "data", "literature_claims.npz")) as z:
        D = {k: z[k] for k in z.files}
    out = {}
    for source in ("Literome", "GeneWays"):
        T = claims(D, source)
        for name, keep in (("all", np.ones(len(T["K"]), bool)), ("three or more articles", T["K"] >= 3), ("clear response", T["clear"])):
            r = analyse({k: v[keep] for k, v in T.items()}, np.random.default_rng(20261299))
            out[f"{source}, {name}"] = r
            print(source, name, r["claims"], {m: round(v["auc"], 4) for m, v in r["measures"].items()}, flush=True)
    with open(os.path.join(RESULTS, "literature.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
