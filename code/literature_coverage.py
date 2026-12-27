"""Reference coverage and other sensitivity analyses of the gene-regulation claims.

flow          number of claims left after every selection step
coverage      how many articles and claims have a recorded reference list
subsets       AUC of every measure, and the difference that the correction makes, in the analysed claims, in claims with a complete
              record, with at least 5, 10 or 20 recorded references per article, without the pairs that both collections hold,
              and with the claims of more than 150 articles added
unknown       pairs of articles of which one has no recorded reference get the mean, or the 90th percentile, of the cosines of
              the recorded pairs of the same collection in place of zero
team          exact majority-based team distance by integer programming against the greedy value
power         labels are simulated so that confirmation depends on the corrected net votes alone, with a random effect of the perturbed
              gene that reproduces the width of the interval of the confirmed share; the share of simulated label sets in which the
              interval of the difference between corrected and uncorrected votes lies above zero is the power of the main analysis
Intervals: 95%, 2,000 bootstrap draws over perturbed genes.  These analyses were added after the main analysis and are
exploratory.  Writes results/literature_coverage.json.
"""
import json
import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np                                                        # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp                 # noqa: E402

from literature import HERE, LARGEST, RESULTS, claims                     # noqa: E402

SCORES = {"articles": "articles", "total articles": "total", "net votes": "net", "net votes, shared": "shared", "effective legs": "effective", "team distance": "team"}
PAIRS = (("net votes, shared", "net votes"), ("effective legs", "articles"), ("team distance", "articles"), ("articles", "total articles"))


def aucs(score, y, W):
    """Weighted AUC for every column of W."""
    order = np.argsort(score, kind="stable")
    s, w, hit = score[order], W[order], y[order][:, None]
    first = np.r_[0, np.where(s[1:] != s[:-1])[0] + 1]
    pos, neg = np.add.reduceat(w * hit, first), np.add.reduceat(w * ~hit, first)
    below = np.cumsum(neg, 0) - neg
    return (pos * (below + neg / 2)).sum(0) / (pos.sum(0) * neg.sum(0))


def analyse(T, keep, draws=2000):
    T = {k: v[keep] for k, v in T.items()}
    y = T["response"] > 0
    genes, index = np.unique(T["up"], return_inverse=True)
    rng = np.random.default_rng(20261401)
    W = np.stack([np.bincount(rng.integers(0, len(genes), len(genes)), minlength=len(genes)) for _ in range(draws)], 1)[index].astype(np.float32)
    interval = lambda v: [float(q) for q in np.percentile(v, [2.5, 97.5])]                        # noqa: E731
    one = np.ones((len(y), 1), np.float32)
    value = {m: float(aucs(T[k].astype(float), y, one)[0]) for m, k in SCORES.items()}
    boot = {m: aucs(T[k].astype(float), y, W) for m, k in SCORES.items()}
    return dict(claims=len(y), genes=len(genes), confirmed=float(y.mean()), effective_share=float(np.median(T["effective"] / T["K"])),
                auc={m: [value[m], *interval(boot[m])] for m in SCORES}, minus={f"{a} minus {b}": [value[a] - value[b], *interval(boot[a] - boot[b])] for a, b in PAIRS})


def exact_team(v, units):
    """Smallest number of articles or shared references whose failure leaves no majority, by integer programming."""
    v = v * np.sign(v.sum())
    units = [u for u in units if (v[u] > 0).sum() >= 2]
    K, m = len(v), len(units)
    plus = np.where(v > 0)[0]
    # variables: unit fails (m), article alone fails (K), article is out (K)
    n = m + 2 * K
    U = np.array(units, float).T if m else np.zeros((K, 0))
    rows, low, high = [], [], []
    for i in range(K):
        a = np.zeros(n)
        a[:m], a[m + i], a[m + K + i] = U[i], 1, -1                       # out only if something covers it
        rows.append(a), low.append(0), high.append(np.inf)
        if v[i] < 0:
            for j in np.where(U[i] > 0)[0]:                               # an opposing article is lost with any of its units
                b = np.zeros(n)
                b[m + K + i], b[j] = 1, -1
                rows.append(b), low.append(0), high.append(np.inf)
    a = np.zeros(n)
    a[m + K:] = v
    rows.append(a), low.append(v.sum()), high.append(np.inf)              # votes removed reach the majority
    cost = np.r_[np.ones(m + K), np.zeros(K)]
    r = milp(cost, constraints=LinearConstraint(np.array(rows), low, high), integrality=np.ones(n), bounds=Bounds(0, 1), options=dict(time_limit=20))
    return int(round(r.fun)), bool(r.status == 0), len(plus)


def power(T, rng, target_width, sets=100, draws=300):
    """Power to see the difference that would follow if the corrected net votes were the whole truth."""
    genes, index = np.unique(T["up"], return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(genes), len(genes)), minlength=len(genes)) for _ in range(draws)], 1)[index].astype(np.float32)
    one = np.ones((len(index), 1), np.float32)
    x = np.unique(T["shared"], return_inverse=True)[1].astype(float)
    x = (x - x.mean()) / x.std()
    base = np.log((T["response"] > 0).mean() / (T["response"] <= 0).mean())
    draw = lambda slope, sigma: rng.random(len(x)) < 1 / (1 + np.exp(-(base + slope * x + sigma * rng.standard_normal(len(genes))[index])))   # noqa: E731
    width = {}
    for sigma in (0.0, 0.3, 0.6, 0.9, 1.2, 1.5):
        width[sigma] = float(np.mean([np.ptp(np.percentile((W * y[:, None]).sum(0) / W.sum(0), [2.5, 97.5])) for y in (draw(0.0, sigma) for _ in range(8))]))
    sigma = min(width, key=lambda s: abs(width[s] - target_width))
    out = dict(gene_effect=sigma, width=width[sigma], target_width=target_width, rows=[])
    for slope in (0.0, 0.2, 0.4, 0.8, 1.6):
        auc_c, diff, seen = [], [], 0
        for _ in range(sets):
            y = draw(slope, sigma)
            a, b = (aucs(T[k].astype(float), y, np.c_[one, W]) for k in ("shared", "net"))
            auc_c.append(a[0]), diff.append(a[0] - b[0])
            seen += np.percentile(a[1:] - b[1:], 2.5) > 0
        out["rows"].append(dict(slope=slope, auc=float(np.mean(auc_c)), difference=float(np.mean(diff)), power=seen / sets))
        print("power", out["rows"][-1], flush=True)
    return out


def main():
    with np.load(os.path.join(HERE, "..", "data", "literature_claims.npz")) as z:
        D = {k: z[k] for k in z.files}
    out, tables = {}, {}
    for source in ("Literome", "GeneWays"):
        details = []
        full = claims(D, source, largest=10 ** 6, details=details)
        main_set = full["K"] <= LARGEST
        tables[source] = full
        g = {k.split("|")[1]: D[k] for k in D if k.startswith(source + "|")}
        key, count = np.unique(g["up"] * 10 ** 7 + g["down"], return_counts=True)
        inside = np.isin(g["up"] * 10 ** 7 + g["down"], (full["up"] * 10 ** 7 + full["down"])[main_set])
        n = g["references"][inside]
        recorded = {(a, b): c / np.sqrt(g["references"][a] * g["references"][b]) for a, b, c in zip(g["a"], g["b"], g["common"]) if g["references"][a] > 0 and g["references"][b] > 0}
        # cosines of all pairs of articles with recorded lists, zeros included
        start = {}
        for i in np.where(inside)[0]:
            start.setdefault(g["up"][i] * 10 ** 7 + g["down"][i], []).append(i)
        cosines = np.array([recorded.get((a, b), recorded.get((b, a), 0.0)) for r in start.values() for q, a in enumerate(r) if g["references"][a] > 0 for b in r[q + 1:] if g["references"][b] > 0])
        s = out[source] = dict(
            flow={"labelled pairs with an article": len(key), "one article": int((count == 1).sum()), "two or more articles": int((count > 1).sum()), "no majority sign": int((count > 1).sum() - len(full["K"])),
                  "with a majority sign": len(full["K"]), "more than 150 articles": int((~main_set).sum()), "analysed": int(main_set.sum())},
            largest_claim=int(full["K"].max()),
            coverage=dict(articles=int(inside.sum()), without_references=float((n == 0).mean()), median_references=float(np.median(n[n > 0])), complete=int((full["known"][main_set] == 1).sum()),
                          incomplete=int((full["known"][main_set] < 1).sum()), none=int((full["known"][main_set] == 0).sum()), pairs_recorded=len(cosines), mean_cosine=float(cosines.mean()), p90_cosine=float(np.percentile(cosines, 90)),
                          two_recorded=int(sum((g["references"][r] > 0).sum() >= 2 for r in map(np.array, start.values())))),
            majority_differs_from_total=int((full["articles"] != full["total"])[main_set].sum()), subsets={}, unknown={})
        other = tables.get("Literome") if source == "GeneWays" else None
        subsets = {"analysed": main_set, "complete record": main_set & (full["known"] == 1), "incomplete record": main_set & (full["known"] < 1),
                   **{f"at least {q} references": main_set & (full["fewest"] >= q) for q in (5, 10, 20)}, "with claims of more than 150 articles": full["K"] > 0}
        if other is None:
            g2 = claims(D, "GeneWays")
            twin = np.isin(full["up"] * 10 ** 7 + full["down"], g2["up"] * 10 ** 7 + g2["down"])
        else:
            m2 = other["K"] <= LARGEST
            a, b = (other["up"] * 10 ** 7 + other["down"])[m2], full["up"] * 10 ** 7 + full["down"]
            twin = np.isin(b, a)
            sign = dict(zip(a, other["majority"][m2]))
            both = np.where(twin & main_set)[0]
            same = sum(sign[b[i]] == full["majority"][i] for i in both)
            out["overlap"] = dict(both=len(both), same_sign=int(same), other_sign=int(len(both) - same), distinct=int(m2.sum() + main_set.sum() - len(both)))
        subsets["pairs of one collection only"] = main_set & ~twin
        for name, keep in subsets.items():
            s["subsets"][name] = analyse(full, keep)
            r = s["subsets"][name]
            print(source, name, r["claims"], round(r["effective_share"], 3), {k: round(v[0], 4) for k, v in r["auc"].items()}, np.round(r["minus"]["net votes, shared minus net votes"], 4), flush=True)
        for name, value in (("mean", cosines.mean()), ("90th percentile", np.percentile(cosines, 90))):
            s["unknown"][name] = r = analyse(claims(D, source, impute=float(value)), slice(None))
            print(source, "unknown", name, round(float(value), 3), round(r["effective_share"], 3), np.round(r["minus"]["net votes, shared minus net votes"], 4), flush=True)
        width = np.ptp(json.load(open(os.path.join(RESULTS, "literature.json")))[f"{source}, all"]["confirmed_ci"])
        s["power"] = power({k: v[main_set] for k, v in full.items()}, np.random.default_rng(20261402), float(width))
        print(source, "differs", s["majority_differs_from_total"], {k: s["power"][k] for k in ("gene_effect", "width", "target_width")}, flush=True)
        # exact team distance where the greedy value is three or more; one and two are exact by construction
        greedy, exact, done = full["team"], full["team"].copy(), np.ones(len(full["team"]), bool)
        for i in np.where((greedy >= 3) & main_set)[0]:
            exact[i], done[i], _ = exact_team(*details[i])
        use = main_set & done
        full["exact"] = exact
        y = full["response"] > 0
        one = np.ones((int(use.sum()), 1))
        s["team"] = dict(checked=int(((greedy >= 3) & use).sum()), not_solved=int((main_set & ~done).sum()), equal=int((greedy == exact)[use].sum()), of=int(use.sum()), largest_difference=int((greedy - exact)[use].max()),
                         equal_among_checked=float((greedy == exact)[use & (greedy >= 3)].mean()), auc_exact=float(aucs(exact[use].astype(float), y[use], one)[0]), auc_greedy=float(aucs(greedy[use].astype(float), y[use], one)[0]),
                         universal_reference=float(np.mean([len(u) == 0 for _, u in details])))
        print(source, s["flow"], s["coverage"], s["team"], flush=True)
    print(out["overlap"])
    with open(os.path.join(RESULTS, "literature_coverage.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
