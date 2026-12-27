"""ProvIsh away from its training conditions: hidden-edge rates, mechanisms, false edges, wrong priors, stability.

Writes results/robustness.json.  All models are trained once, on the claims of the first seed of train.py,
and applied without retraining to 1,800 new claims per condition.
"""
import json
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np                                                        # noqa: E402

import xfe                                                                # noqa: E402
from claims import HIDDEN, MECHANISMS, THRESHOLD, Claim, dataset, split, unit_remainders   # noqa: E402
from routes import featurise                                              # noqa: E402
from train import GROUPS, concentration_rule, stack                       # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
RATES = (0.0, 0.1, 0.25, 0.4, 0.55)


def named_is_fatal(claims, y, F):
    """Share of true single-point claims with a reported input in which the named input is fatal."""
    hits = []
    for i in np.where(y == 1)[0]:
        c = claims[i]
        users = c.seen.sum(0)
        ok = (users > 0) & (users < len(c.z))
        if ok.any():
            _, rest = unit_remainders(c.z, c.Lam, c.B)
            strength = c.seen.T.astype(float) @ np.round(c.z, 1) ** 2
            hits.append(rest[len(c.z) + np.where(ok, F["fatal"][i] + 1e-6 * strength, -np.inf).argmax()] < THRESHOLD)
    return float(np.mean(hits))


def main():
    rng = np.random.default_rng(20261241)
    claims, y = dataset(4000, HIDDEN, rng)
    tr, va, te = split(y, rng)
    F = featurise(claims)
    X = stack(F, GROUPS)
    model = xfe.XFEClassifier().fit(X[tr], y[tr], X[va], y[va])
    cover = xfe.linear_baseline(F["coverage"][tr], y[tr])
    plug = xfe.linear_baseline(F["plug_in"][tr], y[tr])
    counter = xfe.linear_baseline(F["counterfactual"][tr], y[tr])

    def evaluate(new, t, draw, hidden=HIDDEN, scale=1.0):
        G = featurise(new, hidden, scale)
        predictions = {"ProvIsh": model.predict(stack(G, GROUPS)), "LR, counterfactual routes": counter.predict(G["counterfactual"]),
                       "LR, coverage routes": cover.predict(G["coverage"]), "LR, plug-in theory": plug.predict(G["plug_in"]),
                       "plug-in theory, fixed rule": concentration_rule(G["plug_in"])}
        out = {k: xfe.bootstrap(p == t, draw) for k, p in predictions.items()}
        out["test_vs_coverage"] = xfe.mcnemar(predictions["ProvIsh"] == t, predictions["LR, coverage routes"] == t)
        out["named_is_fatal"] = named_is_fatal(new, t, G)
        return out

    draw = np.random.default_rng(3)
    out = dict(rates={}, rates_known={}, mechanisms={}, priors={})
    r2 = np.random.default_rng(20261243)
    for rate in RATES:
        new, t = dataset(600, rate, r2)
        out["rates"][str(rate)] = evaluate(new, t, draw)
        out["rates_known"][str(rate)] = evaluate(new, t, draw, hidden=max(rate, 0.001))
        print(rate, {k: v for k, v in out["rates"][str(rate)].items() if "test" not in k}, out["rates_known"][str(rate)]["ProvIsh"], flush=True)
    r3 = np.random.default_rng(20261249)
    for name, hide in MECHANISMS.items():
        new, t = dataset(600, hide, r3)
        shown = float(np.mean([c.seen.sum() for c in new]) / np.mean([c.B.sum() for c in new]))
        out["mechanisms"][name] = dict(evaluate(new, t, draw), reported_share=shown)
        print(name, round(shown, 3), {k: v for k, v in out["mechanisms"][name].items() if "test" not in k}, flush=True)
    test = [claims[i] for i in te]
    for label, hidden, scale in (("as assumed", 0.25, 1.0), ("hidden rate 0.10", 0.10, 1.0), ("hidden rate 0.40", 0.40, 1.0), ("loadings x 0.7", 0.25, 0.7), ("loadings x 1.3", 0.25, 1.3)):
        out["priors"][label] = evaluate(test, y[te], draw, hidden, scale)
        print(label, out["priors"][label]["ProvIsh"], out["priors"][label]["named_is_fatal"], flush=True)

    # stability of the explanation: another Monte Carlo seed, and one reported edge removed from the graph
    single = [i for i in te if y[i] == 1][:600]
    r4, same_seed, same_edge, same_class = np.random.default_rng(20261262), [], [], []
    from routes import counterfactual
    for i in single:
        c = claims[i]
        zr = np.round(c.z, 1)
        first = counterfactual(c.experiment, zr, c.seen, seed=i)[1]
        if first.max() == 0:
            continue
        same_seed.append(first.argmax() == counterfactual(c.experiment, zr, c.seen, seed=i + 10 ** 6)[1].argmax())
        edges = np.argwhere(c.seen)
        seen = c.seen.copy()
        seen[tuple(edges[r4.integers(len(edges))])] = False
        g = featurise([Claim(c.experiment, c.z, c.B, seen, c.Lam)])
        same_edge.append(first.argmax() == g["fatal"][0].argmax())
        same_class.append(model.predict(X[i][None])[0] == model.predict(stack(g, GROUPS))[0])
    out["stability"] = dict(claims=len(same_seed), other_seed=float(np.mean(same_seed)), one_edge_removed=float(np.mean(same_edge)), class_after_one_edge=float(np.mean(same_class)))
    print(out["stability"])
    with open(os.path.join(RESULTS, "robustness.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
