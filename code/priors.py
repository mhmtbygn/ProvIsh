"""How much of the accuracy comes from knowing the generator?  Ten data sets of repeats.py, same claims and splits.

stated      assumptions of the generator (the setting of the main study)
estimated   medians of the six loadings, their spread and the hidden-edge rate fitted on the training claims alone, from a
            start that knows nothing about the types (all medians 0.25); the share of common inputs is counted in the reports
flat        the same start without any fitting: one median for all types and no preference between common and separate inputs
wrong       three joint random errors per data set: every median times a log-normal factor (spread 0.4), hidden-edge rate
            uniform in 0.10-0.40, spread of the loadings uniform in 0.2-0.8, shares of common inputs uniform in 0-1
grid        the posterior of the edge density under the uniform prior of the generator, evaluated numerically on a grid of 105
            points, in place of the beta approximation
In every setting logistic regression is trained on the routes of that setting.

The estimated priors minimize a classification loss.  They are predictive parameters and not uniquely identified estimates of
the parameters of the generator.

usage: python priors.py FIRST LAST     (one or more processes)     and then: python priors.py join
"""
import json
import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np                                                        # noqa: E402
from scipy.optimize import minimize                                       # noqa: E402
from sklearn.metrics import log_loss                                      # noqa: E402

import xfe                                                                # noqa: E402
from claims import HIDDEN, THRESHOLD, dataset, split, unit_remainders     # noqa: E402
from completions import Prior, table                                      # noqa: E402
from repeats import FIRST_SEED, SETS, compare, holm                       # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PARTS = os.path.join(RESULTS, "parts")


def data(k):
    rng = np.random.default_rng(FIRST_SEED + k)
    claims, y = dataset(5200, HIDDEN, rng)
    return claims, y, *split(y, rng, 1500, 700, 3000)


def common_share(claims):
    """Share of inputs that serve both experiments, counted where a leg of the second experiment reports the type."""
    shared, own = np.zeros(6), np.zeros(6)
    for c in claims:
        second = c.seen[c.experiment == 1]
        if len(second) and (c.experiment == 0).any():
            shared += second[:, 0::2].any(0)
            own += second[:, 1::2].any(0)
    return shared / np.maximum(shared + own, 1)


def estimate(claims, y, evaluations=130):
    """Fit medians, spread and hidden-edge rate by the training log-loss of logistic regression on the routes."""
    p_common = common_share(claims)

    def prior(v):
        return Prior(0.25 * np.exp(v[:6]), 0.4 * np.exp(v[6]), 1 / (1 + np.exp(-v[7])), p_common)

    def loss(v):
        X, _ = table(claims, prior(v), draws=48)
        return log_loss(y, xfe.linear_baseline(X, y).predict_proba(X)) + 0.0005 * (v[:7] ** 2).sum()

    start = np.r_[np.zeros(7), np.log(0.15 / 0.85)]
    fit = minimize(loss, start, method="COBYQA", bounds=[(-1.6, 1.2)] * 6 + [(-1.4, 0.9), (-2.9, 0.4)],
                   options=dict(maxfev=evaluations, initial_tr_radius=0.4, final_tr_radius=0.02))
    return prior(fit.x), float(loss(start)), float(fit.fun)


def named_right(claims, index, fatal):
    """For true single-point claims with a reported input: does the named input end the claim?"""
    out = np.full(len(index), -1, np.int8)
    for q, i in enumerate(index):
        c = claims[i]
        users = c.seen.sum(0)
        ok = (users > 0) & (users < len(c.z))
        if ok.any():
            _, rest = unit_remainders(c.z, c.Lam, c.B)
            strength = c.seen.T.astype(float) @ np.round(c.z, 1) ** 2
            out[q] = rest[len(c.z) + np.where(ok, fatal[q] + 1e-6 * strength, -np.inf).argmax()] < THRESHOLD
    return out


def one_set(k):
    claims, y, tr, va, te = data(k)
    train, test = [claims[i] for i in tr], [claims[i] for i in te]
    rng = np.random.default_rng(FIRST_SEED + 7000 + k)
    fitted, before, after = estimate(train, y[tr])
    settings = {"stated": Prior(), "estimated": fitted, "flat": Prior(np.full(6, 0.25), 0.4, 0.25, np.full(6, 0.5)), "grid": Prior(beta=(0.0, 0.0))}
    for j in range(3):
        settings[f"wrong {j}"] = Prior(Prior().medians * np.exp(0.4 * rng.standard_normal(6)), rng.uniform(0.2, 0.8), rng.uniform(0.10, 0.40), rng.random(6))
    keep, note = {"y": y[te]}, {"loss": [before, after]}
    for name, prior in settings.items():
        A, _ = table(train, prior, seeds=tr)
        B, fatal = table(test, prior, seeds=te)
        model = xfe.linear_baseline(A, y[tr])
        keep[name] = model.predict(B)
        keep[f"{name}|probability"] = model.predict_proba(B).astype(np.float32)
        keep[f"{name}|named"] = named_right(claims, te, fatal)
        note[name] = dict(medians=np.asarray(prior.medians).tolist(), spread=prior.spread, hidden=prior.hidden, p_common=np.asarray(prior.p_common).tolist())
        print(k, name, round(float((keep[name] == y[te]).mean()), 4), flush=True)
    print(k, "estimated", np.round(fitted.medians, 3), round(fitted.spread, 3), round(fitted.hidden, 3), np.round(fitted.p_common, 2), before, after, flush=True)
    np.savez_compressed(os.path.join(PARTS, f"priors_{k}.npz"), note=json.dumps(note), **keep)


def join():
    P = [dict(np.load(os.path.join(PARTS, f"priors_{k}.npz"))) for k in range(SETS)]
    D = [dict(np.load(os.path.join(RESULTS, "repeats", f"set_{k}.npz"))) for k in range(SETS)]
    for p, d in zip(P, D):
        assert (p["y"] == d["y"]).all() and (p["stated"] == d["LR, counterfactual routes"]).mean() > 0.999
        d.update({f"prior {n}": p[n] for n in ("stated", "estimated", "flat", "grid", "wrong 0", "wrong 1", "wrong 2")})
    note = [json.loads(str(p["note"])) for p in P]
    networks = ("GCN", "GraphSAGE", "GIN", "GAT", "R-GCN", "HGT", "sum-max")
    out = dict(accuracy={}, named={}, against={}, estimated={})
    for n in ("stated", "estimated", "flat", "grid"):
        a = np.array([(d[f"prior {n}"] == d["y"]).mean() for d in D])
        out["accuracy"][n] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), values=a.tolist())
        rows = {s: compare(D, "", f"prior {n}", s) for s in networks}
        for s, q in zip(rows, holm(np.array([r["p"] for r in rows.values()]))):
            rows[s]["holm"] = float(q)
        rows["LR, coverage routes"] = compare(D, "", f"prior {n}", "LR, coverage routes")
        rows["stated"] = compare(D, "", f"prior {n}", "prior stated") if n != "stated" else None
        out["against"][n] = rows
        hit = [p[f"{n}|named"][(p["y"] == 1) & (p[f"{n}|named"] >= 0)] for p in P]
        out["named"][n] = dict(mean=float(np.mean([h.mean() for h in hit])), sd=float(np.std([h.mean() for h in hit], ddof=1)))
    wrong = np.array([[(d[f"prior wrong {j}"] == d["y"]).mean() for j in range(3)] for d in D])
    best = np.array([(d["sum-max"] == d["y"]).mean() for d in D])
    cover = np.array([(d["LR, coverage routes"] == d["y"]).mean() for d in D])
    hit = np.array([[p[f"wrong {j}|named"][(p["y"] == 1) & (p[f"wrong {j}|named"] >= 0)].mean() for j in range(3)] for p in P])
    out["wrong"] = dict(mean=float(wrong.mean()), sd=float(wrong.std(ddof=1)), low=float(wrong.min()), high=float(wrong.max()), values=wrong.tolist(), named=[float(hit.mean()), float(hit.min()), float(hit.max())],
                        ahead_of_sum_max=int((wrong > best[:, None]).sum()), ahead_of_coverage=int((wrong > cover[:, None]).sum()), of=int(wrong.size), minus_sum_max=float((wrong - best[:, None]).mean()))
    for key in ("medians", "spread", "hidden", "p_common"):
        v = np.array([n["estimated"][key] for n in note])
        out["estimated"][key] = dict(mean=np.mean(v, 0).tolist(), sd=np.std(v, 0, ddof=1).tolist())
    with open(os.path.join(RESULTS, "priors.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("accuracy", "named", "wrong", "estimated")}, indent=0))
    for n in out["against"]:
        print(n, {s: (round(r["mean"], 2), round(r["low"], 2), round(r["high"], 2), r.get("holm"), r["ahead"]) for s, r in out["against"][n].items() if r})


if __name__ == "__main__":
    os.makedirs(PARTS, exist_ok=True)
    if sys.argv[1] == "join":
        join()
    else:
        for k in range(int(sys.argv[1]), int(sys.argv[2])):
            if not os.path.exists(os.path.join(PARTS, f"priors_{k}.npz")):
                one_set(k)
