"""Seven graph networks and the route models on ten independent data sets, and on five other generators.

The plan was fixed before the first run and is not changed by the results:
* ten data sets, seeds 20261301 to 20261310, each with 1,500 training, 700 validation and 3,000 test claims per class;
* every network is trained once per data set, with the schedule of networks.py, and validation picks the epoch;
* the primary quantity is the difference in test accuracy between a route model and a network on one data set, and
  the primary test is a paired t test over the ten data sets, corrected by Holm's method over the seven networks;
* the same trained models are applied, without retraining, to 600 claims per class of each generator of generators.py.

usage: python repeats.py FIRST LAST     (one or more processes)     and then: python repeats.py join
"""
import json
import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np                                                        # noqa: E402
import torch                                                              # noqa: E402

import networks                                                           # noqa: E402
import xfe                                                                # noqa: E402
from claims import HIDDEN, dataset, split                                 # noqa: E402
from generators import GENERATORS, dataset_from                           # noqa: E402
from routes import featurise                                              # noqa: E402
from train import GROUPS, stack                                           # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PARTS = os.path.join(RESULTS, "repeats")
FIRST_SEED, SETS = 20261301, 10
ROUTE_MODELS = ("ProvIsh", "LR, counterfactual routes", "LR, coverage routes")


def one_set(k):
    rng = np.random.default_rng(FIRST_SEED + k)
    claims, y = dataset(5200, HIDDEN, rng)
    tr, va, te = split(y, rng, 1500, 700, 3000)
    F = featurise(claims)
    X = stack(F, GROUPS)
    model = xfe.XFEClassifier().fit(X[tr], y[tr], X[va], y[va])
    counter = xfe.linear_baseline(F["counterfactual"][tr], y[tr])
    cover = xfe.linear_baseline(F["coverage"][tr], y[tr])

    def routes(G):
        return {"ProvIsh": model.predict(stack(G, GROUPS)), "LR, counterfactual routes": counter.predict(G["counterfactual"]),
                "LR, coverage routes": cover.predict(G["coverage"])}
    keep = {"y": y[te], **routes({g: v[te] for g, v in F.items() if isinstance(v, np.ndarray)})}
    new = {name: dataset_from(draw, 600, np.random.default_rng(FIRST_SEED + 1000 * (j + 1) + k)) for j, (name, draw) in enumerate(GENERATORS.items())}
    for name, (c, t) in new.items():
        keep[f"{name}|y"] = t
        keep.update({f"{name}|{m}": p for m, p in routes(featurise(c)).items()})
    sets = [networks.pack([claims[i] for i in part]) for part in (tr, va, te)]
    packed = {name: networks.pack(c) for name, (c, _) in new.items()}
    note = {}
    for scheme in networks.SCHEMES:
        with xfe.Cost() as cost:
            net, validation = networks.fit(scheme, sets[0], y[tr], sets[1], y[va], FIRST_SEED + k)
        keep[scheme] = networks.predict(net, sets[2])
        keep.update({f"{name}|{scheme}": networks.predict(net, data) for name, data in packed.items()})
        note[scheme] = dict(validation=validation, seconds=cost.seconds)
        print(k, scheme, round(float((keep[scheme] == y[te]).mean()), 4), round(cost.seconds), flush=True)
    print(k, {m: round(float((keep[m] == y[te]).mean()), 4) for m in ROUTE_MODELS}, model.rule_, flush=True)
    np.savez_compressed(os.path.join(PARTS, f"set_{k}.npz"), note=json.dumps(note), **{m: np.asarray(v).astype(np.int8) for m, v in keep.items()})


def holm(p):
    order, out, last = np.argsort(p), np.zeros(len(p)), 0.0
    for i, j in enumerate(order):
        last = min(1.0, max(last, (len(p) - i) * p[j]))
        out[j] = last
    return out


def compare(D, prefix, a, b):
    """Difference in accuracy of model a minus model b over the data sets, in per cent."""
    from scipy import stats
    d = np.array([100 * ((z[prefix + a] == z[prefix + "y"]).mean() - (z[prefix + b] == z[prefix + "y"]).mean()) for z in D])
    t = stats.ttest_1samp(d, 0)
    low, high = t.confidence_interval()
    return dict(mean=float(d.mean()), low=float(low), high=float(high), p=float(t.pvalue), ahead=int((d > 0).sum()), values=d.tolist())


def join():
    D = [dict(np.load(os.path.join(PARTS, f"set_{k}.npz"))) for k in range(SETS)]
    models = ROUTE_MODELS + networks.SCHEMES
    out = dict(sets=SETS, test_claims=len(D[0]["y"]), accuracy={}, recall={}, against={}, generators={},
               seconds={s: float(np.mean([json.loads(str(z["note"]))[s]["seconds"] for z in D])) for s in networks.SCHEMES})
    for m in models:
        a = np.array([(z[m] == z["y"]).mean() for z in D])
        out["accuracy"][m] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), values=a.tolist())
        out["recall"][m] = [float(np.mean([(z[m] == z["y"])[z["y"] == c].mean() for z in D])) for c in range(3)]
    for a in ROUTE_MODELS[:2]:
        rows = {s: compare(D, "", a, s) for s in networks.SCHEMES}
        for s, q in zip(rows, holm(np.array([r["p"] for r in rows.values()]))):
            rows[s]["holm"] = float(q)
        rows["LR, coverage routes"] = compare(D, "", a, "LR, coverage routes")
        out["against"][a] = rows
    out["against"]["ProvIsh"]["LR, counterfactual routes"] = compare(D, "", "ProvIsh", "LR, counterfactual routes")
    for g in GENERATORS:
        out["generators"][g] = dict(accuracy={m: float(np.mean([(z[f"{g}|{m}"] == z[f"{g}|y"]).mean() for z in D])) for m in models},
                                    against={s: compare(D, f"{g}|", "LR, counterfactual routes", s) for s in networks.SCHEMES})
    with open(os.path.join(RESULTS, "repeats.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("accuracy", "against")}, indent=0)[:6000])


if __name__ == "__main__":
    os.makedirs(PARTS, exist_ok=True)
    torch.set_num_threads(1)
    if sys.argv[1] == "join":
        join()
    else:
        for k in range(int(sys.argv[1]), int(sys.argv[2])):
            if not os.path.exists(os.path.join(PARTS, f"set_{k}.npz")):
                one_set(k)
