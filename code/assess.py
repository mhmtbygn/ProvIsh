"""Evidence report for one claim whose graph is only partly reported.

usage: python assess.py CLAIM.json [--hidden 0.25] [--scale 1.0] [--draws 2000]

The file lists legs and inputs, for example

  {"legs":   {"A1": {"z": 2.7, "experiment": 0}, "B1": {"z": 2.0, "experiment": 1}},
   "inputs": [{"name": "PDF", "type": "PDF", "legs": ["A1", "B1"]}]}

Types are Lum, Gen, PDF, Jes, Tag and Evt.  An input of one type may appear once per experiment.
The report uses the completions of the graph and no trained model.  The critical shift of an input is the error, in
standard deviations, at which the claim falls below 5 sigma; it is computed from the reported edges and median loadings.  The share of unreported edges,
the median loadings (claims.MEDIAN_LOADING, multiplied by --scale) and their spread are assumptions.
"""
import argparse
import json

import numpy as np

from claims import CLASSES, HIDDEN, MEDIAN_LOADING, TYPES, cap_loadings, critical_shifts
from routes import counterfactual


def read_claim(path):
    with open(path) as f:
        claim = json.load(f)
    legs = list(claim["legs"])
    z = np.array([claim["legs"][k]["z"] for k in legs], float)
    experiment = np.array([claim["legs"][k].get("experiment", 0) for k in legs], int)
    if not 2 <= len(legs) <= 10 or not np.isin(experiment, (0, 1)).all():
        raise SystemExit("2 to 10 legs from experiments 0 and 1 are expected")
    seen, names = np.zeros((len(legs), 12), bool), {}
    for item in claim["inputs"]:
        users = [legs.index(k) for k in item["legs"]]
        column = 2 * TYPES.index(item["type"]) + int(all(experiment[k] == 1 for k in users))
        if column in names:
            raise SystemExit(f"two inputs of type {item['type']} for the same experiment")
        names[column] = item["name"]
        seen[users, column] = True
    return legs, z, experiment, seen, names


def report(path, hidden=HIDDEN, scale=1.0, draws=2000):
    legs, z, experiment, seen, names = read_claim(path)
    route, fatal = counterfactual(experiment, z, seen, hidden, scale, draws)
    common = [n for c, n in names.items() if seen[:, c].all()]
    shift = critical_shifts(z, cap_loadings(seen * scale * np.repeat(MEDIAN_LOADING, 2)))
    return dict(legs=len(legs), naive_significance=float(np.sqrt((z ** 2).sum())), mean_significance=float(route[0]), mean_after_worst_failure=float(route[2]),
                shares=dict(zip(CLASSES, route[4:7].round(3).tolist())), most_frequent_class=CLASSES[int(route[4:7].argmax())],
                rests_on=names[int(fatal.argmax())] if fatal.max() > 0 else None,
                probability_that_the_claim_ends={n: float(round(fatal[c], 3)) for c, n in sorted(names.items(), key=lambda q: -fatal[q[0]]) if n not in common},
                critical_shift_of_reported_inputs={n: float(round(shift[c], 2)) if np.isfinite(shift[c]) else None for c, n in names.items()}, used_by_every_leg=common)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("claim")
    p.add_argument("--hidden", type=float, default=HIDDEN)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--draws", type=int, default=2000)
    o = p.parse_args()
    print(json.dumps(report(o.claim, o.hidden, o.scale, o.draws), indent=1))
