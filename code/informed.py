"""Networks that are given what the routes know, on the ten data sets of repeats.py.

priors   every reported edge carries the median loading of its type as a weight, the input nodes carry the median loading,
         its square, the probability that the input serves both experiments, the spread and the hidden-edge rate, and every
         leg carries the shared part of its variance that follows from the reported edges
routes   the eight counterfactual routes, standardised on the training claims, enter the read-out of the network
Schedule, data, splits and seeds are those of repeats.py, so that all models are compared on the same test claims.  The two
strongest networks of the main comparison are used.

usage: python informed.py FIRST LAST     (one or more processes)     and then: python informed.py join
"""
import json
import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np                                                        # noqa: E402
import torch                                                              # noqa: E402
from torch import nn                                                      # noqa: E402
from torch.nn import functional as F                                      # noqa: E402

import networks                                                           # noqa: E402
import xfe                                                                # noqa: E402
from claims import HIDDEN, MEDIAN_LOADING, P_COMMON, SPREAD               # noqa: E402
from completions import table                                             # noqa: E402
from priors import data                                                   # noqa: E402
from repeats import FIRST_SEED, SETS, compare                             # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PARTS = os.path.join(RESULTS, "parts")
VARIANTS = tuple(f"{s}, {v}" for s in ("sum-max", "GIN") for v in ("priors", "routes"))


class Informed(networks.Network):
    """The network of networks.py with the priors on its nodes and edges, or with the routes in its read-out."""

    def __init__(self, scheme, variant, h=64):
        super().__init__(scheme, h)
        self.variant = variant
        if variant == "priors":
            median = torch.tensor(np.repeat(MEDIAN_LOADING, 2), dtype=torch.float32)
            common = torch.tensor(np.repeat(P_COMMON, 2), dtype=torch.float32)
            constant = torch.ones(networks.INPUTS)
            self.register_buffer("weight", median)
            self.kind = torch.cat([self.kind, torch.stack([median * 4, median ** 2 * 10, common, constant * SPREAD, constant * HIDDEN], 1)], 1)
            self.input, self.leg = nn.Linear(13, h), nn.Linear(6, h)
        else:
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(5 * h + 8, h), nn.ReLU(), nn.Linear(h, 3))

    def forward(self, X, A, M, C):
        mask = M[..., None]
        if self.variant == "priors":
            shared = (A * self.weight ** 2).sum(2, keepdim=True)
            X = torch.cat([X, shared * 4, X[..., 3:] * shared / (1 - shared)], -1)
            A = A * self.weight * 4
        H = F.relu(self.leg(X)) * mask
        G = F.relu(self.input(self.kind)).expand(len(X), -1, -1)
        for layer in self.rounds:
            H, G = layer(H, G, A, mask)
        used = (A.sum(1) > 0).float()[..., None]
        out = [H.sum(1) / 5, H.amax(1), (G * used).sum(1) / 6, (G * used).amax(1), G.amax(1)]
        return self.head(torch.cat(out + ([C] if self.variant == "routes" else []), -1))


def fit(name, sets, y, seed):
    scheme, variant = name.split(", ")
    original = networks.Network
    networks.Network = lambda s: Informed(s, variant)
    try:
        return networks.fit(scheme, sets[0], y[0], sets[1], y[1], seed)
    finally:
        networks.Network = original


def one_set(k):
    claims, y, tr, va, te = data(k)
    C, _ = table(claims)
    C = (C - C[tr].mean(0)) / C[tr].std(0)
    sets = [networks.pack([claims[i] for i in p]) + (torch.from_numpy(C[p].astype(np.float32)),) for p in (tr, va, te)]
    keep, note = {"y": y[te]}, {}
    for name in VARIANTS:
        with xfe.Cost() as cost:
            net, validation = fit(name, sets, (y[tr], y[va]), FIRST_SEED + k)
        keep[name] = networks.predict(net, sets[2])
        note[name] = dict(validation=validation, seconds=cost.seconds, parameters=sum(p.numel() for p in net.parameters()))
        print(k, name, round(float((keep[name] == y[te]).mean()), 4), round(cost.seconds), flush=True)
    np.savez_compressed(os.path.join(PARTS, f"informed_{k}.npz"), note=json.dumps(note), **{m: np.asarray(v).astype(np.int8) for m, v in keep.items()})


def join():
    P = [dict(np.load(os.path.join(PARTS, f"informed_{k}.npz"))) for k in range(SETS)]
    D = [dict(np.load(os.path.join(RESULTS, "repeats", f"set_{k}.npz"))) for k in range(SETS)]
    out = dict(accuracy={}, routes_minus={}, minus_plain={})
    for p, d in zip(P, D):
        assert (p["y"] == d["y"]).all()
        d.update({n: p[n] for n in VARIANTS})
    for n in VARIANTS:
        a = np.array([(d[n] == d["y"]).mean() for d in D])
        out["accuracy"][n] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), values=a.tolist())
        out["routes_minus"][n] = compare(D, "", "LR, counterfactual routes", n)
        out["minus_plain"][n] = compare(D, "", n, n.split(",")[0])
    out["parameters"] = {**{s: sum(p.numel() for p in networks.Network(s).parameters()) for s in networks.SCHEMES}, **{n: v["parameters"] for n, v in json.loads(str(P[0]["note"])).items()}}
    with open(os.path.join(RESULTS, "informed.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=0))


if __name__ == "__main__":
    os.makedirs(PARTS, exist_ok=True)
    torch.set_num_threads(1)
    if sys.argv[1] == "join":
        join()
    else:
        for k in range(int(sys.argv[1]), int(sys.argv[2])):
            if not os.path.exists(os.path.join(PARTS, f"informed_{k}.npz")):
                one_set(k)
