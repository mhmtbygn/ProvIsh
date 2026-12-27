"""Do the graph networks catch up with more capacity, longer training or more data?

tuned    GIN and the relational sum-max network with 128 units, five message rounds, 100 epochs or half the learning rate,
         on the first two data sets of repeats.py; the configuration with the best validation accuracy counts
size     training sets of 500, 1,500 and 6,000 claims per class; validation and test sets stay the same
Writes results/tuning.json.
"""
import json
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np                                                        # noqa: E402
import torch                                                              # noqa: E402

import networks                                                           # noqa: E402
import xfe                                                                # noqa: E402
from claims import HIDDEN, dataset, split                                 # noqa: E402
from repeats import FIRST_SEED                                            # noqa: E402
from routes import featurise                                              # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
CONFIGURATIONS = {"64 units, 3 rounds, 100 epochs, lr 0.001": (64, 3, 100, 1e-3), "128 units, 3 rounds, 100 epochs": (128, 3, 100, 2e-3), "128 units, 5 rounds, 60 epochs": (128, 5, 60, 1e-3)}
PER_CLASS = (500, 1500, 6000)


def fit(scheme, h, rounds, epochs, lr, sets, y, seed):
    original = networks.Network
    networks.Network = lambda s: original(s, h, rounds)
    try:
        return networks.fit(scheme, sets[0], y[0], sets[1], y[1], seed, epochs=epochs, lr=lr)
    finally:
        networks.Network = original


def tuned():
    out = {}
    for k in range(2):
        rng = np.random.default_rng(FIRST_SEED + k)
        claims, y = dataset(5200, HIDDEN, rng)
        parts = split(y, rng, 1500, 700, 3000)
        sets, labels = [networks.pack([claims[i] for i in p]) for p in parts], [y[p] for p in parts]
        for scheme in ("GIN", "sum-max"):
            for name, (h, r, e, lr) in CONFIGURATIONS.items():
                net, v = fit(scheme, h, r, e, lr, sets, labels, FIRST_SEED + k)
                out.setdefault(scheme, {}).setdefault(name, []).append(dict(validation=v, test=float((networks.predict(net, sets[2]) == labels[2]).mean())))
                print(k, scheme, name, out[scheme][name][-1], flush=True)
    return out


def size():
    out = {str(n): [] for n in PER_CLASS}
    for k in range(3):
        rng = np.random.default_rng(FIRST_SEED + 500 + k)
        claims, y = dataset(max(PER_CLASS) + 700 + 3000, HIDDEN, rng)
        tr, va, te = split(y, rng, max(PER_CLASS), 700, 3000)
        F = featurise(claims)["counterfactual"]
        sets = {p: networks.pack([claims[i] for i in q]) for p, q in (("va", va), ("te", te))}
        for n in PER_CLASS:
            use = np.concatenate([tr[y[tr] == c][:n] for c in range(3)])
            row = {"LR, counterfactual routes": float((xfe.linear_baseline(F[use], y[use]).predict(F[te]) == y[te]).mean())}
            a = networks.pack([claims[i] for i in use])
            for scheme in ("GIN", "sum-max"):
                net, _ = networks.fit(scheme, a, y[use], sets["va"], y[va], FIRST_SEED + k, epochs=40 if n < 6000 else 25)
                row[scheme] = float((networks.predict(net, sets["te"]) == y[te]).mean())
            out[str(n)].append(row)
            print(k, n, row, flush=True)
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = dict(tuned=tuned(), size=size())
    with open(os.path.join(RESULTS, "tuning.json"), "w") as f:
        json.dump(result, f, indent=1)
