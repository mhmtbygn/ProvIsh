"""Class distributions other than the balanced one, and calibration of the class probabilities.  Ten data sets of repeats.py.

balanced      the test claims of repeats.py
natural       3,000 new claims per data set that keep the class frequencies of the generator, without any balancing
70/20/10      the balanced test claims weighted to 10% sub-threshold, 70% single-point and 20% robust claims
Models: logistic regression on the counterfactual routes (ProvIsh-LR), the shares of the completed graphs without training,
the relational sum-max network, and the full selection-and-voting pipeline (class only).  Probabilities are used as trained
on balanced claims, and after multiplication with the ratio of the class frequencies, which assumes that these are known.

usage: python calibration.py FIRST LAST     and then: python calibration.py join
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
from claims import HIDDEN, Claim, draw_structure, true_class              # noqa: E402
from completions import table                                             # noqa: E402
from priors import data, named_right                                      # noqa: E402
from repeats import FIRST_SEED, SETS                                      # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PARTS = os.path.join(RESULTS, "parts")
MODELS = ("ProvIsh-LR", "completed graphs", "sum-max")


def natural(n, rng):
    claims, labels = [], []
    while len(claims) < n:
        experiment, z, B, Lam = draw_structure(rng)
        if 5 <= np.sqrt((z ** 2).sum()) <= 8.5:
            claims.append(Claim(experiment, z, B, B & (rng.random(B.shape) > HIDDEN), Lam))
            labels.append(true_class(z, B, Lam))
    return claims, np.array(labels)


@torch.no_grad()
def probability(net, claims):
    net.eval()
    part = networks.pack(claims)
    return torch.cat([torch.softmax(net(*(t[i:i + 1000] for t in part)), 1) for i in range(0, len(claims), 1000)]).numpy()


def one_set(k):
    claims, y, tr, va, te = data(k)
    new, t = natural(3000, np.random.default_rng(FIRST_SEED + 9000 + k))
    train, test = [claims[i] for i in tr], [claims[i] for i in te]
    A, B, (C, fatal) = table(train, seeds=tr)[0], table(test, seeds=te)[0], table(new)
    lr = xfe.linear_baseline(A, y[tr])
    net, _ = networks.fit("sum-max", networks.pack(train), y[tr], networks.pack([claims[i] for i in va]), y[va], FIRST_SEED + k)
    keep = {"balanced|y": y[te], "natural|y": t, "natural|named": named_right(new, range(len(new)), fatal)}
    for name, X, c in (("balanced", B, test), ("natural", C, new)):
        keep.update({f"{name}|ProvIsh-LR": lr.predict_proba(X), f"{name}|completed graphs": (X[:, 4:7] + 1e-3) / (1 + 3e-3), f"{name}|sum-max": probability(net, c)})
    np.savez_compressed(os.path.join(PARTS, f"calibration_{k}.npz"), **{m: np.asarray(v).astype(np.float32 if v.ndim == 2 else np.int8) for m, v in keep.items()})
    print(k, "natural shares", np.bincount(t) / len(t), {m: round(float((keep[f"natural|{m}"].argmax(1) == t).mean()), 4) for m in MODELS}, flush=True)


def scores(P, y, w):
    """Weighted accuracy, balanced accuracy, macro-F1, Brier score and expected calibration error (top label, 15 bins)."""
    pred, w = P.argmax(1), w / w.sum()
    cm = np.array([[w[(y == a) & (pred == b)].sum() for b in range(3)] for a in range(3)])
    recall, precision = np.diag(cm) / cm.sum(1), np.diag(cm) / np.maximum(cm.sum(0), 1e-12)
    top = P.max(1)
    cell = np.minimum((top * 15).astype(int), 14)
    size, conf, hit = (np.bincount(cell, v, 15) for v in (w, w * top, w * (pred == y)))
    return dict(accuracy=float(np.trace(cm)), balanced=float(recall.mean()), macro_f1=float(np.mean(2 * recall * precision / np.maximum(recall + precision, 1e-12))),
                brier=float((w * ((P - np.eye(3)[y]) ** 2).sum(1)).sum()), ece=float(np.abs(conf - hit).sum()), precision=precision.tolist(), recall=recall.tolist())


def curve(P, y, bins=10):
    """Observed against predicted probability of every class, pooled over the classes."""
    p, hit = P.ravel(), np.eye(3)[y].ravel()
    cell = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(cell, minlength=bins)
    return dict(n=n.tolist(), predicted=(np.bincount(cell, p, bins) / np.maximum(n, 1)).tolist(), observed=(np.bincount(cell, hit, bins) / np.maximum(n, 1)).tolist())


def join():
    D = [dict(np.load(os.path.join(PARTS, f"calibration_{k}.npz"))) for k in range(SETS)]
    stored = [dict(np.load(os.path.join(RESULTS, "repeats", f"set_{k}.npz"))) for k in range(SETS)]
    same = [float((d["balanced|sum-max"].argmax(1) == s["sum-max"]).mean()) for d, s in zip(D, stored)]
    out = dict(agreement_with_stored_network=same, natural_shares=np.mean([np.bincount(d["natural|y"], minlength=3) / len(d["natural|y"]) for d in D], 0).tolist(), scores={}, curves={}, named={})
    target = np.array([0.1, 0.7, 0.2])
    for name in ("balanced", "natural", "70/20/10"):
        source = "natural" if name == "natural" else "balanced"
        out["scores"][name] = {}
        for m in MODELS:
            for corrected in ((False, True) if name != "balanced" else (False,)):
                rows = []
                for d in D:
                    y, P = d[f"{source}|y"].astype(int), d[f"{source}|{m}"].astype(float)
                    prior = np.bincount(y, minlength=3) / len(y) if name == "natural" else target if name == "70/20/10" else np.full(3, 1 / 3)
                    w = np.ones(len(y)) if name != "70/20/10" else (target * 3)[y]
                    if corrected:
                        P = P * prior
                        P = P / P.sum(1, keepdims=True)
                    rows.append(scores(P, y, w))
                out["scores"][name][m + (", corrected" if corrected else "")] = {q: [np.mean([r[q] for r in rows], 0).tolist(), np.std([r[q] for r in rows], 0, ddof=1).tolist()] for q in rows[0]}
    for name in ("balanced", "natural"):
        for m in MODELS:
            y, P = np.concatenate([d[f"{name}|y"] for d in D]).astype(int), np.vstack([d[f"{name}|{m}"] for d in D]).astype(float)
            out["curves"][f"{name}|{m}"] = curve(P, y)
            if name == "natural":
                Q = P * np.array(out["natural_shares"])
                out["curves"][f"{name}|{m}, corrected"] = curve(Q / Q.sum(1, keepdims=True), y)
    rows = []
    for d in D:
        y, P, hit = d["natural|y"], d["natural|ProvIsh-LR"] * np.array(out["natural_shares"]), d["natural|named"]
        for q, pred in enumerate((d["natural|ProvIsh-LR"].argmax(1), P.argmax(1))):
            both = (pred == 1) & (y == 1) & (hit == 1)
            rows.append((q, both.sum() / (y == 1).sum(), both.sum() / (pred == 1).sum()))
    for q, name in enumerate(("as trained", "corrected")):
        v = np.array([r[1:] for r in rows if r[0] == q])
        out["named"][name] = dict(recall=[float(v[:, 0].mean()), float(v[:, 0].std(ddof=1))], precision=[float(v[:, 1].mean()), float(v[:, 1].std(ddof=1))])
    with open(os.path.join(RESULTS, "calibration.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(same, out["natural_shares"], out["named"])
    for name, rows in out["scores"].items():
        for m, r in rows.items():
            print(name, m, {q: (np.round(v[0], 4).tolist(), np.round(v[1], 4).tolist()) for q, v in r.items() if q not in ("precision", "recall")}, "P", np.round(r["precision"][0], 3))


if __name__ == "__main__":
    os.makedirs(PARTS, exist_ok=True)
    torch.set_num_threads(1)
    if sys.argv[1] == "join":
        join()
    else:
        for k in range(int(sys.argv[1]), int(sys.argv[2])):
            if not os.path.exists(os.path.join(PARTS, f"calibration_{k}.npz")):
                one_set(k)
