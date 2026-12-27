"""Class distributions other than the balanced one, and calibration of the class probabilities.  Ten data sets of repeats.py.

balanced      the test claims of repeats.py
natural       3,000 new claims per data set that keep the class frequencies of the generator, without any balancing
70/20/10      the balanced test claims weighted to 10% sub-threshold, 70% single-point and 20% robust claims
Models: logistic regression on the counterfactual routes (ProvIsh-LR), the shares of the completed graphs without training,
the relational sum-max network, and the full selection-and-voting pipeline (class only).  Probabilities are used as trained
on balanced claims, and after multiplication with the ratio of the class frequencies (prior-shift correction).  Three sources
of the frequencies are compared:
oracle        counted in the labels of the evaluated claims themselves; a reference case in which the frequencies are known
sample        counted in 300 further labelled natural claims per data set, which are not used for anything else
unlabelled    estimated from the predicted probabilities of the evaluated claims by expectation-maximization, without any label

usage: python calibration.py FIRST LAST     and then: python calibration.py join
"""
import json
import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np                                                        # noqa: E402
import torch                                                              # noqa: E402
from scipy import stats                                                   # noqa: E402

import networks                                                           # noqa: E402
import xfe                                                                # noqa: E402
from claims import HIDDEN, Claim, draw_structure, true_class              # noqa: E402
from completions import table                                             # noqa: E402
from priors import data, named_right                                      # noqa: E402
from repeats import FIRST_SEED, SETS                                      # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PARTS = os.path.join(RESULTS, "parts")
MODELS = ("ProvIsh-LR", "completed graphs", "sum-max")
SAMPLE = 300                                                              # labelled claims of the independent sample


def natural(n, rng):
    claims, labels = [], []
    while len(claims) < n:
        experiment, z, B, Lam = draw_structure(rng)
        if 5 <= np.sqrt((z ** 2).sum()) <= 8.5:
            claims.append(Claim(experiment, z, B, B & (rng.random(B.shape) > HIDDEN), Lam))
            labels.append(true_class(z, B, Lam))
    return claims, np.array(labels)


def sample_shares(k):
    """Class frequencies in an independent natural sample; one claim per class is added, so that no share is zero."""
    _, y = natural(SAMPLE, np.random.default_rng(FIRST_SEED + 19000 + k))
    return (np.bincount(y, minlength=3) + 1) / (len(y) + 3)


def unlabelled_shares(P, steps=1000):
    """Class frequencies by expectation-maximization from probabilities that were trained on balanced classes."""
    prior = np.full(3, 1 / 3)
    for _ in range(steps):
        new = corrected(P, prior).mean(0)
        if np.abs(new - prior).max() < 1e-8:
            break
        prior = new
    return prior


def corrected(P, prior):
    P = P * prior
    return P / P.sum(1, keepdims=True)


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
    count = lambda y: np.bincount(y, minlength=3) / len(y)               # noqa: E731
    oracle = [count(d["natural|y"]) for d in D]
    sample = [sample_shares(k) for k in range(SETS)]
    out = dict(agreement_with_stored_network=same, natural_shares=np.mean(oracle, 0).tolist(), sample_shares=[s.tolist() for s in sample], unlabelled_shares={}, scores={}, curves={}, named={}, differences={})
    target = np.array([0.1, 0.7, 0.2])
    values = {}
    for name in ("balanced", "natural", "70/20/10"):
        source = "natural" if name == "natural" else "balanced"
        out["scores"][name] = {}
        for m in MODELS:
            for how in {"balanced": ("",), "natural": ("", "oracle", "sample", "unlabelled"), "70/20/10": ("", "oracle")}[name]:
                rows = []
                for k, d in enumerate(D):
                    y, P = d[f"{source}|y"].astype(int), d[f"{source}|{m}"].astype(float)
                    w = np.ones(len(y)) if name != "70/20/10" else (target * 3)[y]
                    if how == "oracle":
                        P = corrected(P, oracle[k] if name == "natural" else target)
                    elif how == "sample":
                        P = corrected(P, sample[k])
                    elif how == "unlabelled":
                        found = unlabelled_shares(P)
                        out["unlabelled_shares"].setdefault(m, []).append(found.tolist())
                        P = corrected(P, found)
                    rows.append(scores(P, y, w))
                label = m + (f", {how}" if how else "")
                values[name, label] = np.array([r["accuracy"] for r in rows])
                out["scores"][name][label] = {q: [np.mean([r[q] for r in rows], 0).tolist(), np.std([r[q] for r in rows], 0, ddof=1).tolist()] for q in rows[0]}
    for a, b in (("ProvIsh-LR", "completed graphs"), ("ProvIsh-LR, oracle", "completed graphs"), ("ProvIsh-LR, sample", "completed graphs"), ("ProvIsh-LR, unlabelled", "completed graphs"), ("ProvIsh-LR, oracle", "ProvIsh-LR, sample"), ("ProvIsh-LR, sample", "sum-max, sample")):
        v = 100 * (values["natural", a] - values["natural", b])
        half = stats.t.ppf(0.975, SETS - 1) * v.std(ddof=1) / np.sqrt(SETS)
        out["differences"][f"{a} minus {b}"] = dict(mean=float(v.mean()), low=float(v.mean() - half), high=float(v.mean() + half), p=float(stats.ttest_1samp(v, 0).pvalue))
    for name in ("balanced", "natural"):
        for m in MODELS:
            y, P = np.concatenate([d[f"{name}|y"] for d in D]).astype(int), np.vstack([d[f"{name}|{m}"] for d in D]).astype(float)
            out["curves"][f"{name}|{m}"] = curve(P, y)
            if name == "natural":
                Q = np.vstack([corrected(d[f"natural|{m}"].astype(float), o) for d, o in zip(D, oracle)])
                out["curves"][f"{name}|{m}, oracle"] = curve(Q, y)
    rows = []
    for d, o, i in zip(D, oracle, sample):
        y, P, hit = d["natural|y"], d["natural|ProvIsh-LR"].astype(float), d["natural|named"]
        for q, prior in enumerate((np.ones(3), o, i)):
            pred = (P * prior).argmax(1)
            both = (pred == 1) & (y == 1) & (hit == 1)
            rows.append((q, both.sum() / (y == 1).sum(), both.sum() / (pred == 1).sum()))
    for q, name in enumerate(("as trained", "oracle", "sample")):
        v = np.array([r[1:] for r in rows if r[0] == q])
        out["named"][name] = dict(recall=[float(v[:, 0].mean()), float(v[:, 0].std(ddof=1))], precision=[float(v[:, 1].mean()), float(v[:, 1].std(ddof=1))])
    with open(os.path.join(RESULTS, "calibration.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(same, out["natural_shares"], out["named"])
    print(json.dumps(out["differences"], indent=0), np.round(sample, 3), {m: np.round(np.mean(v, 0), 3) for m, v in out["unlabelled_shares"].items()})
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
