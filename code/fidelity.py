"""Three audits on the first data set, and the named input on ten data sets.

convergence   accuracy and named input against the number of completed graphs, and against the prior of the edge density
fidelity      local deletion: for one claim, routes are set to their training mean, and it is recorded whether the decision
              changes; the route with the largest contribution is compared with one drawn at random and with the smallest.
              For logistic regression the contributions are the exact terms of the margin between the two leading classes, for
              the selection-and-voting pipeline they are weight x standardised class difference x standardised route
named         conditional accuracy, end-to-end recall and end-to-end precision of the named input, with paired tests
card          the terms of the margin for one explained claim
usage: python fidelity.py [convergence] [fidelity] [named] [card]       writes results/fidelity.json
"""
import json
import os
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np                                                        # noqa: E402
from scipy import stats                                                   # noqa: E402

import xfe                                                                # noqa: E402
from claims import HIDDEN, MAX_SHARED, MEDIAN_LOADING, SPREAD, THRESHOLD, dataset, draw_structure, split, unit_remainders   # noqa: E402
from completions import Prior, table                                      # noqa: E402
from priors import data                                                   # noqa: E402
from repeats import SETS                                                  # noqa: E402
from routes import featurise                                              # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PATH = os.path.join(RESULTS, "fidelity.json")


def first_set():
    rng = np.random.default_rng(20261241)
    claims, y = dataset(4000, HIDDEN, rng)
    return claims, y, *split(y, rng)


def named(claims, index, fatal):
    """Whether the named input, and the input with the largest covered strength, end each claim; -1 without a reported input."""
    out = np.full((len(index), 2), -1, int)
    tie = 0
    for q, i in enumerate(index):
        c = claims[i]
        users = c.seen.sum(0)
        ok = (users > 0) & (users < len(c.z))
        if ok.any():
            _, rest = unit_remainders(c.z, c.Lam, c.B)
            strength = c.seen.T.astype(float) @ np.round(c.z, 1) ** 2
            for j, score in enumerate((fatal[q] + 1e-6 * strength, strength)):
                out[q, j] = rest[len(c.z) + np.where(ok, score, -np.inf).argmax()] < THRESHOLD
            top = np.where(ok, fatal[q], -1)
            tie += top.max() > 0 and (top == top.max()).sum() > 1
    return out, tie


def convergence():
    claims, y, tr, va, te = first_set()
    use = np.r_[tr, te]
    pick, t = [claims[i] for i in use], y[te]
    n = len(tr)
    single = np.where(t == 1)[0]
    out = dict(draws={}, density={})
    reference = None
    for draws in (2048, 16, 32, 64, 128, 256, 512):
        start = time.perf_counter()
        X, fatal = table(pick, draws=draws, seeds=use + (10 ** 6 if draws == 2048 else 0))
        seconds = time.perf_counter() - start
        model = xfe.linear_baseline(X[:n], y[tr])
        pred = model.predict(X[n:])
        choice = fatal[n:].argmax(1)
        hit, _ = named([claims[i] for i in te], single, fatal[n:][single])
        if draws == 2048:
            reference = (pred, choice, X[n:, 7], fatal[n:])
        has = reference[1][single][fatal[n:][single].max(1) > 0], choice[single][fatal[n:][single].max(1) > 0]
        out["draws"][draws] = dict(accuracy=float((pred == t).mean()), same_class=float((pred == reference[0]).mean()), same_input=float((has[0] == has[1]).mean()), named=float(hit[hit[:, 0] >= 0, 0].mean()),
                                   error_of_largest_probability=float(np.sqrt(np.mean((X[n:, 7] - reference[2]) ** 2))),
                                   loss_of_named=float(np.mean(reference[3][single].max(1) - np.take_along_axis(reference[3][single], choice[single][:, None], 1)[:, 0])), ms_per_claim=1000 * seconds / len(use))
        print(draws, out["draws"][draws], flush=True)
    for name, beta in (("1.3, 3.2 (study)", (1.3, 3.2)), ("exact uniform", (0.0, 0.0)), ("1, 1", (1.0, 1.0)), ("0.5, 0.5", (0.5, 0.5)), ("2.6, 6.4", (2.6, 6.4)), ("3.2, 1.3", (3.2, 1.3))):
        X, fatal = table(pick, Prior(beta=beta), seeds=use)
        hit, tie = named([claims[i] for i in te], single, fatal[n:][single])
        out["density"][name] = dict(accuracy=float((xfe.linear_baseline(X[:n], y[tr]).predict(X[n:]) == t).mean()), named=float(hit[hit[:, 0] >= 0, 0].mean()), ties=tie / len(single))
        print(name, out["density"][name], flush=True)
    rng = np.random.default_rng(3)
    capped = total = legs = 0
    for _ in range(20000):
        _, z, B, _ = draw_structure(rng)
        raw = ((B * np.repeat(MEDIAN_LOADING, 2) * np.exp(SPREAD * rng.standard_normal(B.shape))) ** 2).sum(1)
        capped, total, legs = capped + (raw > MAX_SHARED).any(), total + 1, legs + (raw > MAX_SHARED).mean()
    out["cap"] = dict(claims_with_a_capped_leg=capped / total, capped_legs=legs / total)
    out["one_experiment_only"] = float(np.mean([len(set(c.experiment)) == 1 for c in claims]))
    print(out["cap"], out["one_experiment_only"])
    return out


def deletion(contribution, decide, T, fill, rng):
    """Share of decisions that change when the top, a random or the lowest route is set to its mean, and when only the top ones are kept."""
    base = decide(T)
    order = np.argsort(-contribution, 1)
    rows, everything, f = {}, np.arange(len(T)), T.shape[1]

    def without(columns):
        Z = T.copy()
        for c in columns:
            Z[everything, c] = fill[c]
        return decide(Z) != base

    def interval(v):
        se = 1.96 * np.std(v) / np.sqrt(len(v))
        return [float(np.mean(v)), float(np.mean(v) - se), float(np.mean(v) + se)]
    rows["top"], rows["lowest"] = interval(without([order[:, 0]])), interval(without([order[:, -1]]))
    rows["random"] = interval(np.mean([without([rng.integers(0, f, len(T))]) for _ in range(10)], 0))
    rows["top two"] = interval(without([order[:, 0], order[:, 1]]))
    pairs = [np.argsort(rng.random((len(T), f)), 1) for _ in range(10)]
    rows["random two"] = interval(np.mean([without([p[:, 0], p[:, 1]]) for p in pairs], 0))
    # sufficiency: only the leading half of the routes is kept
    half = f // 2
    rows["only the leading half kept"] = interval(without([order[:, j] for j in range(half, f)]))
    rows["only a random half kept"] = interval(np.mean([without([p[:, j] for j in range(half, f)]) for p in pairs], 0))
    return rows


def fidelity():
    claims, y, tr, va, te = first_set()
    F = featurise(claims)                                                 # the routes of train.py, so that the classifier is the published one
    CF, X, rng = F["counterfactual"], np.hstack([F[g] for g in ("coverage", "motif", "counterfactual")]), np.random.default_rng(11)
    out = {}
    lr = xfe.linear_baseline(CF[tr], y[tr])
    T, W = lr[0].transform(CF[te]), lr[1].coef_
    decision = T @ W.T + lr[1].intercept_
    top = np.argsort(-decision, 1)
    margin = (W[top[:, 0]] - W[top[:, 1]]) * T                            # terms of the margin between the two leading classes
    exact = margin.sum(1) + lr[1].intercept_[top[:, 0]] - lr[1].intercept_[top[:, 1]]
    P = lr.predict_proba(CF[te])
    out["ProvIsh-LR"] = dict(largest_error_of_decomposition=float(np.abs(exact - (np.sort(decision, 1)[:, -1] - np.sort(decision, 1)[:, -2])).max()),
                             **deletion(margin, lambda Z: (Z @ W.T + lr[1].intercept_).argmax(1), T, np.zeros(8), rng))
    soft = lambda Z: np.exp(Z - Z.max(1, keepdims=True)) / np.exp(Z - Z.max(1, keepdims=True)).sum(1, keepdims=True)      # noqa: E731
    first, row = np.argsort(-margin, 1)[:, 0], np.arange(len(T))
    Z = T.copy()
    Z[row, first] = 0
    drop = P[row, top[:, 0]] - soft(Z @ W.T + lr[1].intercept_)[row, top[:, 0]]
    Q = np.mean([(lambda c: P[row, top[:, 0]] - soft(np.where(np.arange(8) == c[:, None], 0, T) @ W.T + lr[1].intercept_)[row, top[:, 0]])(rng.integers(0, 8, len(T))) for _ in range(10)], 0)
    out["ProvIsh-LR"].update(comprehensiveness=float(drop.mean()), comprehensiveness_random=float(Q.mean()), coefficients=W.tolist())
    model = xfe.XFEClassifier().fit(X[tr], y[tr], X[va], y[va])
    S, pred = model.transform(X[te]), model.predict(X[te])
    score = model.weights_ * model.effect_[pred] * (S - model.mean_) / model.sd_
    out["ProvIsh-XFE"] = dict(rule=model.rule_, routes=len(model.selected_), accuracy=float((pred == y[te]).mean()), **deletion(score, model.predict_selected, S, model.mean_, rng))
    stored = np.load(os.path.join(RESULTS, "predictions.npz"))["ProvIsh"]
    out["ProvIsh-XFE"]["agreement_with_stored"] = float((stored == pred).mean())
    print(json.dumps(out, indent=0), flush=True)
    return out


def explanation(y, pred, hit):
    single, called = y == 1, pred == 1
    right = called[single] & (hit == 1)
    return dict(conditional=float(hit[hit >= 0].mean()), recall=float(right.mean()), precision=float(right.sum() / called.sum())), right


def named_study():
    out = {}
    claims, y, tr, va, te = first_set()
    t = y[te]
    P = np.load(os.path.join(RESULTS, "predictions.npz"))
    single = te[t == 1]
    hit, _ = named(claims, single, table([claims[i] for i in single], seeds=single)[1])
    out["first"] = {}
    for model, key in (("ProvIsh-XFE", "ProvIsh"), ("ProvIsh-LR", "LR_counterfactual_routes")):
        a, ra = explanation(t, P[key], hit[:, 0])
        b, rb = explanation(t, P[key], hit[:, 1])
        c, rc = explanation(t, P["LR_coverage_routes"], hit[:, 1])
        out["first"][model] = dict(claims=int(len(single)), with_input=int((hit[:, 0] >= 0).sum()), called=int((P[key] == 1).sum()), right=int(ra.sum()), named=a, covered=b, coverage_model=c,
                                   against_covered=xfe.mcnemar(ra, rb), against_coverage_model=xfe.mcnemar(ra, rc))
    rows = {}
    for k in range(SETS):
        claims, y, tr, va, te = data(k)
        t, D = y[te], np.load(os.path.join(RESULTS, "repeats", f"set_{k}.npz"))
        single = te[t == 1]
        hit, tie = named(claims, single, table([claims[i] for i in single], seeds=single)[1])
        for model, key in (("ProvIsh-XFE", "ProvIsh"), ("ProvIsh-LR", "LR, counterfactual routes")):
            rows.setdefault(model, []).append([explanation(t, D[key], hit[:, 0])[0], explanation(t, D[key], hit[:, 1])[0], explanation(t, D["LR, coverage routes"], hit[:, 1])[0]])
        print(k, rows["ProvIsh-LR"][-1], tie / len(single), flush=True)
    out["ten"] = {}
    for model, r in rows.items():
        for q in ("conditional", "recall", "precision"):
            v = 100 * np.array([[s[q] for s in line] for line in r])
            test = [stats.ttest_1samp(v[:, 0] - v[:, j], 0) for j in (1, 2)]
            out["ten"][f"{model}, {q}"] = dict(named=[float(v[:, 0].mean()), float(v[:, 0].std(ddof=1))], covered=[float(v[:, 1].mean()), float(v[:, 1].std(ddof=1))], coverage_model=[float(v[:, 2].mean()), float(v[:, 2].std(ddof=1))],
                                               **{n: dict(mean=float((v[:, 0] - v[:, j]).mean()), low=float(s.confidence_interval()[0]), high=float(s.confidence_interval()[1]), p=float(s.pvalue)) for n, j, s in (("minus_covered", 1, test[0]), ("minus_coverage_model", 2, test[1]))})
    print(json.dumps(out, indent=0))
    return out


def card():
    """Terms of the margin of ProvIsh-LR for the claim that train.py explains, on the first set."""
    claims, y, tr, va, te = first_set()
    with open(os.path.join(RESULTS, "train.json")) as f:
        i = json.load(f)["runs"][0]["card"]["index"]
    lr = xfe.linear_baseline(featurise([claims[j] for j in tr])["counterfactual"], y[tr])
    with open(os.path.join(RESULTS, "train.json")) as f:
        z = json.load(f)["runs"][0]["card"]["z"]
    where = [i] if np.allclose(claims[i].z, z) else [int(te[i])]          # position in the data set or in the test part
    assert np.allclose(claims[where[0]].z, z)
    x = featurise(claims)["counterfactual"][where]
    t, W = lr[0].transform(x)[0], lr[1].coef_
    decision = W @ t + lr[1].intercept_
    a, b = np.argsort(-decision)[:2]
    terms = (W[a] - W[b]) * t
    out = dict(leading=int(a), second=int(b), margin=float(decision[a] - decision[b]), intercept=float(lr[1].intercept_[a] - lr[1].intercept_[b]), terms=terms.tolist(), values=x[0].tolist(),
               probability=lr.predict_proba(x)[0].tolist())
    print(out)
    return out


if __name__ == "__main__":
    todo = sys.argv[1:] or ["convergence", "fidelity", "named", "card"]
    for name in todo:
        result = dict(convergence=convergence, fidelity=fidelity, named=named_study, card=card)[name]()
        old = json.load(open(PATH)) if os.path.exists(PATH) else {}
        old[name] = result
        with open(PATH, "w") as f:
            json.dump(old, f, indent=1)
