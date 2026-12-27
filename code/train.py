"""ProvIsh on incomplete evidence graphs: main model, baselines, ablation, five repetitions and audits.

Writes results/train.json and results/predictions.npz.  The first seed is the main data set.
"""
import json
import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np                                                        # noqa: E402
from catboost import CatBoostClassifier                                   # noqa: E402
from xgboost import XGBClassifier                                         # noqa: E402

import xfe                                                                # noqa: E402
from claims import CLASSES, HIDDEN, THRESHOLD, dataset, split, unit_remainders   # noqa: E402
from routes import COUNTERFACTUAL, COVERAGE, MOTIF, PAIR, featurise        # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
SEEDS = (20261241, 20261341, 20261441, 20261541, 20261641)
NAMES = COVERAGE + MOTIF + COUNTERFACTUAL
GROUPS = ("coverage", "motif", "counterfactual")
ABLATION = {"coverage": ("coverage",), "motif": ("motif",), "counterfactual": ("counterfactual",), "pair": ("pair",),
            "coverage and motif": ("coverage", "motif"), "coverage and counterfactual": ("coverage", "counterfactual"),
            "all groups and pair": GROUPS + ("pair",)}


def stack(F, groups):
    return np.hstack([F[g] for g in groups])


def concentration_rule(plug):
    """The plug-in theory as a fixed rule on the reported graph."""
    return np.where(plug[:, 2] < 5, 0, np.where(plug[:, 3] < 5, 1, 2))


def shallow_baselines(F, y, tr, te):
    X, cover, plug = stack(F, GROUPS), F["coverage"], F["plug_in"]
    trees = dict(max_depth=5, learning_rate=0.05, subsample=0.8, random_state=0)
    out = {"independent reading": xfe.linear_baseline(plug[tr][:, :2], y[tr]).predict(plug[te][:, :2]),
           "plug-in theory, fixed rule": concentration_rule(plug[te]),
           "LR, plug-in theory": xfe.linear_baseline(plug[tr], y[tr]).predict(plug[te]),
           "LR, coverage routes": xfe.linear_baseline(cover[tr], y[tr]).predict(cover[te]),
           "LR, counterfactual routes": xfe.linear_baseline(F["counterfactual"][tr], y[tr]).predict(F["counterfactual"][te]),
           "LR, all 40 routes": xfe.linear_baseline(X[tr], y[tr]).predict(X[te]),
           "XGBoost, all 40 routes": XGBClassifier(n_estimators=300, colsample_bytree=0.8, n_jobs=1, verbosity=0, **trees).fit(X[tr], y[tr]).predict(X[te]),
           "CatBoost, all 40 routes": CatBoostClassifier(iterations=500, depth=5, learning_rate=0.05, random_seed=0, verbose=0, thread_count=1, allow_writing_files=False)
           .fit(X[tr], y[tr]).predict(X[te]).ravel().astype(int),
           "completed graphs, no training": F["counterfactual"][te][:, 4:7].argmax(1)}
    return out


def named_inputs(claims, F, y, te, pred, rng):
    """Does the input named by the explanation end the claim when it fails?  True single-point claims only."""
    rows = {k: [] for k in ("counterfactual", "covered strength", "sum of z", "most legs", "random input", "strongest leg")}
    named, right_class, legs_only = 0, [], 0
    for i, p in zip(te, pred):
        if y[i] != 1:
            continue
        c = claims[i]
        zr = np.round(c.z, 1)
        full, rest = unit_remainders(c.z, c.Lam, c.B)
        K = len(zr)
        fatal = rest[K:] < THRESHOLD
        legs_only += not fatal.any()
        users = c.seen.sum(0)
        ok = (users > 0) & (users < K)
        if not ok.any():
            continue
        named += 1
        right_class.append(p == 1)

        def first(score):
            return bool(fatal[np.where(ok, score, -np.inf).argmax()])
        strength = c.seen.T.astype(float) @ zr ** 2
        rows["counterfactual"].append(first(F["fatal"][i] + 1e-6 * strength))
        rows["covered strength"].append(first(strength))
        rows["sum of z"].append(first(c.seen.T.astype(float) @ zr))
        rows["most legs"].append(first(users + 1e-3 * strength))
        rows["random input"].append(float(fatal[ok].mean()))
        rows["strongest leg"].append(bool(rest[int(zr.argmax())] < THRESHOLD))
    total, right = int((y[te] == 1).sum()), np.array(right_class)
    best = np.array(rows["counterfactual"], float)
    return dict(claims=total, with_reported_input=named, only_a_leg_is_fatal=legs_only,
                conditional={k: xfe.bootstrap(v, rng) for k, v in rows.items()},
                class_right=float(right.sum() / total),
                given_class={k: float(np.array(v, float)[right].mean()) for k, v in rows.items()},
                end_to_end={k: float((np.array(v, float) * right).sum() / total) for k, v in rows.items()},
                tests={k: xfe.mcnemar(best > 0.5, np.array(v) > 0.5) for k, v in rows.items() if k not in ("counterfactual", "random input")},
                coverage_against_sum=xfe.mcnemar(np.array(rows["covered strength"]), np.array(rows["sum of z"])))


def explained_claim(model, claims, X, fatal, y, te, pred):
    """A single-point claim of 5 or 6 legs with at least six reported and two hidden edges.

    It is the claim at the 90th percentile of the summed contribution among those read correctly.
    """
    T = model.transform(X[te])
    contribution = model.weights_ * model.effect_[1] * (T - model.mean_) / model.sd_
    shape = np.array([len(claims[i].z) in (5, 6) and claims[i].seen.sum() >= 6 and (claims[i].B & ~claims[i].seen).sum() >= 2 for i in te])
    ok = np.where((pred == 1) & (y[te] == 1) & shape)[0]
    i = ok[np.argsort(-contribution[ok].sum(1))[len(ok) // 10]]
    c = claims[te[i]]
    full, rest = unit_remainders(c.z, c.Lam, c.B)
    return dict(experiment=c.experiment.tolist(), z=c.z.tolist(), B=c.B.astype(int).tolist(), seen=c.seen.astype(int).tolist(),
                Z=float(np.sqrt(full)), naive=float(np.sqrt((c.z ** 2).sum())), need=float(full - THRESHOLD),
                loss=[None if not np.isfinite(r) else float(full - r) for r in rest],
                p_fatal=fatal[te[i]].tolist(), contributions=contribution[i].tolist(), values=X[te[i]][model.selected_].tolist(), index=int(te[i]))


def one_run(seed, detailed):
    rng = np.random.default_rng(seed)
    claims, y = dataset(4000, HIDDEN, rng)
    tr, va, te = split(y, rng)
    with xfe.Cost() as cost_features:
        F = featurise(claims)
    X = stack(F, GROUPS)
    with xfe.Cost() as cost:
        model = xfe.XFEClassifier().fit(X[tr], y[tr], X[va], y[va])
    out, pred = xfe.summary(model, X[te], y[te], rng)
    out.update(seed=seed, seconds_per_claim=cost_features.seconds / len(y), training_seconds=cost.seconds, training_megabytes=cost.megabytes)
    P = {"ProvIsh": pred, **shallow_baselines(F, y, tr, te)}
    t = y[te]
    out["models"] = {k: xfe.bootstrap(p == t, rng) for k, p in P.items()}
    out["tests"] = {k: dict(xfe.mcnemar(pred == t, p == t), ci=xfe.paired_difference(pred == t, p == t, rng)) for k, p in P.items() if k != "ProvIsh"}
    out["named"] = named_inputs(claims, F, y, te, pred, rng)
    if detailed:
        out["ablation"] = {}
        for name, groups in ABLATION.items():
            Z = stack(F, groups)
            m = xfe.XFEClassifier().fit(Z[tr], y[tr], Z[va], y[va])
            q = m.predict(Z[te])
            out["ablation"][name] = dict(features=Z.shape[1], selected=len(m.selected_), test=xfe.bootstrap(q == t, rng), test_vs_main=xfe.mcnemar(pred == t, q == t))
            P[f"ablation {name}"] = q
        out["audit"] = xfe.permutation_audit(model, X[te], t, rng)
        out["card"] = explained_claim(model, claims, X, F["fatal"], y, te, pred)
        np.savez_compressed(os.path.join(RESULTS, "predictions.npz"), y=t, **{k.replace(" ", "_").replace(",", ""): v.astype(np.int8) for k, v in P.items()})
    return out


def main():
    os.makedirs(RESULTS, exist_ok=True)
    runs = []
    for k, seed in enumerate(SEEDS):
        r = one_run(seed, detailed=k == 0)
        runs.append(r)
        print(seed, r["rule"], [NAMES[i] for i in r["selected"]], {m: round(v[0], 4) for m, v in r["models"].items()},
              {m: round(v["p"], 5) for m, v in r["tests"].items()}, r["named"]["conditional"], r["named"]["end_to_end"], flush=True)
    stability = xfe.selection_stability([r["selected"] for r in runs])
    stability["names"] = {NAMES[k]: v for k, v in stability["frequency"].items()}
    repeated = {m: dict(mean=float(np.mean([r["models"][m][0] for r in runs])), sd=float(np.std([r["models"][m][0] for r in runs], ddof=1)),
                        values=[r["models"][m][0] for r in runs]) for m in runs[0]["models"]}
    with open(os.path.join(RESULTS, "train.json"), "w") as f:
        json.dump(dict(names=NAMES, pair_names=PAIR, classes=CLASSES, runs=runs, stability=stability, repeated=repeated), f, indent=1)
    print({m: (round(v["mean"], 4), round(v["sd"], 4)) for m, v in repeated.items()}, stability["jaccard"], stability["names"])


if __name__ == "__main__":
    sys.exit(main())
