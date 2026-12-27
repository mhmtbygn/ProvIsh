"""Partial errors of an input, and estimation of the share of edges that is not reported.

shift      An input that is wrong by delta of its own standard deviations moves leg k by delta * Lam[k, m].  The claim is then
           worth  Z^2(delta) = Z^2 - 2 a delta + b delta^2  with  a = lam' R^-1 z,  b = lam' R^-1 lam , and the
           critical shift is the infimum of the |delta| at which it is below the threshold.
           Checked against direct inversion, then evaluated for single-point and robust claims.  Published claims: real_claims.py.
hidden     The hidden-edge rate is estimated from two independent reports of the same claims (capture and recapture) or from one
           report and the assumed prior of the edge rate, and the estimate replaces the assumed rate in the routes.
Writes results/extensions.json.
"""
import json
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np                                                        # noqa: E402

import xfe                                                                # noqa: E402
from claims import HIDDEN, Claim, critical_shifts, dataset, quadratic, split, unit_remainders, THRESHOLD      # noqa: E402
from routes import featurise                                              # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
RATES = (0.10, 0.25, 0.40, 0.55)
MEAN_USE = 0.29                                                           # mean of the uniform prior (0.03, 0.55) of the edge rate


def shift_study(rng):
    claims, y = dataset(2000, HIDDEN, rng)
    worst = 0.0
    for c in claims[:500]:                                                # closed form against direct inversion
        R = c.Lam @ c.Lam.T + np.diag(1 - (c.Lam ** 2).sum(1))
        full, a, b = quadratic(c.z, c.Lam)
        for m in np.where(c.B.any(0))[0]:
            for d in (-2.0, 0.7, 3.0):
                v = c.z - d * c.Lam[:, m]
                worst = max(worst, abs(v @ np.linalg.solve(R, v) - (full - 2 * a[m] * d + b[m] * d * d)))
    rows = {1: [], 2: []}
    violations = agree = fatal_inputs = with_input = 0
    for c, t in zip(claims, y):
        if t == 0:
            continue
        full, rest = unit_remainders(c.z, c.Lam, c.B)
        shift = critical_shifts(c.z, c.Lam)
        floor = full - np.divide(quadratic(c.z, c.Lam)[1] ** 2, quadratic(c.z, c.Lam)[2], out=np.zeros(12), where=quadratic(c.z, c.Lam)[2] > 0)
        K, users = len(c.z), c.B.sum(0)
        local = (users > 0) & (users < K)
        violations += int((floor[local] < rest[K:][local] - 1e-9).sum())   # a free shift may not cost more than the failure
        rows[t].append(shift[local].min() if local.any() else np.inf)
        if t == 1 and (rest[K:] < THRESHOLD).any():
            with_input += 1
            fatal_inputs += int((rest[K:] < THRESHOLD).sum())
            agree += bool(rest[K:][np.where(local, shift, np.inf).argmin()] < THRESHOLD) and np.isfinite(shift[local].min())
    out = dict(largest_error_of_closed_form=float(worst), violations_of_inequality=violations, claims={})
    for t, name in ((1, "single-point"), (2, "robust")):
        s = np.array(rows[t])
        out["claims"][name] = dict(claims=len(s), median=float(np.median(s)), never=float(np.isinf(s).mean()), within={str(q): float((s <= q).mean()) for q in (1, 2, 3)})
    out["smallest_shift_names_a_fatal_input"] = agree / with_input
    print("shift", out, flush=True)
    return out


def report(claims, rate, rng):
    return [c.B & (rng.random(c.B.shape) > rate) for c in claims]


def two_reports(first, second):
    """Share of edges that a report leaves out, from what the other one mentions: 1 - n11 / n(other)."""
    both = sum((a & b).sum() for a, b in zip(first, second))
    return 1 - both / max(sum(b.sum() for b in second), 1)


def one_report(seen, claims):
    """The same share from one report and the assumed mean edge rate; six types per leg."""
    return float(np.clip(1 - sum(s.sum() for s in seen) / (MEAN_USE * 6 * sum(len(c.z) for c in claims)), 0.0, 0.95))


def hidden_study(rng):
    out = dict(estimates={}, accuracy={})
    base, _ = dataset(2000, 0.0, rng)
    for rate in RATES:
        row = {}
        for size in (1, 10, 50, 200):
            two, one = [], []
            for _ in range(400):
                pick = [base[i] for i in rng.integers(0, len(base), size)]
                a, b = report(pick, rate, rng), report(pick, rate, rng)
                two.append(two_reports(a, b)), one.append(one_report(a, pick))
            row[size] = dict(two=[float(np.mean(two)), float(np.std(two))], one=[float(np.mean(one)), float(np.std(one))])
        out["estimates"][str(rate)] = row
        print("estimate", rate, row, flush=True)
    claims, y = dataset(2300, HIDDEN, rng)                                # model trained at the assumed rate
    tr, va, te = split(y, rng, 1500, 700, 100)
    F = featurise([claims[i] for i in tr])
    model = xfe.linear_baseline(F["counterfactual"], y[tr])
    for rate in RATES:
        new, t = dataset(1000, 0.0, rng)
        first, second = report(new, rate, rng), report(new, rate, rng)
        pilot = rng.permutation(len(new))[:50]                            # 50 claims for which a second report is at hand
        found = {"assumed 25%": HIDDEN, "true rate": rate, "two reports of 50 claims": float(two_reports([first[i] for i in pilot], [second[i] for i in pilot])),
                 "one report and the prior": one_report(first, new)}
        seen = [Claim(c.experiment, c.z, c.B, s, c.Lam) for c, s in zip(new, first)]
        out["accuracy"][str(rate)] = {k: dict(rate=float(v), accuracy=float((model.predict(featurise(seen, max(v, 0.001))["counterfactual"]) == t).mean())) for k, v in found.items()}
        print("accuracy", rate, out["accuracy"][str(rate)], flush=True)
    return out


def main():
    rng = np.random.default_rng(20261297)
    out = dict(shift=shift_study(rng), hidden=hidden_study(rng))
    with open(os.path.join(RESULTS, "extensions.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
