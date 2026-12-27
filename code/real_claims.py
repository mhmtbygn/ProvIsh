"""Evidence graphs of published Higgs-boson claims, assembled by hand from the cited articles.

Every channel is listed with its expected and its observed local significance, the mass hypothesis to which both belong and
the inputs that the article names as shared.  Loadings are not published, so that every result is given for loadings drawn
around the median values of the study, scaled by 0.5, 1 and 1.5.  Four quantities are kept apart (e expected and x observed
significances of the legs, R null correlation):

expected       sqrt(e' R^-1 e)                          the combined significance of the theory
observed       e' R^-1 x / sqrt(e' R^-1 e)              standard normal under the null hypothesis if x is Gaussian with fixed e and R; for
                                                        channel maxima of a mass scan this is approximate, because the selection of the
                                                        maximum is not accounted for
score          sqrt(x' R^-1 x)                          model-based evidence score; its square is chi-square with K degrees of freedom
                                                        under the null hypothesis, so that it is NOT a significance
published      expected and observed combined significance of the article, which can include more channels
Team distance and critical shift refer to the observed combined significance.  Writes results/real_claims.json.
"""
import itertools
import json
import os

import numpy as np
from scipy.stats import chi2, norm

from claims import SPREAD, cap_loadings

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
LOADING = {"luminosity": 0.15, "theory": 0.20, "calibration": 0.30, "identification": 0.25}   # medians by kind of input
DISCOVERY = 5.0

# legs: observed, expected, mass hypothesis in GeV
CLAIMS = {
    "ATLAS 2012, Higgs boson": dict(
        source="ATLAS Collaboration, Phys. Lett. B 716 (2012) 1; arXiv:1207.7214, Table 7 (7 and 8 TeV) and Section 8", published=(6.0, 4.9, 126.5),
        scope="all channels of Table 6 of the article at 126.5 GeV; the graph holds the three channels of Table 7, each at the mass of its own largest excess",
        legs={"4l": (3.6, 2.7, 125.0), "yy": (4.5, 2.5, 126.5), "lvlv": (2.8, 2.3, 125.0)},
        inputs={"luminosity, ATLAS": ("luminosity", ("4l", "yy", "lvlv")), "QCD scale and PDF": ("theory", ("4l", "yy", "lvlv")),
                "electron and photon identification": ("identification", ("4l", "yy", "lvlv")), "electron and photon energy scale": ("calibration", ("4l", "yy"))}),
    "CMS 2012, Higgs boson": dict(
        source="CMS Collaboration, Phys. Lett. B 716 (2012) 30; arXiv:1207.7235, Table 6 (125.5 GeV); WW from Section 6.1 (125 GeV)", published=(5.0, 5.8, 125.5),
        scope="same channels as the graph",
        legs={"yy": (4.1, 2.8, 125.5), "ZZ": (3.2, 3.8, 125.5), "WW": (1.6, 2.4, 125.0), "tautau+bb": (0.5, 2.4, 125.5)},
        inputs={"luminosity, CMS": ("luminosity", ("yy", "ZZ", "WW", "tautau+bb")), "QCD scale and PDF": ("theory", ("yy", "ZZ", "WW", "tautau+bb"))}),
    "ATLAS 2018, ttH production": dict(
        source="ATLAS Collaboration, Phys. Lett. B 784 (2018) 173; arXiv:1806.00425, Table 3 and Section 4 (13 TeV)", published=(5.8, 4.9, 125.09),
        scope="same channels as the graph",
        legs={"yy": (4.1, 3.7, 125.09), "multilepton": (4.1, 2.8, 125.09), "bb": (1.4, 1.6, 125.09), "4l": (0.0, 1.2, 125.09)},
        inputs={"luminosity, ATLAS": ("luminosity", ("yy", "multilepton", "bb", "4l")), "signal theory": ("theory", ("yy", "multilepton", "bb", "4l")),
                "jet energy scale": ("calibration", ("yy", "multilepton", "bb", "4l")), "electron and photon energy scale": ("calibration", ("yy", "multilepton", "4l"))}),
    "ATLAS 2018, H to bb": dict(
        source="ATLAS Collaboration, Phys. Lett. B 786 (2018) 59; arXiv:1808.08238, Table 12 and text", published=(5.4, 5.5, 125.0),
        scope="same channels as the graph",
        legs={"VBF+ggF": (1.5, 0.9, 125.0), "ttH": (1.9, 1.9, 125.0), "VH": (4.9, 5.1, 125.0)},
        inputs={"H to bb branching fraction": ("theory", ("VBF+ggF", "ttH", "VH"))}),
    "ATLAS 2018, VH production": dict(
        source="ATLAS Collaboration, Phys. Lett. B 786 (2018) 59; arXiv:1808.08238, Table 13", published=(5.3, 4.8, 125.0),
        scope="same channels as the graph",
        legs={"4l": (1.1, 1.1, 125.0), "yy": (1.9, 1.9, 125.0), "bb": (4.9, 4.3, 125.0)}, inputs={}),
}


def joined(a, b, label):
    """The two discovery papers of 2012 read as one claim; theory is common to both experiments."""
    legs = {f"ATLAS {k}": v for k, v in a["legs"].items()} | {f"CMS {k}": v for k, v in b["legs"].items()}
    inputs = {}
    for name, claim in (("ATLAS", a), ("CMS", b)):
        for key, (kind, users) in claim["inputs"].items():
            old = inputs.get(key, (kind, ()))[1]
            inputs[key] = (kind, old + tuple(f"{name} {u}" for u in users))
    return dict(source=label, published=None, scope="no combination was published at the time", legs=legs, inputs=inputs)


BOTH = joined(CLAIMS["ATLAS 2012, Higgs boson"], CLAIMS["CMS 2012, Higgs boson"], "the two discovery articles read as one claim")


class Observed:
    """Combined significances of one claim for one matrix of loadings, for any subset of its legs."""

    def __init__(self, x, e, Lam):
        self.x, self.e, self.Lam = x, e, Lam
        self.R = Lam @ Lam.T + np.diag(1 - (Lam ** 2).sum(1))

    def of(self, legs):
        """Expected significance, observed significance and evidence score of the legs in the boolean mask."""
        if not legs.any():
            return 0.0, 0.0, 0.0
        S = np.linalg.solve(self.R[np.ix_(legs, legs)], np.c_[self.e[legs], self.x[legs]])
        expected = float(np.sqrt(self.e[legs] @ S[:, 0]))
        return expected, float(self.x[legs] @ S[:, 0]) / expected, float(np.sqrt(self.x[legs] @ S[:, 1]))

    def shifts(self):
        """Critical shift of every input: with fixed weights an error delta moves the observed significance linearly."""
        w = np.linalg.solve(self.R, self.e)
        scale = np.sqrt(self.e @ w)
        slope = np.abs(self.Lam.T @ w) / scale
        gap = float(self.x @ w) / scale - DISCOVERY
        return np.divide(gap, slope, out=np.full(len(slope), np.inf), where=slope > 0)


def smallest_failure(model, units, which=1):
    """Number of units whose failure brings the chosen significance below 5, and the critical single units."""
    K = units.shape[1]
    single = np.array([model.of(~u)[which] < DISCOVERY for u in units])
    if single.any():
        return 1, single
    for size in range(2, K + 1):
        for pick in itertools.combinations(range(len(units)), size):
            if model.of(~units[list(pick)].any(0))[which] < DISCOVERY:
                return size, single
    return K, single


def independence_count(x, e):
    model = Observed(x, e, np.zeros((len(x), 1)))
    return smallest_failure(model, np.eye(len(x), dtype=bool))[0] if model.of(np.ones(len(x), bool))[1] >= DISCOVERY else 0


def analyse(claim, rng, draws=2000, lowered=0.0):
    names = list(claim["legs"])
    x, e, mass = np.array([claim["legs"][k] for k in names], float).T
    if lowered:                                                           # channels quoted at another mass than the combination
        x = x - lowered * (mass != claim["published"][2])
    B = np.array([[leg in users for _, users in claim["inputs"].values()] for leg in names], bool).reshape(len(names), -1)
    kinds = [kind for kind, _ in claim["inputs"].values()]
    if B.shape[1] == 0:
        B = np.zeros((len(names), 1), bool)
    median = np.array([LOADING[k] for k in kinds] or [0.0])
    everything = np.ones(len(names), bool)
    free = Observed(x, e, np.zeros((len(names), 1))).of(everything)
    local = [m for m in range(B.shape[1]) if 0 < B[:, m].sum() < len(names)]
    units = np.vstack([np.eye(len(names), dtype=bool), B[:, local].T])
    labels = names + [list(claim["inputs"])[m] for m in local]
    q = lambda v: [float(t) for t in np.percentile(v, [2.5, 50, 97.5])]  # noqa: E731
    out = dict(source=claim["source"], scope=claim["scope"], legs={k: dict(zip(("observed", "expected", "mass"), v)) for k, v in claim["legs"].items()},
               inputs={k: list(v[1]) for k, v in claim["inputs"].items()}, published=claim["published"],
               independent=dict(expected=free[0], observed=free[1], score=free[2]), independence_count=independence_count(x, e),
               common_floor=[k for k, v in claim["inputs"].items() if len(v[1]) == len(names)], scales={})
    for scale in (0.5, 1.0, 1.5):
        S, T, D, worst, fatal = [], [], [], [], np.zeros(len(units))
        shift = []
        for _ in range(draws):
            model = Observed(x, e, cap_loadings(B * scale * median * np.exp(SPREAD * rng.standard_normal(B.shape))))
            s = model.of(everything)
            S.append(s)
            left = [model.of(~u)[1] for u in units]
            worst.append(min(left))
            if s[1] < DISCOVERY:
                T.append(0)
            else:
                size, single = smallest_failure(model, units)
                T.append(size)
                fatal += single
                shift.append(model.shifts())
            D.append(0 if s[0] < DISCOVERY else smallest_failure(model, units, 0)[0])
        S, T, D = np.array(S), np.array(T), np.array(D)
        chi = norm.isf(chi2.sf(S[:, 2] ** 2, len(names)))
        above = max(len(shift), 1)
        out["scales"][str(scale)] = dict(
            expected=q(S[:, 0]), observed=q(S[:, 1]), score=q(S[:, 2]), score_as_chi_square=q(chi), below_threshold=float((T == 0).mean()), T={int(t): float((T == t).mean()) for t in np.unique(T)},
            T_expected={int(t): float((D == t).mean()) for t in np.unique(D)}, fatal={u: float(f / above) for u, f in zip(labels, fatal)}, after_worst_failure=np.round(worst, 4).tolist(),
            shifts={k: q(np.array(shift)[:, m]) for m, k in enumerate(claim["inputs"])} if shift else {})
    return out


def main():
    rng = np.random.default_rng(20261263)
    out = {}
    for name, claim in {**CLAIMS, "ATLAS and CMS 2012 read together": BOTH}.items():
        r = out[name] = analyse(claim, rng)
        print("\n", name, "published", r["published"], "independent", {k: round(v, 2) for k, v in r["independent"].items()}, "count", r["independence_count"])
        for s, v in r["scales"].items():
            print("  ", s, {k: np.round(v[k], 2).tolist() for k in ("expected", "observed", "score", "score_as_chi_square")}, "T", v["T"], "T expected", v["T_expected"], "\n      fatal", v["fatal"], "\n      shifts", {k: np.round(t, 1).tolist() for k, t in v["shifts"].items()})
    # mass hypotheses: the ATLAS channels quoted at 125 GeV, lowered as if their significance at 126.5 GeV were smaller
    atlas = CLAIMS["ATLAS 2012, Higgs boson"]
    out["ATLAS 2012, channels at another mass lowered"] = {}
    for step in (0.25, 0.5, 1.0):
        r = analyse(atlas, rng, lowered=step)["scales"]["1.0"]
        out["ATLAS 2012, channels at another mass lowered"][str(step)] = {k: r[k] for k in ("observed", "below_threshold", "T")}
        print("lowered", step, r["observed"], r["T"])
    with open(os.path.join(RESULTS, "real_claims.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
