"""Theory studies of independent confirmation.  Writes results/theory.json.

ceiling        effective legs, five-sigma legs, one shared input with unequal legs
confirmation   chance confirmation of correlated legs and the composite correlation
structures     team distance against membership and loading scale in random structures
counterexample one membership matrix, two loadings, two team distances; the sufficient condition
toy            a two-experiment discovery
scaling        run time and quality of the team-distance estimates up to 500 legs and 100 inputs
"""
import itertools
import json
import math
import os
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np                                                        # noqa: E402
from scipy import integrate, stats                                        # noqa: E402

from claims import cap_loadings, z2                                       # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
Z_CLAIM = 25.0


# ------------------------------------------------------------------ closed forms
def joint_tail(z0, rho):
    """P(X1 > z0, X2 > z0) of a standard bivariate normal distribution."""
    if rho == 0:
        return stats.norm.sf(z0) ** 2
    s = math.sqrt(1 - rho ** 2)
    return integrate.quad(lambda x: stats.norm.pdf(x) * stats.norm.cdf((rho * x - z0) / s), z0, np.inf, epsabs=0, epsrel=1e-11, limit=400)[0]


def one_input_z2(z, lam):
    a, b, c = z ** 2 / (1 - lam ** 2), z * lam / (1 - lam ** 2), lam ** 2 / (1 - lam ** 2)
    return a.sum() - b.sum() ** 2 / (1 + c.sum())


def profile_z2(z, Lam):
    """Z^2 as the minimum over the shared shifts c of sum (z - Lam c)^2 / D + |c|^2, and the minimiser."""
    d = 1 - (Lam ** 2).sum(1)
    c = np.linalg.solve(np.eye(Lam.shape[1]) + (Lam.T / d) @ Lam, (Lam.T / d) @ z)
    return float(((z - Lam @ c) ** 2 / d).sum() + c @ c), c


def ceiling():
    rng = np.random.default_rng(20261226)
    legs, draws, z = (1, 2, 3, 5, 8, 12, 20, 30, 50), 200_000, 2.0
    rows = []
    for rho in (0.0, 0.05, 0.1, 0.2, 0.4):
        for K in legs:
            R = (1 - rho) * np.eye(K) + rho
            mean = np.full(K, z)
            w = np.linalg.solve(R, mean)
            T = (mean + rng.standard_normal((draws, K)) @ np.linalg.cholesky(R).T) @ w / np.sqrt(w @ R @ w)
            rows.append(dict(rho=rho, K=K, closed=math.sqrt(K * z ** 2 / (1 + (K - 1) * rho)), mean=float(T.mean()), sd=float(T.std(ddof=1)), n_eff=float(mean @ w) / z ** 2))
    needed = {str(r): (math.ceil(25 * (1 - r) / (z ** 2 - 25 * r)) if z ** 2 > 25 * r else None) for r in (0.0, 0.05, 0.1, 0.12, 0.15, 0.16)}
    inversion = profile = 0.0
    for _ in range(1000):
        lam, s = rng.uniform(0.1, 0.6, 12), rng.uniform(1.5, 3.0, 12)
        direct = s @ np.linalg.solve(np.outer(lam, lam) + np.diag(1 - lam ** 2), s)
        inversion = max(inversion, abs(one_input_z2(s, lam) - direct))
        profile = max(profile, abs(profile_z2(s, lam[:, None])[0] - direct))
    # unequal legs: the ceiling exists only when the strengths are proportional to the loadings
    r2 = np.random.default_rng(20261260)
    growth = []
    lam_all, noise = r2.uniform(0.2, 0.6, 10_000), r2.uniform(0.7, 1.3, 10_000)
    for K in (10, 30, 100, 300, 1000, 3000, 10_000):
        lam = lam_all[:K]
        growth.append(dict(K=K, identical=math.sqrt(one_input_z2(np.full(K, 2.0), np.full(K, 0.4))), proportional=math.sqrt(one_input_z2(5 * lam, lam)),
                           unequal=math.sqrt(one_input_z2(5 * lam * noise[:K], lam))))
    out = dict(rows=rows, legs_for_five_sigma=needed, largest_difference=max(abs(r["mean"] - r["closed"]) for r in rows), sd=[min(r["sd"] for r in rows), max(r["sd"] for r in rows)],
               inversion=inversion, profile=profile, growth=growth)
    print({k: v for k, v in out.items() if k != "rows"}, flush=True)
    return out


def confirmation():
    rng = np.random.default_rng(20261226)
    grid = np.round(np.linspace(0, 0.8, 81), 4)
    curves = {}
    for z0 in (2.0, 3.0, 4.0):
        single = stats.norm.sf(z0)
        both = np.array([joint_tail(z0, r) for r in grid])
        curves[str(z0)] = dict(rho=grid.tolist(), conditional=(both / single).tolist(), factor=(both / single ** 2).tolist(), single=float(single))
    checks = []
    for z0 in (2.0, 2.5):
        for rho in (0.0, 0.1, 0.2, 0.3, 0.5):
            total, hits, chunk = 20_000_000, 0, 2_000_000
            for _ in range(total // chunk):
                a = rng.standard_normal(chunk)
                b = rho * a + math.sqrt(1 - rho ** 2) * rng.standard_normal(chunk)
                hits += int(np.count_nonzero((a > z0) & (b > z0)))
            p = hits / total
            se = math.sqrt(p * (1 - p) / total)
            exact = joint_tail(z0, rho)
            checks.append(dict(z0=z0, rho=rho, simulated=p, se=se, exact=exact, z=(p - exact) / se))
    composite, n = [], 400_000
    for mu1, mu2 in ((400, 400), (400, 900)):
        for share in (0.0, 0.2, 0.4):
            common = share * min(mu1, mu2)
            for sigma in (0.025, 0.05, 0.10):
                for rho in (0.0, 0.5, 1.0):
                    n12 = rng.poisson(common, n) if common else np.zeros(n)
                    n1, n2 = n12 + rng.poisson(mu1 - common, n), n12 + rng.poisson(mu2 - common, n)
                    d1 = rng.standard_normal(n)
                    d2 = rho * d1 + math.sqrt(1 - rho ** 2) * rng.standard_normal(n)
                    s1, s2 = math.sqrt(mu1 + (sigma * mu1) ** 2), math.sqrt(mu2 + (sigma * mu2) ** 2)
                    simulated = float(np.corrcoef((n1 - mu1 * (1 + sigma * d1)) / s1, (n2 - mu2 * (1 + sigma * d2)) / s2)[0, 1])
                    f1, f2 = mu1 / s1 ** 2, mu2 / s2 ** 2
                    predicted = math.sqrt(f1 * f2) * common / math.sqrt(mu1 * mu2) + math.sqrt((1 - f1) * (1 - f2)) * rho
                    composite.append(dict(mu1=mu1, mu2=mu2, shared=common, sigma=sigma, rho=rho, simulated=simulated, predicted=predicted))
    out = dict(curves=curves, checks=checks, composite=composite, largest_composite=max(abs(c["simulated"] - c["predicted"]) for c in composite),
               z_range=[min(c["z"] for c in checks), max(c["z"] for c in checks)])
    print(out["z_range"], out["largest_composite"], flush=True)
    return out


# ------------------------------------------------------------------ team distance
def subset_table(z, Lam):
    """Z^2 of every subset of the legs, indexed by the bit mask of the subset."""
    K = len(z)
    out = np.zeros(1 << K)
    for mask in range(1, 1 << K):
        out[mask] = z2(z, Lam, np.array([mask >> k & 1 for k in range(K)], bool))
    return out


def unit_masks(B):
    """Bit masks of the legs lost with every unit; inputs of all legs are a common-mode floor and left out."""
    K = len(B)
    inputs = [sum(1 << k for k in range(K) if B[k, m]) for m in range(B.shape[1])]
    return [1 << k for k in range(K)] + [c for c in inputs if c not in (0, (1 << K) - 1)]


def team_distance(table, units):
    full = len(table) - 1
    for size in range(1, len(units) + 1):
        for pick in itertools.combinations(range(len(units)), size):
            lost = 0
            for u in pick:
                lost |= units[u]
            if table[full & ~lost] < Z_CLAIM:
                return size, pick
    return None, None


def greedy_distance(table, units):
    alive, used = len(table) - 1, 0
    while table[alive] >= Z_CLAIM:
        alive &= ~min(units, key=lambda c: table[alive & ~c])
        used += 1
    return used


def loss_bound(table, units):
    full = len(table) - 1
    return math.ceil((table[full] - Z_CLAIM) / max(table[full] - table[full & ~c] for c in units))


def independence_count(z):
    rest, used = np.sort(z ** 2)[::-1], 0
    while rest[used:].sum() >= Z_CLAIM:
        used += 1
    return used


def membership_distance(z, units):
    """Team distance of the same membership matrix when nothing is shared (R = I), and its two margins."""
    w, K = z ** 2, len(z)
    left = lambda pick: w[[k for k in range(K) if not any(units[u] >> k & 1 for u in pick)]].sum()    # noqa: E731
    kept = w.sum()
    for size in range(1, len(units) + 1):
        smallest = min(left(p) for p in itertools.combinations(range(len(units)), size))
        if smallest < Z_CLAIM:
            return size, kept, smallest
        kept = smallest
    return None, kept, 0.0


def structures():
    """Random structures of 8 legs and 4 inputs; every structure is also evaluated at other loading scales."""
    rng = np.random.default_rng(20261227)
    K, M, rows, paired = 8, 4, [], []
    for p in (0.0, 0.25, 0.5, 0.75):
        for s in (0.1, 0.3, 0.5):
            accepted = 0
            while accepted < 300:
                B = rng.random((K, M)) < p
                unit = rng.uniform(0.5 * s, s, (K, M))
                Lam = cap_loadings(B * unit)
                z = rng.uniform(1.5, 3.5, K)
                full = z2(z, Lam, np.ones(K, bool))
                if full < Z_CLAIM:
                    continue
                accepted += 1
                table, units = subset_table(z, Lam), unit_masks(B)
                R = Lam @ Lam.T
                off = R[~np.eye(K, dtype=bool)]
                T = team_distance(table, units)[0]
                T0, kept, gone = membership_distance(z, units)
                eps = float(np.abs(np.linalg.eigvalsh(R - np.diag(np.diag(R)))).max())
                sure = eps < 1 and kept >= Z_CLAIM * (1 + eps) and gone < Z_CLAIM * (1 - eps)
                rows.append(dict(p=p, s=s, T=T, T_legs=team_distance(table, units[:K])[0], T_independent=independence_count(z), T_membership=T0, guaranteed=bool(sure),
                                 greedy=greedy_distance(table, units), bound=loss_bound(table, units), bound_legs=loss_bound(table, units[:K]),
                                 n_eff=float(full / np.mean(z ** 2)), correlation=float(off.mean())))
                if p > 0 and accepted <= 100:                    # same legs and membership, loadings rescaled
                    other = {}
                    for scale in (0.1, 0.2, 0.3, 0.4, 0.5):
                        L2 = cap_loadings(B * unit / s * scale)
                        t2 = subset_table(z, L2)
                        other[str(scale)] = team_distance(t2, units)[0] if t2[-1] >= Z_CLAIM else 0
                    paired.append(dict(p=p, T0=T0, T=other))
            print(p, s, np.mean([r["T"] for r in rows[-300:]]), flush=True)
    cells = {}
    for p in (0.0, 0.25, 0.5, 0.75):
        for s in (0.1, 0.3, 0.5):
            c = [r for r in rows if r["p"] == p and r["s"] == s]
            f = lambda k: float(np.mean([r[k] for r in c]))                                    # noqa: E731
            cells[f"{p}_{s}"] = dict(p=p, s=s, correlation=f("correlation"), n_eff=f("n_eff"), T=f("T"), T_legs=f("T_legs"), T_independent=f("T_independent"), T_membership=f("T_membership"),
                                     T_is_1=float(np.mean([r["T"] == 1 for r in c])), same_as_membership=float(np.mean([r["T"] == r["T_membership"] for r in c])), guaranteed=f("guaranteed"),
                                     sd=float(np.std([r["T"] for r in c], ddof=1)), overstated=float(np.mean([r["T_independent"] > r["T"] for r in c])),
                                     bound_legs_wrong=float(np.mean([r["bound_legs"] > r["T_legs"] for r in c])), bound_wrong=float(np.mean([r["bound"] > r["T"] for r in c])),
                                     greedy_wrong=float(np.mean([r["greedy"] > r["T"] for r in c])))
    shared = [r for r in rows if r["p"] > 0]
    T, P, S = (np.array([r[k] for r in shared], float) for k in ("T", "p", "s"))
    between = lambda g: sum(((T[g == v].mean() - T.mean()) ** 2) * (g == v).sum() for v in np.unique(g)) / ((T - T.mean()) ** 2).sum()    # noqa: E731
    alive = [d for d in paired if all(v > 0 for v in d["T"].values())]
    out = dict(cells=cells, variance_membership=float(between(P)), variance_scale=float(between(S)), guaranteed_ok=bool(all(r["T"] == r["T_membership"] for r in rows if r["guaranteed"])),
               paired=dict(structures=len(paired), survive=len(alive), changed=float(np.mean([len(set(d["T"].values())) > 1 for d in alive])),
                           by_p={str(p): float(np.mean([len(set(d["T"].values())) > 1 for d in alive if d["p"] == p])) for p in (0.25, 0.5, 0.75)},
                           lost=float(1 - len(alive) / len(paired)),
                           direction=dict(down=float(np.mean([d["T"]["0.5"] < d["T"]["0.1"] for d in alive])), up=float(np.mean([d["T"]["0.5"] > d["T"]["0.1"] for d in alive])))))
    print({k: v for k, v in out.items() if k != "cells"}, flush=True)
    return out


def counterexample():
    """Six legs of 3 sigma, two inputs with three legs each: membership fixed, loading varied."""
    z = np.full(6, 3.0)
    B = np.zeros((6, 2), bool)
    B[:3, 0] = B[3:, 1] = True
    units, rows = unit_masks(B), []
    T0, kept, gone = membership_distance(z, units)
    for lam in np.round(np.linspace(0, 0.7, 71), 3):
        table = subset_table(z, B * lam)
        eps = 2 * lam ** 2
        rows.append(dict(loading=float(lam), Z2=float(table[-1]), after=float(table[0b000111]), T=team_distance(table, units)[0] if table[-1] >= Z_CLAIM else 0,
                         guaranteed=bool(eps < 1 and kept >= Z_CLAIM * (1 + eps) and gone < Z_CLAIM * (1 - eps))))
    pick = {str(r["loading"]): r for r in rows if r["loading"] in (0.1, 0.3)}
    out = dict(rows=rows, cases=pick, T_membership=T0, switch=float(math.sqrt((27 / 25 - 1) / 2)), guarantee_until=float(max(r["loading"] for r in rows if r["guaranteed"])))
    print(out["cases"], out["switch"], out["guarantee_until"], flush=True)
    return out


def toy():
    names = ["A1", "A2", "A3", "B1", "B2", "B3"]
    z = np.array([3.6, 3.0, 2.4, 3.4, 2.8, 2.2])
    source = {"luminosity A": {0: .2, 1: .2, 2: .2}, "luminosity B": {3: .2, 4: .2, 5: .2}, "generator tune": {0: .2, 1: .2, 3: .2}, "events A1-A2": {0: .35, 1: .35},
              "events B1-B2": {3: .35, 4: .35}, "common luminosity": {k: .1 for k in range(6)}, "theory": {k: .2 for k in range(6)}}
    Lam = np.zeros((6, len(source)))
    for j, use in enumerate(source.values()):
        for k, v in use.items():
            Lam[k, j] = v
    B = Lam > 0
    R = Lam @ Lam.T + np.diag(1 - (Lam ** 2).sum(1))
    table, full = subset_table(z, Lam), 63
    inputs = [(s, sum(1 << k for k in range(6) if B[k, j])) for j, s in enumerate(source)]
    floor = [s for s, c in inputs if c == full]
    inputs = [(s, c) for s, c in inputs if c != full]
    units = [1 << k for k in range(6)] + [c for _, c in inputs]
    labels = names + [s for s, _ in inputs]
    T, _ = team_distance(table, units)
    T_legs, legs = team_distance(table, units[:6])
    fatal = [labels[u] for u in range(len(units)) if table[full & ~units[u]] < Z_CLAIM]
    risk = {r: float(np.mean([table[full & ~sum(1 << k for k in c)] < Z_CLAIM for c in itertools.combinations(range(6), r)])) for r in (1, 2, 3)}

    def weights(i):
        w = np.linalg.solve(R[np.ix_(i, i)], z[i])
        return w / math.sqrt(w @ R[np.ix_(i, i)] @ w)
    a, b = [0, 1, 2], [3, 4, 5]
    rho = float(weights(a) @ R[np.ix_(a, b)] @ weights(b))
    off = R[~np.eye(6, dtype=bool)]
    out = dict(names=names, z=z.tolist(), inputs=list(source), floor=floor, R=R.tolist(), naive=float(np.sqrt((z ** 2).sum())), Z=math.sqrt(table[full]), n_eff=float(table[full] / np.mean(z ** 2)),
               correlation=[float(off.mean()), float(off.min()), float(off.max())], T=T, T_legs=T_legs, legs=[labels[u] for u in legs], fatal=fatal, T_independent=independence_count(z), risk=risk,
               within=[math.sqrt(table[7]), math.sqrt(table[56])], rho=rho, confirm={str(v): [joint_tail(v, rho) / stats.norm.sf(v), float(stats.norm.sf(v))] for v in (3.0, 4.0)},
               losses={labels[u]: float(table[full] - table[full & ~units[u]]) for u in range(len(units))}, need=float(table[full] - Z_CLAIM))
    print({k: v for k, v in out.items() if k != "R"}, flush=True)
    return out


# ------------------------------------------------------------------ large structures


def large_z2(z, Lam, d, alive):
    w = Lam[alive] / d[alive, None]
    b = w.T @ z[alive]
    return float((z[alive] ** 2 / d[alive]).sum() - b @ np.linalg.solve(np.eye(Lam.shape[1]) + w.T @ Lam[alive], b))


def all_removals(z, Lam, d, B, alive):
    """Z^2 after the failure of every unit, legs by a rank-one update and inputs by a new solve."""
    w = Lam[alive] / d[alive, None]
    inv = np.linalg.inv(np.eye(Lam.shape[1]) + w.T @ Lam[alive])
    b = w.T @ z[alive]
    total = (z[alive] ** 2 / d[alive]).sum()
    out = np.full(len(z) + Lam.shape[1], np.inf)
    legs = np.where(alive)[0]
    u = Lam[legs]
    h = u @ inv                                                  # leave-one-out form of the profile likelihood
    leverage = (h * u).sum(1) / d[legs]
    residual = z[legs] - h @ b
    out[legs] = total - b @ inv @ b - residual ** 2 / d[legs] / (1 - leverage)
    for m in range(Lam.shape[1]):
        left = alive & ~B[:, m]
        if left.sum() < alive.sum():
            out[len(z) + m] = large_z2(z, Lam, d, left)
    return out


def greedy_large(z, Lam, B):
    d, alive, used = 1 - (Lam ** 2).sum(1), np.ones(len(z), bool), []
    while large_z2(z, Lam, d, alive) >= Z_CLAIM:
        u = int(all_removals(z, Lam, d, B, alive).argmin())
        used.append(u)
        if u < len(z):
            alive[u] = False
        else:
            alive &= ~B[:, u - len(z)]
    return used


def exact_large(z, Lam, B, upper, limit):
    """Smallest failing set by enumeration in order of size below ``upper``; None when the time limit is hit.

    The last unit of every set is found by the fast one-step scan, so that sets of size t need C(U, t - 1) scans.
    """
    d, K, start = 1 - (Lam ** 2).sum(1), len(z), time.perf_counter()
    lose = [np.arange(K) == k for k in range(K)] + [B[:, m] for m in range(B.shape[1])]
    for size in range(1, upper):
        for pick in itertools.combinations(range(len(lose)), size - 1):
            if time.perf_counter() - start > limit:
                return None, size - 1
            alive = np.ones(K, bool)
            for u in pick:
                alive &= ~lose[u]
            if not alive.any() or large_z2(z, Lam, d, alive) < Z_CLAIM or all_removals(z, Lam, d, B, alive).min() < Z_CLAIM:
                return size, size
    return upper, upper


def scaling(limit=60.0, repeats=10):
    rng, rows = np.random.default_rng(20261261), []
    for K, M in ((10, 5), (25, 10), (50, 20), (100, 50), (500, 100)):
        greedy_time, exact_time, gap, sizes, solved, checked, one = [], [], [], [], 0, [], []
        for _ in range(repeats if K < 500 else 3):
            B = rng.random((K, M)) < 3 / M                       # three inputs per leg on average
            Lam = cap_loadings(B * rng.uniform(0.1, 0.4, (K, M)))
            z = rng.uniform(1.5, 3.5, K)
            d = 1 - (Lam ** 2).sum(1)
            z *= 7.0 / math.sqrt(large_z2(z, Lam, d, np.ones(K, bool)))    # every claim stands at seven sigma
            t = time.perf_counter()
            all_removals(z, Lam, d, B, np.ones(K, bool))
            one.append(time.perf_counter() - t)
            t = time.perf_counter()
            used = greedy_large(z, Lam, B)
            greedy_time.append(time.perf_counter() - t)
            sizes.append(len(used))
            t = time.perf_counter()
            best, proved = exact_large(z, Lam, B, len(used), limit)
            exact_time.append(time.perf_counter() - t)
            checked.append(proved)
            if best is not None:
                solved += 1
                gap.append(len(used) - best)
        rows.append(dict(K=K, M=M, structures=len(sizes), scan_seconds=float(np.median(one)), greedy_seconds=float(np.median(greedy_time)), greedy_T=float(np.mean(sizes)), exact_seconds=float(np.median(exact_time)), solved=solved,
                         greedy_excess=float(np.mean(gap)) if gap else None, greedy_exact_share=float(np.mean([g == 0 for g in gap])) if gap else None, sizes_excluded=float(np.mean(checked)),
                         table_megabytes=8 * (K * M + M * M + K) / 1e6))
        print(rows[-1], flush=True)
    return dict(rows=rows, time_limit=limit)


STUDIES = dict(ceiling=ceiling, confirmation=confirmation, structures=structures, counterexample=counterexample, toy=toy, scaling=scaling)


def main(parts):
    path = os.path.join(RESULTS, "theory.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    for part in parts or STUDIES:
        out[part] = STUDIES[part]()
        with open(path, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
