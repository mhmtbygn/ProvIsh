"""Explainable feature engineering: selection, shallow classifiers, voting and their audit.

The module holds the classification stage that the study scripts share:

* neighbourhood component analysis (NCA) feature weights and cumulative weight-based iterative
  selection (CWINCA),
* tkNN (90 nearest-neighbour configurations) and tSVM (18 support vector configurations),
* iterative majority voting (IMV),
* the audit of the *final* classifier: permutation tests, bootstrap intervals, exact McNemar tests
  and the stability of the selected features over repeated runs.

Every choice is made on the validation set.  The test set is used once, for the reported figures.
"""
from __future__ import annotations

import itertools
import resource
import time
from collections import Counter

import numpy as np
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, matthews_corrcoef
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

METRICS = ("cityblock", "euclidean", "cosine")
SCHEMES = ("equal", "inverse", "squaredinverse")
KERNELS = {
    "linear": lambda g: dict(kernel="linear"),
    "quadratic": lambda g: dict(kernel="poly", degree=2, coef0=1, gamma=g),
    "cubic": lambda g: dict(kernel="poly", degree=3, coef0=1, gamma=g),
    "fine RBF": lambda g: dict(kernel="rbf", gamma=4 * g),
    "medium RBF": lambda g: dict(kernel="rbf", gamma=g),
    "coarse RBF": lambda g: dict(kernel="rbf", gamma=g / 4),
}
BOXES = (0.1, 1, 10)
KNN_NAMES = [f"kNN {m} {s} k={k}" for m in METRICS for s in SCHEMES for k in range(1, 11)]
SVM_NAMES = [f"SVM {name} C={c}" for name in KERNELS for c in BOXES]


# ------------------------------------------------------------------ feature selection
def nca_weights(X, y, rng, steps=250, batch=96, n_ref=700, lr=0.03):
    """Feature-weighting NCA with a weighted city-block distance, maximised with Adam."""
    X = X.astype(np.float32)
    n, f = X.shape
    penalty = 1.0 / n
    w, m, v = np.ones(f), np.zeros(f), np.zeros(f)
    D = np.empty((batch, min(n_ref, n), f), np.float32)
    for t in range(1, steps + 1):
        a = rng.choice(n, batch, replace=False)
        b = rng.choice(n, min(n_ref, n), replace=False)
        reference = X[b]
        for i, row in enumerate(X[a]):
            np.abs(np.subtract(reference, row, out=D[i]), out=D[i])
        d = D @ (w ** 2).astype(np.float32)
        d[a[:, None] == b[None]] = np.inf
        d -= d.min(1, keepdims=True)
        p = np.exp(-d)
        p /= p.sum(1, keepdims=True)
        same = y[a][:, None] == y[b][None]
        hit = (p * same).sum(1)
        coef = hit[:, None] * p - p * same
        grad = 2 * w * (coef.astype(np.float32).ravel() @ D.reshape(-1, f)) / batch - 2 * penalty * w
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        w = w + lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return np.abs(w)


def cwinca(X_tr, y_tr, X_va, y_va, rng, start=0.05, stop=0.999, k=5):
    """Score every prefix of the ranked list between two cumulative weights; keep the best one."""
    w = nca_weights(X_tr, y_tr, rng)
    order = np.argsort(-w)
    cumulative = np.cumsum(w[order]) / w.sum()
    first = int(np.argmax(cumulative >= start)) + 1
    last = int(np.argmax(cumulative >= stop)) + 1
    n_classes = int(y_tr.max()) + 1
    D = np.zeros((len(X_va), len(X_tr)), np.float32)
    curve = []
    for j in range(last):
        add_cityblock(D, X_va[:, order[j]], X_tr[:, order[j]])
        if j + 1 >= first:
            curve.append((j + 1, float((knn_vote(*nearest(D, y_tr, k), k, "equal", n_classes) == y_va).mean())))
    best = curve[int(np.argmax([a for _, a in curve]))][0]
    return order[:best], w, curve


# ------------------------------------------------------------------ base classifiers
def add_cityblock(D, a, b, block=64):
    """Add |a_i - b_j| to D in place, in blocks of rows that fit into the cache."""
    a, b = a.astype(np.float32)[:, None], b.astype(np.float32)[None]
    step = np.empty((block, D.shape[1]), np.float32)
    for i in range(0, len(D), block):
        part = step[:len(D[i:i + block])]
        np.abs(np.subtract(a[i:i + block], b, out=part), out=part)
        D[i:i + block] += part


def distance(A, B, metric):
    """Pairwise distances in single precision."""
    A, B = A.astype(np.float32), B.astype(np.float32)
    if metric == "cityblock":
        D = np.zeros((len(A), len(B)), np.float32)
        for f in range(A.shape[1]):
            add_cityblock(D, A[:, f], B[:, f])
        return D
    if metric == "euclidean":
        return np.sqrt(np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0))
    a = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    b = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return np.maximum(1 - a @ b.T, 0)


def nearest(D, y, k_max=10):
    """Distances and labels of the k_max nearest training rows, in order of distance."""
    index = np.argpartition(D, k_max - 1, axis=1)[:, :k_max]
    dist, lab = np.take_along_axis(D, index, 1), y[index]
    order = np.argsort(dist, 1, kind="stable")
    return np.take_along_axis(dist, order, 1), np.take_along_axis(lab, order, 1)


def knn_vote(dist, lab, k, scheme, n_classes):
    """Weighted vote of the first k neighbours; ties go to the nearest one."""
    dist, lab = dist[:, :k], lab[:, :k]
    if scheme == "equal":
        w = np.ones_like(dist)
    elif scheme == "inverse":
        w = 1 / (dist + 1e-6)
    else:
        w = 1 / (dist ** 2 + 1e-6)
    score = np.stack([(w * (lab == c)).sum(1) for c in range(n_classes)], 1)
    score[np.arange(len(score)), lab[:, 0]] += 1e-9 * score.max(1)
    return score.argmax(1)


def majority(P, n_classes):
    """Majority vote over the rows of P; ties go to the first row, the best single output."""
    count = np.stack([(P == c).sum(0) for c in range(n_classes)], 1).astype(float)
    count[np.arange(P.shape[1]), P[0]] += 0.5
    return count.argmax(1)


class XFEClassifier:
    """CWINCA selection, 108 tuned shallow classifiers and iterative majority voting.

    After ``fit`` the attribute ``members_`` names the configurations that form the final decision,
    and ``predict`` applies exactly that decision to new rows, so that every later test of an
    explanation is a test of the classifier whose accuracy is reported.
    """

    def __init__(self, seed=7):
        self.seed = seed

    def fit(self, X_tr, y_tr, X_va, y_va):
        rng = np.random.default_rng(self.seed)
        self.n_classes_ = int(y_tr.max()) + 1
        active = np.where(X_tr.std(0) > 0)[0]
        low = X_tr[:, active].min(0)
        scale = X_tr[:, active].max(0) - low
        scale[scale <= 0] = 1.0
        A = (X_tr[:, active] - low) / scale
        V = (X_va[:, active] - low) / scale
        chosen, w, self.curve_ = cwinca(A, y_tr, V, y_va, rng)
        self.selected_ = active[chosen]
        self.weights_, self.low_, self.scale_ = w[chosen], low[chosen], scale[chosen]
        self.train_, self.y_train_ = A[:, chosen], y_tr
        self.svm_ = {}
        P = self._outputs(V[:, chosen], KNN_NAMES + SVM_NAMES)
        self.validation_ = (P == y_va).mean(1)
        order = np.argsort(-self.validation_, kind="stable")
        votes = [(h, float((majority(P[order[:h]], self.n_classes_) == y_va).mean())) for h in range(3, 109)]
        depth, best_vote = max(votes, key=lambda t: (t[1], -t[0]))
        names = KNN_NAMES + SVM_NAMES
        if self.validation_[order[0]] >= best_vote:
            self.members_, self.rule_ = [names[order[0]]], f"single: {names[order[0]]}"
        else:
            self.members_, self.rule_ = [names[i] for i in order[:depth]], f"IMV of top {depth}"
        self.validation_accuracy_ = max(best_vote, float(self.validation_[order[0]]))
        self.svm_ = {k: m for k, m in self.svm_.items() if k in self.members_}
        s = A[:, chosen].std(0) + 1e-12
        self.effect_ = np.array([(A[y_tr == c][:, chosen].mean(0) - A[y_tr != c][:, chosen].mean(0)) / s
                                 for c in range(self.n_classes_)])
        self.mean_, self.sd_ = A[:, chosen].mean(0), A[:, chosen].std(0) + 1e-9
        return self

    def _outputs(self, T, names):
        out, cache = [], {}
        g = 1.0 / (self.train_.shape[1] * self.train_.var() + 1e-12)
        for name in names:
            if name.startswith("kNN"):
                _, metric, scheme, k = name.split()
                if metric not in cache:
                    cache[metric] = nearest(distance(T, self.train_, metric), self.y_train_)
                out.append(knn_vote(*cache[metric], int(k[2:]), scheme, self.n_classes_))
            else:
                if name not in self.svm_:
                    kernel, c = name[4:].rsplit(" C=", 1)
                    machine = SVC(C=float(c), cache_size=800, max_iter=200_000, **KERNELS[kernel](g))
                    self.svm_[name] = machine.fit(self.train_, self.y_train_)
                out.append(self.svm_[name].predict(T))
        return np.array(out)

    def transform(self, X):
        """Selected features, scaled as in training."""
        return (X[:, self.selected_] - self.low_) / self.scale_

    def predict_selected(self, T):
        return majority(self._outputs(T, self.members_), self.n_classes_)

    def predict(self, X):
        return self.predict_selected(self.transform(X))


# ------------------------------------------------------------------ audit of the final classifier
def permutation_audit(model, X, y, rng, sizes=(1, 2, 4, 8, 16), n_top=10, n_random=20, rows_used=3000):
    """Loss of accuracy of the final classifier when selected features are permuted over the test rows.

    The m highest-weighted features are compared with m selected features drawn at random.  At most
    ``rows_used`` test rows, drawn at random, are used.
    """
    use = rng.permutation(len(y))[:rows_used]
    T, y = model.transform(X[use]), y[use]
    base = float((model.predict_selected(T) == y).mean())

    def loss(columns):
        Z = T.copy()
        Z[:, columns] = Z[rng.permutation(len(Z))][:, columns]
        return base - float((model.predict_selected(Z) == y).mean())

    rows = []
    for m in sizes:
        if m >= T.shape[1]:
            break
        top = [loss(np.arange(m)) for _ in range(n_top)]
        rand = [loss(rng.choice(T.shape[1], m, replace=False)) for _ in range(n_random)]
        rows.append(dict(m=m, top=float(np.mean(top)), top_sd=float(np.std(top)),
                         random=float(np.mean(rand)), random_sd=float(np.std(rand))))
    return dict(base=base, rows=rows)


def bootstrap(correct, rng, groups=None, draws=1000):
    """Mean of a per-row score with a 95% percentile interval.

    With ``groups`` whole groups (for example collision events) are resampled instead of rows.
    """
    correct = np.asarray(correct, float)
    if groups is None:
        means = np.array([correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(draws)])
    else:
        _, g = np.unique(groups, return_inverse=True)
        total, size = np.bincount(g, correct), np.bincount(g)
        pick = rng.integers(0, len(size), (draws, len(size)))
        means = total[pick].sum(1) / size[pick].sum(1)
    return [float(correct.mean()), *map(float, np.quantile(means, [0.025, 0.975]))]


def mcnemar(a, b):
    """Exact two-sided McNemar test on two vectors of correct decisions, with the paired difference."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if only_a + only_b == 0 else float(binomtest(only_a, only_a + only_b).pvalue)
    return dict(only_a=only_a, only_b=only_b, difference=float(a.mean() - b.mean()), p=p)


def paired_difference(a, b, rng, groups=None, draws=1000):
    """Bootstrap interval of the difference between two accuracies on the same rows."""
    return bootstrap(np.asarray(a, float) - np.asarray(b, float), rng, groups, draws)


def binary_report(pred, y):
    """Sensitivity, specificity, Matthews coefficient and the share of positives called negative."""
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    pos, neg = max(tp + fn, 1), max(tn + fp, 1)
    return dict(accuracy=(tp + tn) / len(y), sensitivity=tp / pos, specificity=tn / neg,
                balanced=(tp / pos + tn / neg) / 2, false_negative_rate=fn / pos,
                missed_among_negative_calls=fn / max(tn + fn, 1), mcc=float(matthews_corrcoef(y, pred)))


def selection_stability(selections):
    """Mean pairwise Jaccard index and the frequency of every selected feature over repeated runs."""
    sets = [set(map(int, s)) for s in selections]
    jaccard = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
    count = Counter(itertools.chain.from_iterable(sets))
    return dict(jaccard=float(np.mean(jaccard)) if jaccard else 1.0, runs=len(sets),
                sizes=[len(s) for s in sets], frequency={int(k): v / len(sets) for k, v in count.most_common()})


def linear_baseline(X_tr, y_tr):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X_tr, y_tr)


def boosted_baseline(X_tr, y_tr, iterations=200):
    return HistGradientBoostingClassifier(max_iter=iterations, early_stopping=False, random_state=0).fit(X_tr, y_tr)


def summary(model, X_te, y_te, rng, groups=None):
    """Everything about a fitted model that is reported."""
    T, pred = model.transform(X_te), model.predict(X_te)
    s = T.std(0) + 1e-12
    effect_te = np.array([(T[y_te == c].mean(0) - T[y_te != c].mean(0)) / s for c in range(model.n_classes_)])
    replication = 1.0 if T.shape[1] < 2 else float(np.corrcoef(model.effect_.ravel(), effect_te.ravel())[0, 1])
    return dict(n_selected=len(model.selected_), selected=model.selected_.tolist(), weights=model.weights_.tolist(),
                rule=model.rule_, validation=model.validation_accuracy_, curve=model.curve_,
                test=bootstrap(pred == y_te, rng, groups), confusion=confusion_matrix(y_te, pred).tolist(),
                effect_train=model.effect_.tolist(), effect_test=effect_te.tolist(),
                effect_replication=replication), pred


class Cost:
    """Wall time of a block and the peak resident memory of the process so far.

    usage: ``with Cost() as c: ...`` and then ``c.seconds`` and ``c.megabytes``
    """

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.seconds = time.perf_counter() - self._start
        self.megabytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
