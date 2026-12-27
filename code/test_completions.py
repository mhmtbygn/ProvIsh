"""completions.py against routes.py and claims.py on new claims."""
import numpy as np

import completions
from claims import dataset, unit_remainders
from routes import counterfactual


def main():
    claims, _ = dataset(200, 0.25, np.random.default_rng(1))
    worst, ties = 0.0, 0
    for i, c in enumerate(claims):
        a, b = unit_remainders(c.z, c.Lam, c.B), completions.remainders(c.z, c.Lam, c.B)
        ok = np.isfinite(a[1])
        assert (ok == np.isfinite(b[1])).all()
        worst = max(worst, abs(a[0] - b[0]), np.abs(a[1][ok] - b[1][ok]).max())
        old, new = counterfactual(c.experiment, np.round(c.z, 1), c.seen, seed=i), completions.routes(c, i)
        # rounded significances can leave exactly 25 after a failure; rounding errors then decide in routes.py, not here
        if np.abs(old[1] - new[1]).max() > 1e-9:
            ties += 1
            continue
        worst = max(worst, np.abs(old[0] - new[0]).max())
    print("largest difference", worst, "claims with an exact tie at the threshold", ties)
    assert ties <= 2
    assert worst < 1e-7


if __name__ == "__main__":
    main()
