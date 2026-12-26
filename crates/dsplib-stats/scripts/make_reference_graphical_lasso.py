"""
###########################################################################
Writes the estimates of scikit-learn's ``graphical_lasso``.

The output is ``crates/dsplib-stats/tests/data/graphical_lasso_reference_sklearn.json``.
Each case has the default tolerances or tight ones. ``few_samples`` has fewer samples
than channels. The last value of ``costs`` is the pair of objective and dual gap.

    python crates/dsplib-stats/scripts/make_reference_graphical_lasso.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import numpy as np
import sklearn
from sklearn.covariance import empirical_covariance, graphical_lasso

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

SETTINGS = {
    "default": {"tol": 1e-4, "enet_tol": 1e-4, "max_iter": 100},
    "tight": {"tol": 1e-10, "enet_tol": 1e-12, "max_iter": 500},
}


def main():
    rng = np.random.default_rng(20261230)
    chain = np.linalg.inv(np.eye(6) + 0.45 * (np.eye(6, k=1) + np.eye(6, k=-1)))
    mixing = rng.standard_normal((12, 12)) + 2 * np.eye(12)
    inputs = {
        "two": (rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 2]], 60), [0.1, 5.0]),
        "chain": (rng.multivariate_normal(np.zeros(6), chain, 300), [0.02, 0.1, 0.4]),
        "dense": (rng.standard_normal((100, 12)) @ mixing.T, [0.05, 0.5, 2.0]),
        "few_samples": (rng.standard_normal((8, 15)), [0.2, 0.5]),
    }
    cases = []
    for name, (data, alphas) in inputs.items():
        covariance = empirical_covariance(data)
        for alpha in alphas:
            for label, settings in SETTINGS.items():
                estimate, precision, costs, iterations = graphical_lasso(
                    covariance,
                    alpha,
                    return_costs=True,
                    return_n_iter=True,
                    **settings,
                )
                cases.append(
                    {
                        "name": f"{name} {alpha} {label}",
                        "input": covariance.tolist(),
                        "alpha": alpha,
                        "tolerance": settings["tol"],
                        "lasso_tolerance": settings["enet_tol"],
                        "max_iterations": settings["max_iter"],
                        "covariance": estimate.tolist(),
                        "precision": precision.tolist(),
                        "iterations": iterations,
                        "dual_gap": float(costs[-1][1]),
                    }
                )
    document = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "cases": cases,
    }
    print(write_reference(__file__, "graphical_lasso_reference_sklearn.json", document))


if __name__ == "__main__":
    main()
