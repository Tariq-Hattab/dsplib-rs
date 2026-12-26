"""
###########################################################################
Writes Riemannian means that have a closed form, by SciPy.

The output is
``crates/dsplib-stats/tests/data/mean_riemann_reference_scipy.json``. The mean of two
matrices ``A`` and ``B`` with the weights ``1 - t`` and ``t`` is
``A^(1/2) (A^(-1/2) B A^(-1/2))^t A^(1/2)``. The mean of matrices with the same
eigenvectors is the exponential of the weighted mean of their logarithms.

    python crates/dsplib-stats/scripts/make_reference_mean_riemann_closed_form.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import numpy as np
import scipy
from scipy.linalg import expm, fractional_matrix_power, logm, sqrtm

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def definite(rng, size):
    factor = rng.standard_normal((size, 2 * size))
    return factor @ factor.T / size


def main():
    rng = np.random.default_rng(20261226)
    cases = []
    for size, weights in [(3, None), (5, [3.0, 1.0]), (1, [0.25, 0.75])]:
        a, b = definite(rng, size), definite(rng, size)
        share = 0.5 if weights is None else weights[1] / sum(weights)
        root = sqrtm(a)
        inverse = np.linalg.inv(root)
        mean = root @ fractional_matrix_power(inverse @ b @ inverse, share) @ root
        cases.append(
            {
                "name": f"two_{size}",
                "matrices": [a.tolist(), b.tolist()],
                "weights": weights,
                "mean": np.real(mean).tolist(),
            }
        )
    vectors, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    values = np.exp(rng.uniform(-3.0, 3.0, (5, 4)))
    matrices = [(vectors * row) @ vectors.T for row in values]
    weights = [1.0, 2.0, 0.5, 4.0, 1.5]
    log = sum(w * logm(m) for w, m in zip(weights, matrices)) / sum(weights)
    cases.append(
        {
            "name": "same_eigenvectors",
            "matrices": [matrix.tolist() for matrix in matrices],
            "weights": weights,
            "mean": np.real(expm(log)).tolist(),
        }
    )
    document = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "cases": cases,
    }
    print(write_reference(__file__, "mean_riemann_reference_scipy.json", document))


if __name__ == "__main__":
    main()
