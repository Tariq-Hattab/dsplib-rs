"""
###########################################################################
Writes affine-invariant distances, geodesics and tangent vectors, by SciPy.

The output is ``crates/dsplib-stats/tests/data/riemannian_reference_scipy.json``. The
distance uses the generalized eigenvalues of ``eigvalsh(b, a)``. The geodesic uses
``sqrtm`` and ``fractional_matrix_power``, and the tangent vectors ``sqrtm`` and
``logm``. The tangent vector holds the upper triangle row by row, with ``sqrt(2)`` off
the diagonal, as in pyRiemann. ``units`` has channels in different units.

    python crates/dsplib-stats/scripts/make_reference_riemannian.py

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
from scipy.linalg import eigvalsh, fractional_matrix_power, logm, sqrtm

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

POSITIONS = [-0.5, 0.0, 0.3, 0.5, 1.0, 2.0]


def definite(rng, size):
    factor = rng.standard_normal((size, 3 * size))
    return factor @ factor.T / size


def tangent(matrix, reference):
    inverse = np.linalg.inv(sqrtm(reference))
    log = np.real(logm(inverse @ matrix @ inverse))
    rows, columns = np.triu_indices(len(matrix))
    return log[rows, columns] * np.where(rows == columns, 1.0, np.sqrt(2))


def main():
    rng = np.random.default_rng(20261228)
    cases = []
    for name, size in [("one", 1), ("two", 2), ("units", 4), ("eight", 8)]:
        scale = np.array([1.0, 10.0, 0.1, 3.0]) if name == "units" else np.ones(size)
        a, b = (definite(rng, size) * np.outer(scale, scale) for _ in range(2))
        root = np.real(sqrtm(a))
        inverse = np.linalg.inv(root)
        path = [
            root @ fractional_matrix_power(inverse @ b @ inverse, alpha) @ root
            for alpha in POSITIONS
        ]
        cases.append(
            {
                "name": name,
                "a": a.tolist(),
                "b": b.tolist(),
                "distance": float(np.sqrt(np.sum(np.log(eigvalsh(b, a)) ** 2))),
                "path": [np.real(matrix).tolist() for matrix in path],
                "tangent": tangent(b, a).tolist(),
            }
        )
    document = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "positions": POSITIONS,
        "cases": cases,
    }
    print(write_reference(__file__, "riemannian_reference_scipy.json", document))


if __name__ == "__main__":
    main()
