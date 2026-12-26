"""
###########################################################################
Writes precision matrices and partial correlations, by NumPy.

The output is ``crates/dsplib-stats/tests/data/precision_matrix_reference_numpy.json``.
The precision is ``numpy.linalg.inv`` of the covariance. The partial correlation is the
correlation of the residuals of two channels, after ``numpy.linalg.lstsq`` removes the
other channels from both.

    python crates/dsplib-stats/scripts/make_reference_precision_matrix.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import numpy as np

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def partial_correlation(data):
    size = len(data)
    data = data - data.mean(axis=1, keepdims=True)
    result = np.eye(size)
    for i in range(size):
        for j in range(i):
            others = np.delete(data, [i, j], axis=0).T
            pair = data[[i, j]].T
            if size > 2:
                pair = pair - others @ np.linalg.lstsq(others, pair, rcond=None)[0]
            x, y = pair.T
            result[i, j] = result[j, i] = x @ y / np.sqrt((x @ x) * (y @ y))
    return result


def main():
    rng = np.random.default_rng(20261229)
    cases = []
    for name, size in [("one", 1), ("two", 2), ("units", 4), ("eight", 8)]:
        mixing = rng.standard_normal((size, size)) + np.eye(size)
        data = mixing @ rng.standard_normal((size, 200))
        if name == "units":
            data *= np.array([1e-6, 1.0, 1e3, 5.0])[:, None]
        covariance = np.atleast_2d(np.cov(data))
        cases.append(
            {
                "name": name,
                "covariance": covariance.tolist(),
                "precision": np.linalg.inv(covariance).tolist(),
                "partial_correlation": partial_correlation(data).tolist(),
            }
        )
    document = {"numpy_version": np.__version__, "cases": cases}
    print(write_reference(__file__, "precision_matrix_reference_numpy.json", document))


if __name__ == "__main__":
    main()
