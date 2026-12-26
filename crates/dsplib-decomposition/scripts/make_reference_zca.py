"""
###########################################################################
Writes ZCA whitening matrices, by mpmath with 50 digits.

The output is ``crates/dsplib-decomposition/tests/data/zca_reference_mpmath.json``. The
matrix is the inverse square root of the covariance, from its eigenvalues. Eigenvalues
below 1e-20 of the largest one come from the rounding of rank-deficient data and count
as zero. In float64, the root of a covariance loses half of the digits for channels in
different units.

    python crates/dsplib-decomposition/scripts/make_reference_zca.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import mpmath
import numpy as np

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


EMPTY = mpmath.mpf(10) ** -20


def whitening(data):
    """The mean, the matrix, the output and the rank, as lists of floats."""
    x = mpmath.matrix(data.tolist())
    channels, frames = x.rows, x.cols
    mean = [mpmath.fsum(x[c, :]) / frames for c in range(channels)]
    for c in range(channels):
        for t in range(frames):
            x[c, t] -= mean[c]
    values, vectors = mpmath.eigsy(x * x.T / (frames - 1))
    kept = [k for k in range(channels) if values[k] > max(values) * EMPTY]
    matrix = mpmath.zeros(channels)
    for k in kept:
        matrix += vectors[:, k] * vectors[:, k].T / mpmath.sqrt(values[k])
    return [float(m) for m in mean], floats(matrix), floats(matrix * x), len(kept)


def floats(matrix):
    return [[float(value) for value in row] for row in matrix.tolist()]


def main():
    mpmath.mp.dps = 50
    rng = np.random.default_rng(20261231)
    mixed = (rng.standard_normal((5, 5)) + np.eye(5)) @ rng.standard_normal((5, 80))
    referenced = mixed[:4] - mixed[:4].mean(axis=0)
    constant = mixed[:3].copy()
    constant[1] = 7.0
    inputs = {
        "one_channel": 3.0 * rng.standard_normal((1, 20)) - 4.0,
        "five_channels": mixed + np.arange(5.0)[:, None],
        "units": mixed[:3] * np.array([[1e-3], [1.0], [20.0]]),
        "average_reference": referenced,
        "constant_channel": constant,
        "few_samples": rng.standard_normal((6, 4)),
    }
    cases = []
    for name, data in inputs.items():
        mean, matrix, output, rank = whitening(data)
        cases.append(
            {
                "name": name,
                "samples": data.tolist(),
                "mean": mean,
                "whitening": matrix,
                "rank": rank,
                "output": output,
            }
        )
    document = {
        "mpmath_version": mpmath.__version__,
        "numpy_version": np.__version__,
        "cases": cases,
    }
    print(write_reference(__file__, "zca_reference_mpmath.json", document))


if __name__ == "__main__":
    main()
