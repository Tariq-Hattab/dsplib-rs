"""
###########################################################################
Writes Spearman and Pearson correlations of the rows of float32 matrices.

The output is
``crates/dsplib-stats/tests/data/rank_correlation_reference_scipy.json``. SciPy's
``stats.spearmanr`` and NumPy's ``corrcoef`` compute the full matrices in
float64. The cases are:

- ``even`` and ``odd``: correlated series, heavy ties and zeros of both signs
- ``two_frames``: rows that only rise or fall
- ``monotone``: increasing and decreasing functions of one series
- ``extremes``: the largest and the smallest float32 values

    python crates/dsplib-stats/scripts/make_reference_rank_correlation.py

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
from scipy.stats import spearmanr

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

ROWS = 6
FACTORS = 3


def mixed(rng, frames):
    """Continuous rows, rows with three levels and rows that are mostly zero."""
    factors = rng.normal(0.0, 1.0, (FACTORS, frames))

    def series():
        noise = rng.normal(0.0, 0.5, (ROWS, frames))
        return rng.normal(0.0, 1.0, (ROWS, FACTORS)) @ factors + noise

    levels = np.clip(np.rint(series()), -1.0, 1.0)
    sparse = np.maximum(series() - 0.5, 0.0)
    zeros = sparse == 0.0
    sparse[zeros] = np.copysign(0.0, rng.normal(0.0, 1.0, zeros.sum()))
    return np.vstack([series(), levels, sparse])


def monotone(rng):
    x = rng.normal(0.0, 1.5, 32)
    return np.vstack([x, np.exp(x), x**3, -np.exp(x)])


def extremes():
    top = np.finfo(np.float32).max
    tiny = np.finfo(np.float32).smallest_subnormal
    return np.array(
        [
            [top, -top, top, top, -top, 0.0],
            [top, top, top, top, top, -top],
            [tiny, 0.0, -0.0, tiny, 0.0, 0.0],
            [-tiny, tiny, 3 * tiny, 0.0, -0.0, 2 * tiny],
            [1.0, 1.0, np.nextafter(np.float32(1.0), np.float32(2.0)), 1.0, 1.0, 1.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ]
    )


def case(matrix):
    values = matrix.astype(np.float32)
    x = values.astype(np.float64)
    return {
        "frames": values.shape[1],
        "values": values.ravel().tolist(),
        "pearson": np.corrcoef(x).ravel().tolist(),
        "spearman": spearmanr(x, axis=1).statistic.ravel().tolist(),
    }


def main():
    rng = np.random.default_rng(20261224)
    two = np.array([[0.25, 1.5], [3.0, -2.0], [-0.0, 7.0], [1e-3, 1e-4]])
    out = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "cases": {
            "even": case(mixed(rng, 40)),
            "odd": case(mixed(rng, 41)),
            "two_frames": case(two),
            "monotone": case(monotone(rng)),
            "extremes": case(extremes()),
        },
    }
    path = write_reference(__file__, "rank_correlation_reference_scipy.json", out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
