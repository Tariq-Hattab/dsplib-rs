"""
###########################################################################
Writes quantiles of NumPy's ``quantile`` by each of its methods.

The output is ``crates/dsplib-stats/tests/data/quantile_reference_numpy.json``. The
samples are one of odd size, one of even size and one single value. The first two
contain ties. The fractions lie across [0, 1].

    python crates/dsplib-stats/scripts/make_reference_quantile.py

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

SAMPLES = [
    [4.5, -1.0, 3.25, 3.25, 10.0, 0.5, 7.0],
    [2.0, 9.5, -3.0, 4.0, 4.0, 1.5, 6.25, 0.0],
    [42.0],
]
FRACTIONS = [0.0, 0.05, 0.1, 0.25, 0.375, 0.5, 0.6, 0.73, 0.9, 0.999, 1.0]
METHODS = [
    "inverted_cdf",
    "averaged_inverted_cdf",
    "closest_observation",
    "interpolated_inverted_cdf",
    "hazen",
    "weibull",
    "linear",
    "median_unbiased",
    "normal_unbiased",
    "lower",
    "higher",
    "midpoint",
    "nearest",
]


def main():
    cases = []
    for sample in SAMPLES:
        for method in METHODS:
            values = np.quantile(np.array(sample), FRACTIONS, method=method)
            cases.append(
                {"sample": sample, "method": method, "values": values.tolist()}
            )
    out = {"numpy_version": np.__version__, "fractions": FRACTIONS, "cases": cases}
    path = write_reference(__file__, "quantile_reference_numpy.json", out)
    print(f"wrote {len(cases)} cases to {path}")


if __name__ == "__main__":
    main()
