"""
###########################################################################
Writes interpolated values of SciPy's ``PchipInterpolator`` and of NumPy's
``sinc``.

The output is ``crates/dsplib-interpolate/tests/data/interpolation_reference.json``. The
``pchip`` cases cover each rule of the slopes, inside and at the ends. The
``sinc`` values are the product of the matrix ``sinc(x - n)`` with the samples.

    python crates/dsplib-interpolate/scripts/make_reference_interpolation.py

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
from scipy.interpolate import PchipInterpolator

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def positions(x, rng):
    """The samples, the middles of the intervals and random points."""
    middles = (x[1:] + x[:-1]) / 2
    return np.concatenate([x, middles, rng.uniform(x[0], x[-1], 40)])


def main():
    rng = np.random.default_rng(20261224)
    uneven = np.cumsum(rng.uniform(0.05, 2.0, 30)) - 7.0
    steps = np.array([0, 0, 1, 1, 3, 3, 2, 2.5, 2.5, 2.5, -4])
    pchip_inputs = {
        "random": (uneven, rng.standard_normal(30)),
        "rising": (uneven, np.cumsum(rng.exponential(1.0, 30))),
        "flat_parts": (np.arange(11.0), steps),
        "two_samples": (np.array([-1.0, 2.0]), np.array([3.0, -5.0])),
        "three_samples": (np.array([0.0, 0.5, 4.0]), np.array([1.0, 2.0, 2.5])),
        "end_slope_zero": (np.array([0.0, 1, 2, 3]), np.array([0.0, 1, 9, 10])),
        "end_slope_limited": (np.array([0.0, 3, 3.5, 4]), np.array([0.0, 1, -9, -9.5])),
        "large_and_small": (np.arange(6) * 1e-3, np.array([1e9, 1e-9, 0, -1e-9, 5, 6])),
    }
    pchip_cases = []
    for name, (x, y) in pchip_inputs.items():
        at = positions(x, rng)
        pchip_cases.append(
            {
                "name": name,
                "x": x.tolist(),
                "y": y.tolist(),
                "at": at.tolist(),
                "values": PchipInterpolator(x, y)(at).tolist(),
            }
        )
    sinc_inputs = {
        "random": rng.standard_normal(64),
        "constant": np.ones(25),
        "one_sample": np.array([2.5]),
        "two_samples": np.array([1.0, -3.0]),
    }
    sinc_cases = []
    for name, y in sinc_inputs.items():
        index = np.arange(float(len(y)))
        near = np.clip(index + 1e-7, 0, len(y) - 1)
        at = np.concatenate([index, near, rng.uniform(0, len(y) - 1, 50)])
        values = np.sinc(at[:, None] - index) @ y
        sinc_cases.append(
            {
                "name": name,
                "y": y.tolist(),
                "at": at.tolist(),
                "values": values.tolist(),
            }
        )
    document = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "pchip": pchip_cases,
        "sinc": sinc_cases,
    }
    print(write_reference(__file__, "interpolation_reference.json", document))


if __name__ == "__main__":
    main()
