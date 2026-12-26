"""
###########################################################################
Writes Thomson's regression at frequencies between the Fourier frequencies.

The output is ``crates/dsplib-spectrum/tests/data/thomson_sinusoid_fit_reference.json``.
The tapers are those of ``scipy.signal.windows.dpss``. The transform is a direct sum,
and NumPy's ``lstsq`` fits the amplitude to it. The sums of the odd-order tapers count
as zero.

    python crates/dsplib-spectrum/scripts/make_reference_thomson_sinusoid_fit.py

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
from scipy.signal.windows import dpss

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 250.0
LENGTH = 601
FREQUENCIES = [0.05, 10.0, 31.7, 50.013, 60.0, 99.99, 124.9]


def fit(signal, time_bandwidth, count, frequency):
    tapers = dpss(LENGTH, time_bandwidth, count)
    phases = np.exp(-2j * np.pi * frequency / RATE * np.arange(LENGTH))
    values = (tapers * (signal - signal.mean())) @ phases
    sums = tapers.sum(axis=1)
    sums[1::2] = 0.0
    solution, *_ = np.linalg.lstsq(sums[:, None].astype(complex), values, rcond=None)
    mu = solution[0]
    explained = np.sum(np.abs(mu * sums) ** 2) / 2
    left = np.sum(np.abs(values - mu * sums) ** 2) / (2 * count - 2)
    return {
        "frequency_hz": frequency,
        "amplitude": float(2 * np.abs(mu)),
        "phase": float(np.angle(mu)),
        "f_statistic": float(explained / left),
    }


def main():
    rng = np.random.default_rng(20261225)
    time = np.arange(LENGTH) / RATE
    signal = rng.standard_normal(LENGTH) + 40.0
    signal += 3.0 * np.cos(2 * np.pi * 50.013 * time + 0.4)
    signal += 0.5 * np.cos(2 * np.pi * 31.7 * time - 2.0)
    cases = [
        {
            "time_bandwidth": time_bandwidth,
            "fits": [fit(signal, time_bandwidth, count, f) for f in FREQUENCIES],
        }
        for time_bandwidth, count in [(4.0, 7), (2.5, 4), (3.2, 5), (1.5, 2)]
    ]
    document = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "rate": RATE,
        "signal": signal.tolist(),
        "cases": cases,
    }
    path = "thomson_sinusoid_fit_reference.json"
    print(write_reference(__file__, path, document))


if __name__ == "__main__":
    main()
