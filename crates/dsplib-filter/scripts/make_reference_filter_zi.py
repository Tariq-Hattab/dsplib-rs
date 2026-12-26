"""
###########################################################################
Writes the steady-state filter states for a unit step.

The output is ``crates/dsplib-filter/tests/data/filter_zi_reference_scipy.json``. Each
case holds the filter and the states of SciPy's ``lfilter_zi`` or ``sosfilt_zi``. The
filters are Butterworth, Chebyshev, elliptic and Bessel designs, an FIR filter, a filter
whose ``a[0]`` is not one, and filters whose numerator and denominator have different
lengths.

    python crates/dsplib-filter/scripts/make_reference_filter_zi.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys
from typing import Any

import numpy as np
import scipy
from scipy.signal import bessel, butter, cheby1, ellip, firwin, lfilter_zi, sosfilt_zi

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def pair(design: Any):
    """A design's numerator and denominator as arrays."""
    b, a = design
    return np.asarray(b), np.asarray(a)


def main():
    transfer = [
        ("butterworth lowpass 4", *pair(butter(4, 0.2))),
        ("chebyshev_i highpass 3", *pair(cheby1(3, 0.5, 0.3, "highpass"))),
        ("elliptic bandpass 2", *pair(ellip(2, 0.5, 40, [0.2, 0.4], "bandpass"))),
        ("bessel lowpass 5", *pair(bessel(5, 0.25))),
        ("fir 11 taps", firwin(11, 0.3), np.array([1.0])),
        ("a0 not one", np.array([0.5, 0.25]), np.array([2.0, -0.5, 0.1])),
        ("longer numerator", np.array([1.0, 0.5, 0.25, 0.125]), np.array([1.0, -0.4])),
        ("first order", np.array([0.3]), np.array([1.0, -0.7])),
    ]
    lfilter_cases = [
        {
            "name": name,
            "b": b.tolist(),
            "a": a.tolist(),
            "zi": lfilter_zi(b, a).tolist(),
        }
        for name, b, a in transfer
    ]
    sections = [
        ("butterworth lowpass 8", np.asarray(butter(8, 0.15, output="sos"))),
        (
            "chebyshev_i bandpass 4",
            np.asarray(cheby1(4, 1.0, [0.1, 0.3], "bandpass", output="sos")),
        ),
        (
            "elliptic highpass 6",
            np.asarray(ellip(6, 0.5, 60, 0.4, "highpass", output="sos")),
        ),
        ("bessel lowpass 3", np.asarray(bessel(3, 0.3, output="sos"))),
    ]
    sos_cases = [
        {"name": name, "sections": sos.tolist(), "zi": sosfilt_zi(sos).tolist()}
        for name, sos in sections
    ]
    document = {
        "scipy_version": scipy.__version__,
        "lfilter": lfilter_cases,
        "sosfilt": sos_cases,
    }
    path = write_reference(__file__, "filter_zi_reference_scipy.json", document)
    print(path, len(lfilter_cases), len(sos_cases))


if __name__ == "__main__":
    main()
