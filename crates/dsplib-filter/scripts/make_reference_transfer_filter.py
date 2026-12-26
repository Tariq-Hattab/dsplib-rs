"""
###########################################################################
Writes signals filtered with a transfer function ``b``, ``a`` by SciPy.

The output is ``crates/dsplib-filter/tests/data/transfer_filter_reference_scipy.json``.
The filters are Butterworth, Chebyshev and elliptic designs, an FIR filter, a filter
whose ``a[0]`` is not one, and filters whose numerator and denominator have different
lengths.

``lfilter`` runs from rest and from a given state. ``lfiltic`` takes short,
exact and long histories. ``filtfilt`` runs every ``padtype``, default and
given ``padlen``, and Gustafsson's method with and without ``irlen``. Three
filters without feedback, of 5, 9 and 101 taps, run through ``lfilter`` twice.
The denominator ``[1]`` takes NumPy's ``convolve`` and ``[1, 0]`` takes
SciPy's compiled filter.

    python crates/dsplib-filter/scripts/make_reference_transfer_filter.py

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
from scipy.signal import butter, cheby1, ellip, filtfilt, firwin, lfilter, lfiltic

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RNG = np.random.default_rng(20261108)
FILTERS = {
    "butter4_low": butter(4, 0.2),
    "cheby1_3_band": cheby1(3, 1.0, [0.1, 0.3], btype="bandpass"),
    "ellip5_high": ellip(5, 0.5, 40.0, 0.4, btype="highpass"),
    "fir": (firwin(11, 0.3), np.array([1.0])),
    "a0_not_one": (np.array([0.4, 0.2, 0.1]), np.array([2.0, -0.6, 0.18])),
    "long_numerator": (np.array([0.1, 0.2, 0.3, 0.2, 0.1]), np.array([1.0, -0.5])),
    "long_denominator": (np.array([0.3]), np.array([1.0, -0.9, 0.4, -0.1])),
    "order10_low": butter(10, 0.3),
}
# Tap counts of the filters without feedback. NumPy's ``convolve`` sums the
# short ones in the compiled filter's order, and the long one through the BLAS.
FEEDFORWARD_TAPS = (5, 9, 101)


def listed(values):
    return [float(v) for v in np.asarray(values).ravel()]


def main():
    signal = RNG.standard_normal(200)
    cases = []
    for name, (b, a) in FILTERS.items():
        b, a = np.asarray(b, float), np.asarray(a, float)
        order = max(len(a), len(b)) - 1
        state = RNG.standard_normal(order)
        y, zf = lfilter(b, a, signal, zi=state)
        cases.append(
            {
                "name": name,
                "b": listed(b),
                "a": listed(a),
                "lfilter_rest": listed(lfilter(b, a, signal)),
                "initial_state": listed(state),
                "lfilter_state": listed(y),
                "final_state": listed(zf),
                "lfiltic": [
                    {
                        "y": listed(past_y),
                        "x": listed(past_x),
                        "state": listed(lfiltic(b, a, past_y, past_x)),
                    }
                    for past_y, past_x in [
                        (signal[:1], signal[1:2]),
                        (signal[: len(a) - 1], signal[: len(b) - 1]),
                        (signal[:20], signal[20:40]),
                    ]
                ],
                "filtfilt": [
                    {
                        "method": method,
                        **options,
                        "output": listed(
                            filtfilt(b, a, signal, method=method, **options)
                        ),
                    }
                    for method, options in [
                        ("pad", {"padtype": "odd", "padlen": None}),
                        ("pad", {"padtype": "even", "padlen": None}),
                        ("pad", {"padtype": "constant", "padlen": None}),
                        ("pad", {"padtype": None, "padlen": None}),
                        ("pad", {"padtype": "odd", "padlen": 0}),
                        ("pad", {"padtype": "odd", "padlen": 57}),
                        ("gust", {"irlen": None}),
                        ("gust", {"irlen": 40}),
                    ]
                ],
            }
        )
    # Drawn after every case above, so those keep their values.
    feedforward_signal = RNG.standard_normal(600)
    feedforward = []
    for taps in FEEDFORWARD_TAPS:
        b = firwin(taps, 0.3)
        state = RNG.standard_normal(taps - 1)
        # A second denominator coefficient of zero selects the compiled filter.
        y, zf = lfilter(b, [1.0, 0.0], feedforward_signal, zi=state)
        feedforward.append(
            {
                "b": listed(b),
                "convolve_rest": listed(lfilter(b, [1.0], feedforward_signal)),
                "compiled_rest": listed(lfilter(b, [1.0, 0.0], feedforward_signal)),
                "initial_state": listed(state),
                "compiled_state": listed(y),
                "compiled_final_state": listed(zf),
            }
        )
    document = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "signal": listed(signal),
        "cases": cases,
        "feedforward_signal": listed(feedforward_signal),
        "feedforward": feedforward,
    }
    path = write_reference(__file__, "transfer_filter_reference_scipy.json", document)
    print(path, len(cases))


if __name__ == "__main__":
    main()
