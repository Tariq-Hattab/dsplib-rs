"""
###########################################################################
Writes equiripple FIR designs of SciPy's ``remez``.

The output is ``crates/dsplib-filter/tests/data/remez_options_reference_scipy.json``.
The cases cover even tap counts and the ``differentiator`` and ``hilbert`` types. Each
case holds the arguments, SciPy's taps and the largest weighted error of those taps on a
dense grid over the bands. A check can then compare the optimum reached as well as the
taps.

    python crates/dsplib-filter/scripts/make_reference_remez_options.py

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
from scipy.signal import freqz, remez

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 1000.0
# (taps, band edges in hertz, desired per band, weight per band, type)
CASES = [
    (41, [0.0, 100.0, 150.0, 500.0], [1.0, 0.0], [1.0, 10.0], "bandpass"),
    (40, [0.0, 100.0, 150.0, 500.0], [1.0, 0.0], [1.0, 10.0], "bandpass"),
    (
        61,
        [0.0, 50.0, 100.0, 300.0, 350.0, 500.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
        "bandpass",
    ),
    (31, [50.0, 450.0], [1.0], [1.0], "hilbert"),
    (30, [50.0, 500.0], [1.0], [1.0], "hilbert"),
    (31, [0.0, 400.0], [1.0], [1.0], "differentiator"),
    (32, [0.0, 450.0], [1.0], [1.0], "differentiator"),
    (32, [0.0, 300.0, 350.0, 500.0], [1.0, 0.0], [1.0, 1.0], "differentiator"),
]


def weighted_error(taps, bands, desired, weight, kind):
    """The largest weighted error of `taps` on a dense grid over the bands."""
    worst = 0.0
    n = len(taps)
    for index, (low, high) in enumerate(zip(bands[::2], bands[1::2])):
        frequencies = np.linspace(low, high, 2001)
        _, response = freqz(taps, worN=frequencies, fs=RATE)
        # Remove the linear phase. The rest is real-valued for a symmetric
        # filter and imaginary for an antisymmetric one.
        centered = response * np.exp(
            1j * np.pi * frequencies / (RATE / 2) * (n - 1) / 2
        )
        amplitude = centered.real if kind == "bandpass" else centered.imag
        f = frequencies / RATE
        if kind == "differentiator":
            want = desired[index] * f
            w = (
                weight[index] / np.where(f > 0, f, np.inf)
                if desired[index] >= 1e-4
                else weight[index]
            )
        else:
            want = np.full_like(f, desired[index])
            w = weight[index]
        error = np.abs(np.abs(amplitude) - np.abs(want)) * w
        worst = max(worst, float(np.max(error)))
    return worst


def main():
    cases = []
    for taps, bands, desired, weight, kind in CASES:
        values = np.asarray(
            remez(taps, bands, desired, weight=weight, type=kind, fs=RATE)
        )
        cases.append(
            {
                "taps": taps,
                "bands_hz": bands,
                "desired": desired,
                "weight": weight,
                "kind": kind,
                "coefficients": values.tolist(),
                "weighted_error": weighted_error(values, bands, desired, weight, kind),
            }
        )
    document = {"scipy_version": scipy.__version__, "rate": RATE, "cases": cases}
    path = write_reference(__file__, "remez_options_reference_scipy.json", document)
    print(path, len(cases))
    for case in cases:
        print(case["kind"], case["taps"], case["weighted_error"])


if __name__ == "__main__":
    main()
