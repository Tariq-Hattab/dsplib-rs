"""
###########################################################################
Writes the responses of second-order sections from SciPy's ``tf2sos``.

The output is ``crates/dsplib-filter/tests/data/tf2sos_reference_scipy.json``. The
filters are given as numerator and denominator, as in MNE's ``iir_params`` with ``b``
and ``a``. Each case holds the coefficients, the magnitude of SciPy's sections and the
group delay of the coefficients on a grid of frequencies. These values do not depend on
how the roots are paired.

Each case also records how far SciPy's own sections stray from that group
delay. Repeated roots move under any root solver. A triple root moves by about
the cube root of the machine epsilon.

    python crates/dsplib-filter/scripts/make_reference_tf2sos.py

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
from scipy.signal import butter, cheby1, ellip, group_delay, sosfreqz, tf2sos

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 1000.0
FREQUENCIES = np.linspace(0.0, RATE / 2.0, 129)[1:-1]


def designs():
    yield "butter 4 low", butter(4, 100.0, fs=RATE)
    yield "butter 3 high", butter(3, 20.0, btype="high", fs=RATE)
    yield "cheby1 2 band", cheby1(2, 1.0, [50.0, 150.0], btype="band", fs=RATE)
    yield "ellip 4 stop", ellip(2, 1.0, 40.0, [55.0, 65.0], btype="stop", fs=RATE)
    yield "ellip 5 low", ellip(5, 0.5, 60.0, 200.0, fs=RATE)
    # Unequal lengths: a delayed numerator and a short one.
    yield "delayed fir over pole", ([0.0, 0.5, 0.5], [1.0, -0.5])
    yield "one pole", ([0.2], [1.0, -0.8])
    yield "scaled denominator", ([2.0, 4.0, 2.0], [4.0, -2.0, 1.0])


def main():
    cases = []
    for name, (b, a) in designs():
        b = np.atleast_1d(np.asarray(b, dtype=float))
        a = np.atleast_1d(np.asarray(a, dtype=float))
        sos = np.asarray(tf2sos(b, a))
        _, response = sosfreqz(sos, worN=FREQUENCIES, fs=RATE)
        _, delay = group_delay((b, a), w=FREQUENCIES, fs=RATE)
        sections_delay = sum(
            group_delay((row[:3], row[3:]), w=FREQUENCIES, fs=RATE)[1] for row in sos
        )
        cases.append(
            {
                "name": name,
                "numerator": b.tolist(),
                "denominator": a.tolist(),
                "sections": len(sos),
                "magnitude": np.abs(response).tolist(),
                "group_delay_samples": delay.tolist(),
                "scipy_sections_delay_error": float(
                    np.max(np.abs(sections_delay - delay))
                ),
                # SciPy's `normalize` drops a leading zero of `b`, and the
                # delay with it. The coefficients keep it.
                "scipy_drops_a_delay": bool(b[0] == 0.0),
            }
        )
    document = {
        "scipy_version": scipy.__version__,
        "rate": RATE,
        "frequencies_hz": FREQUENCIES.tolist(),
        "cases": cases,
    }
    path = write_reference(__file__, "tf2sos_reference_scipy.json", document)
    print(path, len(cases))


if __name__ == "__main__":
    main()
