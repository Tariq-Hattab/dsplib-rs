"""
###########################################################################
Writes signals filtered by the combs of SciPy's ``iircomb``.

The output is ``crates/dsplib-filter/tests/data/iircomb_reference_scipy.json``.
``lfilter`` runs the notching and peaking combs forward from rest. Each case records the
comb's settings, SciPy's transfer function and its output on one signal. The check then
does not depend on how the comb is split into sections.

    python crates/dsplib-filter/scripts/make_reference_iircomb.py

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
from scipy.signal import iircomb, lfilter

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 1000.0
# (frequency, quality factor): even and odd orders, a narrow and a wide comb
SETTINGS = [(50.0, 30.0), (200.0, 10.0), (125.0, 35.0), (40.0, 2.0)]


def main():
    rng = np.random.default_rng(20261108)
    signal = rng.standard_normal(600)
    cases = []
    for frequency, quality in SETTINGS:
        for kind in ["notch", "peak"]:
            for pass_zero in [False, True]:
                b, a = iircomb(
                    frequency, quality, ftype=kind, fs=RATE, pass_zero=pass_zero
                )
                b = np.asarray(b)
                a = np.asarray(a)
                cases.append(
                    {
                        "frequency_hz": frequency,
                        "quality": quality,
                        "kind": kind,
                        "pass_zero": pass_zero,
                        "b": b.tolist(),
                        "a": a.tolist(),
                        "output": np.asarray(lfilter(b, a, signal)).tolist(),
                    }
                )
    document = {
        "scipy_version": scipy.__version__,
        "rate": RATE,
        "signal": signal.tolist(),
        "cases": cases,
    }
    path = write_reference(__file__, "iircomb_reference_scipy.json", document)
    print(path, len(cases))


if __name__ == "__main__":
    main()
