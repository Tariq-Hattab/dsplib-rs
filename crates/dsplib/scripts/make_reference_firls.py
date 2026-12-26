"""
###########################################################################
Writes least-squares FIR designs of SciPy's ``firls`` for difficult bands.

The output is ``crates/dsplib/tests/data/firls_reference_scipy.json``. The normal
equations of these band lists are singular or ill-conditioned. Each case
records the coefficients and whether SciPy left its Cholesky solve for
``lstsq``. A wrapper around the module's ``lstsq`` counts the calls.

    python crates/dsplib/scripts/make_reference_firls.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import scipy
import scipy.signal._fir_filter_design as design
from scipy.signal import firls

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 500.0
CASES = {
    # name: (taps, bands, desired, weight)
    "narrow_bands_many_taps": (201, [[0, 5], [10, 15]], [[1, 1], [0, 0]], None),
    "one_narrow_band": (151, [[0, 2]], [[1, 1]], None),
    "weighted_narrow": (101, [[0, 4], [8, 10]], [[1, 1], [0, 0]], [1, 50]),
    "well_conditioned": (101, [[0, 30], [40, 250]], [[1, 1], [0, 0]], None),
}


def main():
    calls = []
    original = design.lstsq

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    design.lstsq = counting
    cases = {}
    for name, (taps, bands, desired, weight) in CASES.items():
        calls.clear()
        coefficients = firls(taps, bands, desired, weight=weight, fs=RATE)
        cases[name] = {
            "taps": taps,
            "bands": bands,
            "desired": desired,
            "weight": weight or [],
            "fallback": bool(calls),
            "coefficients": coefficients.tolist(),
        }
    out = {"scipy_version": scipy.__version__, "rate": RATE, "cases": cases}
    path = write_reference(__file__, "firls_reference_scipy.json", out)
    print(path, {name: case["fallback"] for name, case in cases.items()})


if __name__ == "__main__":
    main()
