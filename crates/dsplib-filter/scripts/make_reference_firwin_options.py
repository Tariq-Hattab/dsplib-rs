"""
###########################################################################
Writes FIR designs of SciPy's ``firwin`` away from its default options.

The output is ``crates/dsplib-filter/tests/data/firwin_options_reference_scipy.json``.
The cases cover several band edges, both values of ``pass_zero``, ``width`` and
``scale=False``. Each case holds the arguments and SciPy's taps.

    python crates/dsplib-filter/scripts/make_reference_firwin_options.py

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
from scipy.signal import firwin

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 1000.0
# (taps, edges in hertz, pass_zero, width in hertz or None, scale)
CASES = [
    (51, [100.0], True, None, True),
    (50, [100.0], True, None, True),
    (51, [100.0], False, None, True),
    (64, [80.0, 200.0], False, None, True),
    (65, [80.0, 200.0], True, None, True),
    (101, [50.0, 120.0, 250.0], True, None, True),
    (101, [50.0, 120.0, 250.0], False, None, True),
    (100, [50.0, 120.0, 250.0], True, None, True),
    (121, [40.0, 90.0, 180.0, 300.0], True, None, True),
    (121, [40.0, 90.0, 180.0, 300.0], False, None, True),
    (120, [40.0, 90.0, 180.0, 300.0], False, None, True),
    (81, [150.0], True, 40.0, True),
    (81, [60.0, 140.0, 330.0], False, 25.0, True),
    (51, [100.0], True, None, False),
    (101, [50.0, 120.0, 250.0], False, None, False),
    (64, [80.0, 200.0], False, 30.0, False),
]


def main():
    cases = []
    for taps, edges, pass_zero, width, scale in CASES:
        values = firwin(
            taps,
            edges,
            width=width,
            window="hamming",
            pass_zero=pass_zero,
            scale=scale,
            fs=RATE,
        )
        cases.append(
            {
                "taps": taps,
                "cutoffs_hz": edges,
                "pass_zero": pass_zero,
                "width_hz": width,
                "scale": scale,
                "coefficients": np.asarray(values).tolist(),
            }
        )
    document = {"scipy_version": scipy.__version__, "rate": RATE, "cases": cases}
    path = write_reference(__file__, "firwin_options_reference_scipy.json", document)
    print(path, len(cases))


if __name__ == "__main__":
    main()
