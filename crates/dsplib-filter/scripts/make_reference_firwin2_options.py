"""
###########################################################################
Writes FIR designs of SciPy's ``firwin2`` away from its default options.

The output is ``crates/dsplib-filter/tests/data/firwin2_options_reference_scipy.json``.
The cases cover even tap counts, the antisymmetric types III and IV, ``nfreqs`` and
steps in the gain. Each case holds the arguments and SciPy's taps.

    python crates/dsplib-filter/scripts/make_reference_firwin2_options.py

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
from scipy.signal import firwin2

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 1000.0
# (taps, frequencies in hertz, gains, antisymmetric, nfreqs or None)
CASES = [
    (51, [0.0, 100.0, 150.0, 500.0], [1.0, 1.0, 0.0, 0.0], False, None),
    (50, [0.0, 100.0, 150.0, 500.0], [1.0, 1.0, 0.0, 0.0], False, None),
    (
        64,
        [0.0, 80.0, 120.0, 260.0, 300.0, 500.0],
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
        False,
        None,
    ),
    (51, [0.0, 100.0, 400.0, 500.0], [0.0, 1.0, 1.0, 0.0], True, None),
    (50, [0.0, 250.0, 500.0], [0.0, 0.5, 1.0], True, None),
    (31, [0.0, 250.0, 500.0], [0.0, 1.0, 0.0], True, None),
    (32, [0.0, 500.0], [0.0, 1.0], True, None),
    (51, [0.0, 100.0, 150.0, 500.0], [1.0, 1.0, 0.0, 0.0], False, 513),
    (50, [0.0, 100.0, 150.0, 500.0], [1.0, 1.0, 0.0, 0.0], False, 77),
    (41, [0.0, 200.0, 200.0, 500.0], [1.0, 1.0, 0.0, 0.0], False, None),
    (1, [0.0, 500.0], [1.0, 1.0], False, None),
    (2, [0.0, 500.0], [1.0, 0.0], False, None),
]


def main():
    cases = []
    for taps, frequencies, gains, antisymmetric, nfreqs in CASES:
        values = firwin2(
            taps,
            frequencies,
            gains,
            nfreqs=nfreqs,
            window="hamming",
            antisymmetric=antisymmetric,
            fs=RATE,
        )
        cases.append(
            {
                "taps": taps,
                "frequencies_hz": frequencies,
                "gains": gains,
                "antisymmetric": antisymmetric,
                "grid_size": nfreqs,
                "coefficients": np.asarray(values).tolist(),
            }
        )
    document = {"scipy_version": scipy.__version__, "rate": RATE, "cases": cases}
    path = write_reference(__file__, "firwin2_options_reference_scipy.json", document)
    print(path, len(cases))


if __name__ == "__main__":
    main()
