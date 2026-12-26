"""
###########################################################################
Writes decimated signals from SciPy's ``signal.decimate``.

The output is ``crates/dsplib-multirate/tests/data/decimate_reference_scipy.json``. The
filter is the default Chebyshev type I filter, with and without zero phase, at several
factors and orders. Each case records the factor, the order, ``zero_phase`` and the
output rows of a two-channel signal. A ``null`` order means SciPy's default of 8.

    python crates/dsplib-multirate/scripts/make_reference_decimate.py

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
from scipy.signal import decimate

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

# (factor, order or None, zero_phase)
CASES = [
    (2, None, True),
    (3, None, True),
    (5, None, True),
    (4, 4, True),
    (2, None, False),
    (3, 6, False),
    (7, None, False),
    (1, None, True),
]


def main():
    rng = np.random.default_rng(20261108)
    t = np.arange(400) / 400.0
    rows = np.stack(
        [
            np.sin(2 * np.pi * 7 * t) + 0.3 * rng.standard_normal(t.size),
            np.cos(2 * np.pi * 31 * t) + 0.2 * rng.standard_normal(t.size),
        ]
    )
    cases = []
    for factor, order, zero_phase in CASES:
        out = decimate(
            rows, factor, n=order, ftype="iir", axis=-1, zero_phase=zero_phase
        )
        cases.append(
            {
                "factor": factor,
                "order": order,
                "zero_phase": zero_phase,
                "output": out.tolist(),
            }
        )
    document = {
        "scipy_version": scipy.__version__,
        "signal": rows.tolist(),
        "cases": cases,
    }
    path = write_reference(__file__, "decimate_reference_scipy.json", document)
    print(path)


if __name__ == "__main__":
    main()
