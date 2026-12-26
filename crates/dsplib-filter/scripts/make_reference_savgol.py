"""
###########################################################################
Writes Savitzky-Golay filtered signals and coefficients of SciPy.

The output is ``crates/dsplib-filter/tests/data/savgol_reference_scipy.json``. The
signals come from ``savgol_filter`` with even windows in each mode and with a derivative
above the order. The coefficients come from ``savgol_coeffs`` at several positions in
both coefficient orders.

    python crates/dsplib-filter/scripts/make_reference_savgol.py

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
from scipy.signal import savgol_coeffs, savgol_filter

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

DELTA = 0.002
SIGNAL = (
    np.sin(np.arange(40) * 0.37) * 3
    + np.cos(np.arange(40) * 1.9)
    + 0.05 * np.arange(40)
).tolist()
# (the boundary in the crate's form, SciPy's mode, SciPy's cval)
MODES = [
    ("interpolate", "interp", 0.0),
    ("mirror", "mirror", 0.0),
    ("nearest", "nearest", 0.0),
    ({"constant": 1.5}, "constant", 1.5),
    ("wrap", "wrap", 0.0),
]


def main():
    x = np.array(SIGNAL)
    filters = []
    for boundary, mode, cval in MODES:
        for window, order, deriv in [
            (6, 2, 0),
            (8, 3, 1),
            (10, 4, 2),
            (7, 2, 3),
            (2, 1, 0),
        ]:
            y = savgol_filter(
                x, window, order, deriv=deriv, delta=DELTA, mode=mode, cval=cval
            )
            filters.append(
                {
                    "boundary": boundary,
                    "window": window,
                    "order": order,
                    "derivative": deriv,
                    "output": y.tolist(),
                }
            )
    coefficients = []
    for window, order, deriv, pos in [
        (7, 2, 0, None),
        (6, 3, 1, None),
        (9, 4, 2, 0.0),
        (9, 4, 0, 6.5),
    ]:
        for use in ["conv", "dot"]:
            c = savgol_coeffs(window, order, deriv=deriv, delta=DELTA, pos=pos, use=use)
            coefficients.append(
                {
                    "window": window,
                    "order": order,
                    "derivative": deriv,
                    "position": pos,
                    "use": use,
                    "coefficients": c.tolist(),
                }
            )
    out = {
        "scipy_version": scipy.__version__,
        "delta": DELTA,
        "signal": SIGNAL,
        "filters": filters,
        "coefficients": coefficients,
    }
    path = write_reference(__file__, "savgol_reference_scipy.json", out)
    print(
        f"wrote {len(filters)} filters and {len(coefficients)} coefficient sets to {path}"
    )


if __name__ == "__main__":
    main()
