"""
###########################################################################
Writes signals filtered by SciPy's ``ndimage.median_filter`` and ``medfilt``.

The output is ``crates/dsplib-filter/tests/data/median_reference_scipy.json``. The cases
cover each edge mode at odd and even widths, one of them longer than the
signal. Each case records the boundary in the crate's ``MedianBoundary`` form,
the width and the output. An even ``ndimage`` window takes the upper middle
value, the crate's ``MedianMiddle::Upper``.

    python crates/dsplib-filter/scripts/make_reference_median.py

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
from scipy.ndimage import median_filter
from scipy.signal import medfilt

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

SIGNAL = [3.0, -1.5, 7.25, 0.5, 2.0, 9.0, -4.0, 6.5, 1.0, 1.0, 8.75, -2.25, 5.5]
# (the boundary in the crate's form, SciPy's mode, SciPy's cval)
MODES = [
    ({"constant": {"value": 0.0}}, "constant", 0.0),
    ({"constant": {"value": 2.5}}, "constant", 2.5),
    ("edge", "nearest", 0.0),
    ("reflect", "reflect", 0.0),
    ("mirror", "mirror", 0.0),
    ("wrap", "wrap", 0.0),
]


def main():
    x = np.array(SIGNAL)
    cases = []
    for boundary, mode, cval in MODES:
        for width in [1, 2, 3, 4, 7, 8, 29]:
            y = median_filter(x, size=width, mode=mode, cval=cval)
            cases.append({"boundary": boundary, "width": width, "output": y.tolist()})
    for width in [3, 7, 31]:
        cases.append(
            {
                "boundary": {"constant": {"value": 0.0}},
                "width": width,
                "output": medfilt(x, width).tolist(),
            }
        )
    out = {"scipy_version": scipy.__version__, "signal": SIGNAL, "cases": cases}
    path = write_reference(__file__, "median_reference_scipy.json", out)
    print(f"wrote {len(cases)} cases to {path}")


if __name__ == "__main__":
    main()
