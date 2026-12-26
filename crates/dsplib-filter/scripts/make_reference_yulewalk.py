"""
###########################################################################
Writes the filters of MATLAB's ``yulewalk``.

The output is ``crates/dsplib-filter/tests/data/yulewalk_reference_matlab.json``. Each
case holds the order, the frequencies, the gains and the coefficients.

    python crates/dsplib-filter/scripts/make_reference_yulewalk.py --matlab matlab

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from matlab import literal, matlab_argument, run_matlab
from reference_json import write_reference

CASES = {
    "low_pass_step": (8, [0, 0.6, 0.6, 1], [1, 1, 0, 0]),
    "band_pass_steps": (6, [0, 0.2, 0.2, 0.5, 0.5, 1], [0.1, 0.1, 1, 1, 0.1, 0.1]),
    "slopes": (10, [0, 0.1, 0.3, 0.35, 0.7, 1], [2, 1, 0.5, 1.5, 0.25, 1]),
    "odd_order": (5, [0, 0.25, 0.75, 1], [1, 3, 0.5, 0.7]),
    "two_points": (4, [0, 1], [1, 0.5]),
    "first_order": (1, [0, 0.5, 1], [1, 0.6, 0.3]),
    "flat": (3, [0, 1], [2, 2]),
    "between_grid_points": (4, [0, 0.4, 0.4001, 1], [1, 1, 0.5, 0.5]),
}


def main():
    code = "\n".join(
        f"[b,a]=yulewalk({order},{literal(frequencies)},{literal(gains)});"
        f"emit('{name}_b',b);emit('{name}_a',a);"
        for name, (order, frequencies, gains) in CASES.items()
    )
    version, arrays = run_matlab(matlab_argument(), code)
    cases = [
        {
            "name": name,
            "order": order,
            "frequencies": frequencies,
            "gains": gains,
            "numerator": arrays[f"{name}_b"],
            "denominator": arrays[f"{name}_a"],
        }
        for name, (order, frequencies, gains) in CASES.items()
    ]
    document = {"matlab_version": version, "cases": cases}
    print(write_reference(__file__, "yulewalk_reference_matlab.json", document))


if __name__ == "__main__":
    main()
